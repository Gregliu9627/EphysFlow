"""Streamlined stateful project-level CLI commands (`ephys <cmd>`).

Mirrors AxonFlow's human/agent ergonomics for in-vivo electrophysiology:
  ephys doctor    -> Check Python, CUDA GPU, sorters, PL2/wine, and free disk
  ephys init      -> Scan raw recordings and generate experiment_sheet.xlsx + project.yaml
  ephys precheck  -> Validate sheet + hardware contract, run chunked QC + drift + LFP, render qc_report.html
  ephys upstream  -> Run masked sorting + waveform extraction + export unit_review.html (pauses for human review)
  ephys status    -> Inspect per-recording progress, drift/line-noise badges, review & bundle lock state
  ephys resume    -> Validate human curation CSV(s), extract curated spikes, freeze bundle_lock.json
  ephys analyze   -> Run standard downstream recipes in seconds strictly from bundle_lock.json
  ephys report    -> Render summary_report.html and auto-populated methods_draft.md
  ephys clean     -> Dry-run-first removal of prepared_wbc caches ONLY after bundle_lock.json is verified
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
import yaml

from .. import __version__
from ..config import bundled_config_path, load_config, resolve_config_path
from ..contracts import read_table, validate_input_reference_status, write_table_pair
from ..core.bundle import (
    _resolve_lfp_mask_constituents,
    bundle_lock_path,
    compute_effective_qc_drift_lfp_sha256,
    compute_precheck_source_bindings,
    freeze_canonical_bundle,
    load_canonical_bundle,
    verify_bundle_lock_status,
)
from ..drift_audit import audit_recording_drift, save_drift_audit
from ..intervals import domain_masks_for_recording, intersect_intervals, subtract_intervals
from ..io import detect_file_format, get_recording_start_time_s, get_traces_in_uV, open_stream_recording
from ..lfp import (
    LFP_BAND_ALGORITHM_VERSION,
    LFP_BAND_INTEGRATION_ALGORITHM,
    _plan_lfp_spatial_rereference,
    apply_lfp_rereference,
    apply_per_channel_notch,
    compute_causal_event_pre_onset_phases_from_recording,
    compute_epoch_lfp_band_power,
    compute_recording_lfp_products,
    extract_antialiased_lfp,
    extract_causal_decimated_lfp,
    window_lzc_pac_states,
)
from ..precheck_integrity import PRECHECK_SCHEMA, precheck_products_valid, require_precheck_products, snapshot_precheck
from ..provenance import (
    _dir_commit_lock,
    canonical_json_sha256,
    full_sha256,
    read_run_manifest,
    stale_manifest_inputs,
    write_run_manifest,
)
from ..paths import (
    AUTOMATIC_METRICS_NAME,
    CURATED_METRICS_NAME,
    CURATION_STATUS_NAME,
    EFFECTIVE_CHANNEL_QC_NAME,
    ProjectPaths,
    RecordingLayout,
    list_recording_ids,
)
from ..qc import audit_line_noise, compute_channel_qc, save_qc_outputs, scan_artifacts_closed_loop
from ..recipes import AVAILABLE_RECIPES, run_standard_recipe
from ..review import (
    apply_manual_review,
    commit_manual_review,
    export_unit_review,
    generate_cohort_review_html,
    import_phy_curation,
    prepare_manual_review,
    require_current_review,
)
from ..sorting import compute_sorting_provenance_binding, sort_recording
from ..sua_quality import quality_policy
from ..neuropixels_qc import effective_qc, contact_geometry
from ..neuropixels import diagnostics_valid
from .excel_sheet import compile_experiment_sheet, init_ephys_project
from .reports import generate_qc_report_html, generate_summary_and_methods

PROJECT_PANEL = "Project Workflow Commands"


def _resolve_project_member(raw: Any, project_dir: Path, default_name: str) -> Path:
    """Resolve a `project.yaml` path entry strictly against the project directory being operated on.

    - Missing / blank entry          -> `<project_dir>/<default_name>`.
    - Relative entry (new format)    -> `<project_dir>/<entry>`.
    - Absolute entry inside project  -> kept as-is.
    - Absolute entry that is the DEFAULT layout of ANOTHER project (legacy absolute
      `project.yaml` copied from project A into project B) -> remapped into `project_dir`,
      so `ephys precheck B` / `ephys resume B` can never read or write project A.
    - Any other absolute entry (deliberate external location, e.g. a scratch disk) -> kept.
    """
    default_abs = (project_dir / default_name).resolve()
    if raw is None or not str(raw).strip():
        return default_abs
    cand = Path(str(raw).strip()).expanduser()
    if not cand.is_absolute():
        return (project_dir / cand).resolve()
    cand = cand.resolve()
    try:
        cand.relative_to(project_dir)
        return cand
    except ValueError:
        pass
    other_root = cand.parent
    is_foreign_default_layout = cand.name == default_name and (
        (other_root / "project.yaml").is_file() or not other_root.exists()
    )
    return default_abs if is_foreign_default_layout else cand


def _resolve_context(
    project: Path,
    *,
    config_override: Path | None = None,
    require_config: bool = False,
) -> dict[str, Any]:
    target = Path(project).expanduser().resolve()
    paths = ProjectPaths(target)
    if paths.project_yaml.is_file():
        meta = yaml.safe_load(paths.project_yaml.read_text(encoding="utf-8")) or {}
        deriv = _resolve_project_member(meta.get("derivatives_dir"), target, "derivatives")
        sheet = _resolve_project_member(meta.get("sheet_path"), target, "experiment_sheet.xlsx")
        if config_override is not None:
            cfg_p: Path | None = resolve_config_path(config_override)
        elif require_config:
            cfg_p = resolve_config_path(meta.get("config_path"), base_dir=target)
        else:
            try:
                cfg_p = resolve_config_path(meta.get("config_path"), base_dir=target)
            except FileNotFoundError:
                cfg_p = None
    else:
        deriv = target
        sheet = target / "experiment_sheet.xlsx"
        cfg_p = (
            resolve_config_path(config_override)
            if config_override is not None
            else bundled_config_path("default.yaml")
        )
    hw_path = deriv / "metadata" / "hardware_topology.json"
    hw_cfg = json.loads(hw_path.read_text(encoding="utf-8")) if hw_path.is_file() else {}
    return {
        "project_dir": target,
        "derivatives_dir": deriv,
        "sheet_path": sheet,
        "config_path": cfg_p,
        "hardware": hw_cfg,
        "pair_source_project": meta.get("pair_source_project") if paths.project_yaml.is_file() else None,
    }


def _update_state(project_dir: Path, *, locked_dir: Path | None = None, **updates: Any) -> None:
    import contextlib
    import os

    pdir = Path(project_dir).expanduser().resolve()
    pdir.mkdir(parents=True, exist_ok=True)
    already_locked = locked_dir is not None and pdir == Path(locked_dir).expanduser().resolve()
    lock_ctx = contextlib.nullcontext() if already_locked else _dir_commit_lock(pdir)
    with lock_ctx:
        st_file = pdir / "project_state.json"
        cur = json.loads(st_file.read_text(encoding="utf-8")) if st_file.is_file() else {}
        cur.update(updates)
        cur["updated_at"] = datetime.now(timezone.utc).isoformat()
        fd, tmp_name = tempfile.mkstemp(prefix=".project_state_", suffix=".tmp", dir=str(pdir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(cur, indent=2, ensure_ascii=False) + "\n")
            os.replace(tmp_name, st_file)
        except Exception:
            try:
                Path(tmp_name).unlink(missing_ok=True)
            except Exception:
                pass
            raise


def _clean_opt_str(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return None
    s = str(val).strip()
    return s if s else None


def _clean_stream_id(val: Any) -> str | None:
    """Normalize stream_id without turning integer IDs (0, 1) into float strings ('0.0', '1.0')."""
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return None
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        if float(val).is_integer():
            return str(int(val))
        return str(val).strip() or None
    s = str(val).strip()
    if not s:
        return None
    # Guard against legacy CSV float-coerced integer stream IDs (e.g. "0.0" -> "0")
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        return s[:-2]
    return s


def _remove_table_pair(directory: Path, stem: str) -> None:
    for ext in (".parquet", ".csv"):
        p = directory / f"{stem}{ext}"
        if p.exists():
            p.unlink()


def _parse_notch_mode(raw: Any) -> str:
    """Normalize `lfp.notch_mode` handling YAML 1.1 booleans (`on` -> True, `off` -> False) and `'auto'`."""
    if isinstance(raw, bool):
        return "on" if raw else "off"
    if raw is None:
        return "off"
    s = str(raw).strip().lower()
    if s in {"on", "true", "yes", "1"}:
        return "on"
    if s == "auto":
        return "auto"
    if s in {"off", "false", "no", "0", ""}:
        return "off"
    raise ValueError(f"Invalid lfp.notch_mode={raw!r}; expected 'off', 'on', or 'auto'.")


def _open_row_stream(row: dict[str, Any], domain: str = "WBC", *, base_dir: Path | None = None) -> Any:
    """FIX (P1): Forward stream_id, stream_name, and gain_to_uV (supports multi-stream Plexon/Intan).

    When `domain == "LFP"` points to an independent LFP file (`lfp_file_path` distinct from WBC
    `file_path`/`wbc_file_path`), NEVER silently inherit WBC `sampling_rate_hz`, `file_format`,
    `dtype`, `num_channels`, `channel_ids`, or `gain_to_uV`: headerless formats (`.npy`, `.bin`,
    `.dat`, `.raw`) MUST declare explicit `lfp_sampling_rate_hz` or fail closed in `precheck`.
    """
    dom = domain.upper()
    rid = str(row.get("recording_id", "")).strip()
    pref = "wbc" if dom == "WBC" else "lfp"

    def _res_path(raw_s: str | None) -> str | None:
        if not raw_s:
            return None
        p = Path(raw_s).expanduser()
        if not p.is_absolute() and base_dir is not None:
            return str((Path(base_dir).expanduser().resolve() / p).resolve())
        return str(p.resolve())

    wbc_fpath = _res_path(_clean_opt_str(row.get("wbc_file_path")) or _clean_opt_str(row.get("file_path")))
    lfp_fpath = _res_path(_clean_opt_str(row.get("lfp_file_path")))
    has_distinct_lfp_file = False
    if dom == "LFP" and lfp_fpath:
        if not wbc_fpath:
            has_distinct_lfp_file = True
        else:
            has_distinct_lfp_file = Path(lfp_fpath) != Path(wbc_fpath)
    fpath = lfp_fpath if (dom == "LFP" and lfp_fpath) else wbc_fpath
    if not fpath:
        raise FileNotFoundError(f"Recording {rid!r} lacks {domain} file_path")

    has_separate_lfp_stream = dom == "LFP" and (
        has_distinct_lfp_file
        or _clean_stream_id(row.get("lfp_stream_id")) is not None
        or _clean_opt_str(row.get("lfp_stream_name")) is not None
    )

    if has_distinct_lfp_file:
        fs = _clean_opt_str(row.get("lfp_sampling_rate_hz"))
        fmt = _clean_opt_str(row.get("lfp_file_format"))
        dt = _clean_opt_str(row.get("lfp_dtype"))
        nch = _clean_opt_str(row.get("lfp_num_channels")) or _clean_opt_str(row.get("lfp_n_channels"))
        cids = _clean_opt_str(row.get("lfp_channel_ids"))
        sid = _clean_stream_id(row.get("lfp_stream_id"))
        sname = _clean_opt_str(row.get("lfp_stream_name"))
        gain = _clean_opt_str(row.get("lfp_gain_to_uV"))
        resolved_fmt = detect_file_format(Path(fpath), explicit_format=fmt)
        is_headerless = resolved_fmt in {"npy", "binary"}
        if is_headerless and fs is None:
            raise ValueError(
                f"Recording {rid!r} specifies an independent headerless LFP file ({fpath}) without "
                "'lfp_sampling_rate_hz'. Fill 'lfp_sampling_rate_hz' in the Recordings sheet before "
                "running `ephys precheck` (refusing to inherit WBC sampling_rate_hz)."
            )
    elif has_separate_lfp_stream:
        fs = _clean_opt_str(row.get("lfp_sampling_rate_hz"))
        fmt = _clean_opt_str(row.get("lfp_file_format")) or _clean_opt_str(row.get("file_format"))
        dt = _clean_opt_str(row.get("lfp_dtype"))
        nch = _clean_opt_str(row.get("lfp_num_channels")) or _clean_opt_str(row.get("lfp_n_channels"))
        cids = _clean_opt_str(row.get("lfp_channel_ids"))
        sid = _clean_stream_id(row.get("lfp_stream_id"))
        sname = _clean_opt_str(row.get("lfp_stream_name"))
        gain = _clean_opt_str(row.get("lfp_gain_to_uV"))
    else:
        fs = _clean_opt_str(row.get(f"{pref}_sampling_rate_hz")) or _clean_opt_str(row.get("sampling_rate_hz"))
        fmt = _clean_opt_str(row.get(f"{pref}_file_format")) or _clean_opt_str(row.get("file_format"))
        dt = _clean_opt_str(row.get(f"{pref}_dtype")) or _clean_opt_str(row.get("dtype"))
        nch = (
            _clean_opt_str(row.get(f"{pref}_num_channels"))
            or _clean_opt_str(row.get(f"{pref}_n_channels"))
            or _clean_opt_str(row.get("num_channels"))
            or _clean_opt_str(row.get("n_channels"))
        )
        cids = _clean_opt_str(row.get(f"{pref}_channel_ids")) or _clean_opt_str(row.get("channel_ids"))
        sid = _clean_stream_id(row.get(f"{pref}_stream_id")) or _clean_stream_id(row.get("stream_id"))
        sname = _clean_opt_str(row.get(f"{pref}_stream_name")) or _clean_opt_str(row.get("stream_name"))
        gain = _clean_opt_str(row.get(f"{pref}_gain_to_uV")) or _clean_opt_str(row.get("gain_to_uV"))
    return open_stream_recording(
        fpath,
        stream_domain=domain,
        file_format=fmt,
        sampling_rate_hz=float(fs) if fs is not None else None,
        dtype=dt,
        num_channels=int(float(nch)) if nch is not None else None,
        channel_ids=cids,
        stream_id=sid,
        stream_name=sname,
        gain_to_uV=float(gain) if gain is not None else None,
    )


def collect_doctor_report(target_dir: Path | None = None) -> dict[str, Any]:
    pkgs = {}
    for name in ("numpy", "scipy", "pandas", "statsmodels", "pyarrow", "matplotlib", "sklearn", "spikeinterface", "neo", "mountainsort5", "kilosort", "openpyxl"):
        pkgs[name] = importlib.util.find_spec(name) is not None
    cuda = False
    gpu_name = None
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            cuda = bool(torch.cuda.is_available())
            gpu_name = str(torch.cuda.get_device_name(0)) if cuda else None
        except Exception:
            pass
    probe = Path(target_dir).expanduser().resolve() if target_dir else Path.cwd()
    anchor = probe if probe.exists() else probe.parent
    usage = shutil.disk_usage(anchor)
    sorters = {
        "mountainsort5": bool(pkgs.get("mountainsort5", False)),
        "kilosort4": bool(pkgs.get("kilosort", False)),
        "mock_threshold": True,
    }
    return {
        "pipeline_version": __version__,
        "python": sys.executable,
        "packages": pkgs,
        "sorters": sorters,
        "cuda_available": cuda,
        "cuda_device": gpu_name,
        "free_disk_gib": round(usage.free / (1024.0**3), 2),
        "core_ready": all(pkgs[k] for k in ("numpy", "scipy", "pandas", "pyarrow", "sklearn", "spikeinterface")),
    }


def register_project_commands(app: typer.Typer) -> None:
    @app.command("doctor", rich_help_panel=PROJECT_PANEL)
    def doctor_cmd(
        project_dir: Annotated[Path | None, typer.Option("--dir", "-d")] = None,
        as_json: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        """Check Python environment, SpikeInterface, sorters, GPU/CUDA, and free disk space."""
        rep = collect_doctor_report(project_dir)
        if as_json:
            typer.echo(json.dumps(rep, indent=2))
            return
        typer.echo(f"EphysFlow v{rep['pipeline_version']} ({rep['python']})")
        typer.echo(f"  Core Ready      : {'YES' if rep['core_ready'] else 'NO'}")
        srt = rep.get("sorters") or {}
        typer.echo(
            f"  Sorters         : mountainsort5={'YES' if srt.get('mountainsort5') else 'NO (default sorter missing!)'}, "
            f"kilosort4={'YES' if srt.get('kilosort4') else 'NO (optional)'}, mock_threshold=YES"
        )
        typer.echo(f"  CUDA GPU        : {rep['cuda_available']}" + (f" ({rep['cuda_device']})" if rep["cuda_device"] else ""))
        typer.echo(f"  Free Disk Space : {rep['free_disk_gib']} GiB")

    @app.command("init", rich_help_panel=PROJECT_PANEL)
    def init_cmd(
        raw_dir: Annotated[list[Path], typer.Option("--raw-dir", help="Folder(s) or single file(s) of raw recordings (repeatable).")],
        out: Annotated[Path, typer.Option("--out", "-o", help="New project directory to initialize.")],
        template: Annotated[str, typer.Option("--template", "-t")] = "evoked-psth",
        file_glob: Annotated[str | None, typer.Option("--file-glob", help="Comma-separated filename patterns to scan.")] = None,
        sampling_rate_hz: Annotated[float | None, typer.Option("--fs", help="Sampling rate for headerless .npy/.bin inputs.")] = None,
        events_csv: Annotated[Path | None, typer.Option("--events-csv", help="Optional CSV/Parquet to pre-populate the Events sheet.")] = None,
        epochs_csv: Annotated[Path | None, typer.Option("--epochs-csv", help="Optional CSV/Parquet to pre-populate the Epochs sheet.")] = None,
        regions_csv: Annotated[Path | None, typer.Option("--regions-csv", help="Optional CSV/Parquet to pre-populate the Regions sheet.")] = None,
        geometry_csv: Annotated[Path | None, typer.Option("--geometry-csv", help="Optional CSV/Parquet to pre-populate the Geometry sheet.")] = None,
        overwrite: Annotated[bool, typer.Option("--overwrite")] = False,
        n_jobs: Annotated[int | None, typer.Option("--jobs", "-j", help="Worker processes for parallel multi-file header inspection (auto-scales for multi-.plx cohorts).")] = None,
    ) -> None:
        """Scan raw recordings and generate pre-filled `experiment_sheet.xlsx` + `project.yaml`."""
        init_kwargs: dict[str, Any] = {
            "template": template,
            "sampling_rate_hz": sampling_rate_hz,
            "overwrite": overwrite,
        }
        if n_jobs is not None:
            init_kwargs["n_jobs"] = n_jobs
        if file_glob is not None and str(file_glob).strip():
            init_kwargs["file_glob"] = str(file_glob).strip()
        if events_csv is not None:
            init_kwargs["events_csv"] = events_csv
        if epochs_csv is not None:
            init_kwargs["epochs_csv"] = epochs_csv
        if regions_csv is not None:
            init_kwargs["regions_csv"] = regions_csv
        if geometry_csv is not None:
            init_kwargs["geometry_csv"] = geometry_csv
        raw_arg: Path | list[Path] = raw_dir[0] if len(raw_dir) == 1 else list(raw_dir)
        meta = init_ephys_project(raw_arg, out, **init_kwargs)
        _update_state(Path(meta["project_dir"]), phase="initialized", n_recordings=meta["n_recordings_discovered"])
        typer.echo(f"Initialized EphysFlow project at {meta['project_dir']}")
        if meta.get("n_unresolved"):
            typer.echo(f"WARNING: {meta['n_unresolved']} unresolved recording(s). See Recordings.inspection_error.", err=True)
        typer.echo(f"  Recordings discovered : {meta['n_recordings_discovered']}")
        typer.echo(f"  1) Fill Hardware (electrode_type, sorting_mode, design) & Recordings in: {meta['sheet_path']}")
        typer.echo(f"  2) Run pre-sorting QC : ephys precheck {meta['project_dir']}")

    @app.command("precheck", rich_help_panel=PROJECT_PANEL)
    def precheck_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder containing project.yaml.")],
        config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
        recording_id: Annotated[list[str] | None, typer.Option("--recording-id", help="Optional recording ID(s) to precheck (repeatable).")] = None,
        skip_completed: Annotated[bool, typer.Option("--skip-completed/--no-skip-completed", help="Reuse per-recording QC/LFP outputs whose provenance manifest matches current raw files, metadata, and config.")] = True,
        force: Annotated[bool, typer.Option("--force", "-f", help="Force full recomputation of target recordings even when fresh cached outputs exist.")] = False,
    ) -> None:
        """Compile `experiment_sheet.xlsx`, enforce hardware/design gates, run chunked QC + drift + LFP, render `qc_report.html`."""
        ctx = _resolve_context(project, config_override=config, require_config=True)
        deriv: Path = ctx["derivatives_dir"]
        deriv.mkdir(parents=True, exist_ok=True)
        precheck_manifest_p = deriv / "qc_precheck_manifest.json"

        cfg = load_config(ctx["config_path"])
        # Validate critical config subtrees upfront before modifying metadata or manifests on disk
        if not isinstance(cfg.get("qc"), dict) or not isinstance(cfg.get("lfp"), dict) or not isinstance(cfg["lfp"].get("bands"), dict):
            raise ValueError("Invalid configuration: expected dict sections 'qc', 'lfp', and 'lfp.bands'.")

        meta_dir = deriv / "metadata"
        staging_dir = Path(tempfile.mkdtemp(prefix=".metadata_staging_", dir=str(deriv)))
        sheet_sha_at_compile: str | None = None
        try:
            if ctx["sheet_path"].is_file():
                sheet_sha_at_compile = full_sha256(ctx["sheet_path"])
                comp = compile_experiment_sheet(ctx["sheet_path"], staging_dir)
                active_meta = staging_dir
                hw_cfg = comp["hardware"]
            else:
                comp = None
                active_meta = meta_dir
                hw_cfg = ctx["hardware"]
                if staging_dir.exists():
                    shutil.rmtree(staging_dir)

            rec_df = read_table(active_meta / "recordings.csv")
            if comp is None and bool(hw_cfg.get("recording_is_animal", False)):
                if "animal_id" not in rec_df.columns:
                    rec_df["animal_id"] = rec_df["recording_id"].astype(str).str.strip()
                    rec_df.to_csv(active_meta / "recordings.csv", index=False)
                else:
                    blank_a = rec_df["animal_id"].isna() | rec_df["animal_id"].astype(str).str.strip().eq("")
                    if blank_a.any():
                        rec_df.loc[blank_a, "animal_id"] = rec_df.loc[blank_a, "recording_id"].astype(str).str.strip()
                        rec_df.to_csv(active_meta / "recordings.csv", index=False)
            ev_df = read_table(active_meta / "events.csv") if (active_meta / "events.csv").is_file() else pd.DataFrame()
            ep_df = read_table(active_meta / "epochs.csv") if (active_meta / "epochs.csv").is_file() else pd.DataFrame()
            gdf_pre = read_table(active_meta / "geometry.csv") if (active_meta / "geometry.csv").is_file() else None
            reg_df_pre = read_table(active_meta / "regions.csv") if (active_meta / "regions.csv").is_file() else None
            mode = str(hw_cfg.get("sorting_mode", "per_channel"))
            sorter = str(hw_cfg.get("sorter_name", cfg["sorting"]["primary_sorter"]))
            reref_mode_cfg = str(hw_cfg.get("lfp_rereference_mode") or cfg["lfp"].get("rereference_mode", "none")).strip().lower()
            allow_cross_reg_lfp = bool(hw_cfg.get("allow_cross_region_reference", False))

            all_rec_ids = rec_df["recording_id"].astype(str).str.strip().tolist()
            selected_rids: set[str] | None = None
            if recording_id:
                req_rids = [str(r).strip() for r in recording_id if str(r).strip()]
                unknown_rids = sorted(set(req_rids) - set(all_rec_ids))
                if unknown_rids:
                    raise typer.BadParameter(
                        f"Unknown --recording-id value(s) {unknown_rids}; available recordings: {all_rec_ids}"
                    )
                selected_rids = set(req_rids)

            # Resolve inherited QC / drift defaults without mutating cfg["qc"] (so qc_lfp_config_sha256 stays
            # consistent across precheck, upstream, and resume while effective QC/drift honor filtering.spike_low_hz).
            filt_spike_low = float((cfg.get("filtering") or {}).get("spike_low_hz", 300.0))
            eff_qc_cfg = effective_qc(cfg)
            if "neuropixels_adc_mode" in eff_qc_cfg:
                quality_policy(hw_cfg["electrode_type"], cfg["quality"])
            if eff_qc_cfg.get("spike_low_hz") is None:
                eff_qc_cfg["spike_low_hz"] = filt_spike_low
            eff_drift_cfg = dict(cfg.get("drift_audit") or {})
            if eff_drift_cfg.get("spike_low_hz") is None:
                eff_drift_cfg["spike_low_hz"] = filt_spike_low
            if eff_drift_cfg.get("mask_padding_sec") is None:
                eff_drift_cfg["mask_padding_sec"] = float(eff_qc_cfg.get("mask_padding_sec", 0.5))

            cur_ql_sha = canonical_json_sha256({"qc": cfg["qc"], "lfp": cfg["lfp"]})
            eff_qd_sha = compute_effective_qc_drift_lfp_sha256(cfg)
            persist_trace_cfg = bool(cfg["lfp"].get("persist_decimated_trace", True))
            geom_sha = (
                canonical_json_sha256(gdf_pre.fillna("").astype(str).to_dict(orient="records"))
                if (gdf_pre is not None and not gdf_pre.empty)
                else "empty"
            )

            def _slice_sha(df_tbl: pd.DataFrame, rid_val: str) -> str:
                if df_tbl is None or df_tbl.empty or "recording_id" not in df_tbl.columns:
                    return "empty"
                sub_t = df_tbl.loc[df_tbl["recording_id"].astype(str).str.strip() == rid_val]
                if sub_t.empty:
                    return "empty"
                return canonical_json_sha256(sub_t.fillna("").astype(str).to_dict(orient="records"))

            def _regions_sha(df_tbl: pd.DataFrame | None, rid_val: str) -> str:
                if df_tbl is None or df_tbl.empty:
                    return "empty"
                if "recording_id" in df_tbl.columns:
                    r_col = df_tbl["recording_id"].astype(object).where(df_tbl["recording_id"].notna(), "").astype(str).str.strip()
                    sub_t = df_tbl.loc[r_col.isin({"", rid_val})]
                else:
                    sub_t = df_tbl
                if sub_t.empty:
                    return "empty"
                return canonical_json_sha256(sub_t.fillna("").astype(str).to_dict(orient="records"))

            rec_rows_all = rec_df.to_dict(orient="records")
            expected_rec_states: dict[str, dict[str, Any]] = {}
            rec_src_paths_map: dict[str, list[Path]] = {}
            rec_cache_valid: dict[str, bool] = {}
            actual_stream_rates: dict[str, dict[str, float]] = {}
            lfp_stream_coverage: dict[str, dict[str, float]] = {}

            def _probe_rec_precheck_cache(rid_r: str) -> tuple[bool, dict[str, float] | None, dict[str, float] | None]:
                exp_state = expected_rec_states.get(rid_r)
                if exp_state is None:
                    return False, None, None
                lay_r = RecordingLayout(deriv, rid_r, sorting_mode=mode, sorter=sorter)
                rec_mf_p = lay_r.qc / "precheck_recording_manifest.json"
                rec_mf = read_run_manifest(rec_mf_p) if rec_mf_p.is_file() else None
                rec_extra = (rec_mf.get("extra") or {}) if isinstance(rec_mf, dict) else {}
                cached_rates = rec_extra.get("actual_stream_rates")
                cached_cov = rec_extra.get("lfp_stream_coverage")
                needs_trace_file = bool(
                    persist_trace_cfg
                    and isinstance(cached_cov, dict)
                    and float(cached_cov.get("duration_s", 0.0) or 0.0) > 0.0
                )
                n_lfp_ch_cached = int(rec_extra.get("n_lfp_ref_channels", 1))
                expect_bp_file = bool(rec_extra.get("has_lfp_band_power", n_lfp_ch_cached > 0))
                cur_seed = int(cfg.get("project", {}).get("random_seed", 1729))
                seed_ok = int(rec_extra.get("random_seed", 1729)) == cur_seed
                band_ver_ok = (
                    str(rec_extra.get("lfp_band_algorithm_version", LFP_BAND_ALGORITHM_VERSION)) == str(LFP_BAND_ALGORITHM_VERSION)
                    and str(rec_extra.get("lfp_band_integration_algorithm", LFP_BAND_INTEGRATION_ALGORITHM)) == str(LFP_BAND_INTEGRATION_ALGORITHM)
                )
                derived_shas_ok = precheck_products_valid(lay_r, rec_extra)
                phases_ok = (
                    "has_event_pre_onset_phases" not in rec_extra
                    or (lay_r.lfp / "event_pre_onset_phases.parquet").is_file() == bool(rec_extra["has_event_pre_onset_phases"])
                )
                ep_bp_ok = (
                    "has_epoch_band_power" not in rec_extra
                    or (lay_r.lfp / "lfp_epoch_band_power.parquet").is_file() == bool(rec_extra["has_epoch_band_power"])
                )
                sep_lfp_ok = (
                    not bool(rec_extra.get("has_separate_lfp", False))
                    or (lay_r.artifacts / "lfp_channel_qc_effective.parquet").is_file()
                )
                is_valid = bool(
                    isinstance(rec_mf, dict)
                    and seed_ok
                    and band_ver_ok
                    and all(rec_extra.get(k_e) == v_e for k_e, v_e in exp_state.items())
                    and isinstance(cached_rates, dict)
                    and "wbc_sampling_rate_hz" in cached_rates
                    and isinstance(cached_cov, dict)
                    and (lay_r.qc / "qc_summary.json").is_file()
                    and (lay_r.artifacts / EFFECTIVE_CHANNEL_QC_NAME).is_file()
                    and (lay_r.artifacts / "bad_intervals.parquet").is_file()
                    and (lay_r.drift_audit / "drift_audit_summary.json").is_file()
                    and ((not expect_bp_file) or (lay_r.lfp / "lfp_band_power.parquet").is_file())
                    and ((not needs_trace_file) or n_lfp_ch_cached == 0 or (lay_r.lfp / "lfp_trace_1khz.npz").is_file())
                    and phases_ok
                    and ep_bp_ok
                    and sep_lfp_ok
                    and derived_shas_ok
                )
                return is_valid, (dict(cached_rates) if is_valid else None), (dict(cached_cov) if is_valid else None)

            for r_row in rec_rows_all:
                rid_r = str(r_row["recording_id"]).strip()
                r_paths, r_bind_map = compute_precheck_source_bindings(
                    pd.DataFrame([r_row]),
                    actual_stream_rates=None,
                    base_dir=ctx["project_dir"],
                )
                rec_src_paths_map[rid_r] = r_paths
                expected_rec_states[rid_r] = {
                    "recording_id": rid_r,
                    "precheck_schema": PRECHECK_SCHEMA,
                    "qc_lfp_config_sha256": cur_ql_sha,
                    "effective_qc_drift_config_sha256": eff_qd_sha,
                    "lfp_rereference_mode": reref_mode_cfg,
                    "allow_rereference_nonnative_input": bool(hw_cfg.get("allow_rereference_nonnative_input", False)),
                    "allow_cross_region_reference": allow_cross_reg_lfp,
                    "lfp_persist_decimated_trace": persist_trace_cfg,
                    "source_binding": r_bind_map.get(rid_r),
                    "events_slice_sha256": _slice_sha(ev_df, rid_r),
                    "epochs_slice_sha256": _slice_sha(ep_df, rid_r),
                    "regions_slice_sha256": _regions_sha(reg_df_pre, rid_r),
                    "geometry_sha256": geom_sha,
                }
                is_valid_cache, cached_rates_r, cached_cov_r = _probe_rec_precheck_cache(rid_r)
                rec_cache_valid[rid_r] = is_valid_cache
                if is_valid_cache and cached_rates_r is not None and cached_cov_r is not None:
                    actual_stream_rates[rid_r] = cached_rates_r
                    lfp_stream_coverage[rid_r] = cached_cov_r

            notch_mode_norm = _parse_notch_mode(cfg["lfp"].get("notch_mode", "off"))
            target_rec_rows = [
                row for row in rec_rows_all
                if selected_rids is None or str(row["recording_id"]).strip() in selected_rids
            ]

            eff_skip_completed = bool(skip_completed and not force)
            # Invalidate existing precheck seal under the commit lock ONLY when at least one target
            # recording will actually be recomputed!
            will_recompute_any = any(
                not (eff_skip_completed and rec_cache_valid.get(str(r["recording_id"]).strip(), False))
                for r in target_rec_rows
            )
            if will_recompute_any:
                with _dir_commit_lock(deriv):
                    if precheck_manifest_p.exists():
                        precheck_manifest_p.unlink()

            for row in target_rec_rows:
                rid = str(row["recording_id"]).strip()
                lay = RecordingLayout(deriv, rid, sorting_mode=mode, sorter=sorter)
                if eff_skip_completed and rec_cache_valid.get(rid, False):
                    typer.echo(f"  [{rid}] reusing fresh precheck cache (pass --force to recompute)")
                    continue
                wbc_rec = _open_row_stream(row, "WBC", base_dir=ctx["project_dir"])
                actual_stream_rates[rid] = {"wbc_sampling_rate_hz": float(wbc_rec.get_sampling_frequency())}
                first_tick = _clean_opt_str(row.get("wb_first_tick_s"))
                if first_tick is not None and not np.isclose(
                    float(first_tick), get_recording_start_time_s(wbc_rec), rtol=0.0, atol=1e-10
                ):
                    raise ValueError(f"{rid}: PLX workbook clock disagrees with WB stream. Verify wbc_stream_id.")
                options = {}
                if "neuropixels_adc_mode" in eff_qc_cfg:
                    options["contact_geometry"] = contact_geometry(gdf_pre, rid)
                qc_init, qc_sum = compute_channel_qc(
                    wbc_rec, recording_id=rid, stream_domain="WBC", qc_cfg=eff_qc_cfg, **options
                )

                # Fail closed if any declared event lies outside [0, measured duration_s]
                wbc_sf = float(wbc_rec.get_sampling_frequency())
                wbc_dur_s = float(qc_sum.get("duration_s", 0.0))
                # Absorb 4-decimal workbook duration_s rounding (<=50 us) and 1-sample drift while
                # still failing closed on genuinely out-of-bounds timestamps (>100 us past end).
                end_round_tol_s = max(1.0 / max(wbc_sf, 1.0) + 1e-6, 1.0e-4)
                if not ev_df.empty and wbc_dur_s > 0.0 and {"recording_id", "event_time_s"} <= set(ev_df.columns):
                    rec_ev_chk = ev_df.loc[ev_df["recording_id"].astype(str).str.strip() == rid]
                    if not rec_ev_chk.empty:
                        ev_ts_chk = pd.to_numeric(rec_ev_chk["event_time_s"], errors="coerce").to_numpy(float)
                        bad_ev_m = (~np.isfinite(ev_ts_chk)) | (ev_ts_chk < 0.0) | (ev_ts_chk > wbc_dur_s + end_round_tol_s)
                        if np.any(bad_ev_m):
                            bad_vals = [float(x) for x in ev_ts_chk[bad_ev_m][:5]]
                            raise ValueError(
                                f"Out-of-bounds event timestamp(s) for recording {rid!r}: {bad_vals} s "
                                f"exceed measured recording duration [0.0, {wbc_dur_s:.6f}] s."
                            )

                # Fail closed if any declared epoch extends outside [0, measured duration_s]
                if not ep_df.empty and wbc_dur_s > 0.0 and "recording_id" in ep_df.columns:
                    ep_s_col = "start_s" if "start_s" in ep_df.columns else ("epoch_start_sec" if "epoch_start_sec" in ep_df.columns else None)
                    ep_e_col = "stop_s" if "stop_s" in ep_df.columns else ("epoch_stop_sec" if "epoch_stop_sec" in ep_df.columns else None)
                    if ep_s_col is not None and ep_e_col is not None:
                        rec_ep_mask = ep_df["recording_id"].astype(str).str.strip() == rid
                        rec_ep_chk = ep_df.loc[rec_ep_mask]
                        if not rec_ep_chk.empty:
                            ep_starts = pd.to_numeric(rec_ep_chk[ep_s_col], errors="coerce").to_numpy(float)
                            ep_stops = pd.to_numeric(rec_ep_chk[ep_e_col], errors="coerce").to_numpy(float)
                            bad_ep_m = (
                                (~np.isfinite(ep_starts))
                                | (~np.isfinite(ep_stops))
                                | (ep_starts < 0.0)
                                | (ep_stops <= ep_starts)
                                | (ep_stops > wbc_dur_s + end_round_tol_s)
                            )
                            if np.any(bad_ep_m):
                                bad_wins = [
                                    (float(s_v), float(e_v))
                                    for s_v, e_v in zip(ep_starts[bad_ep_m][:5], ep_stops[bad_ep_m][:5])
                                ]
                                raise ValueError(
                                    f"Out-of-bounds epoch window(s) for recording {rid!r}: {bad_wins} s "
                                    f"exceed measured recording duration [0.0, {wbc_dur_s:.6f}] s."
                                )
                            clamp_m = np.isfinite(ep_stops) & (ep_stops > wbc_dur_s) & (ep_stops <= wbc_dur_s + end_round_tol_s)
                            if np.any(clamp_m):
                                ep_df.loc[rec_ep_chk.index[clamp_m], ep_e_col] = wbc_dur_s

                qc_eff, bad_df, art_sum = scan_artifacts_closed_loop(
                    wbc_rec, qc_init, recording_id=rid, stream_domain="WBC", qc_cfg=eff_qc_cfg
                )
                usable_ids = qc_eff.loc[qc_eff["is_usable"].astype(bool), "channel_id"].astype(str).tolist()
                ln_sum = audit_line_noise(
                    wbc_rec, usable_ids, recording_id=rid, candidate_freqs_hz=eff_qc_cfg.get("line_noise_freqs_hz", (50.0, 60.0))
                )

                # FIX (P1-3 & P1-4): Dedicated LFP QC/masking for separate LFP streams, AND
                # anti-aliased full-recording decimation + JOINT (GLOBAL+WBC+LFP) masking when derived from WBC!
                has_separate_lfp = any(
                    _clean_opt_str(row.get(col)) is not None
                    for col in ("lfp_file_path", "lfp_stream_id", "lfp_stream_name")
                )
                if has_separate_lfp:
                    lfp_rec = _open_row_stream(row, "LFP", base_dir=ctx["project_dir"])
                    wbc_t0_s = get_recording_start_time_s(wbc_rec)
                    lfp_t0_s = get_recording_start_time_s(lfp_rec)
                    lfp_offset_s = float(lfp_t0_s - wbc_t0_s)
                    actual_stream_rates[rid]["lfp_sampling_rate_hz"] = float(lfp_rec.get_sampling_frequency())
                    lfp_qc_init, _ = compute_channel_qc(lfp_rec, recording_id=rid, stream_domain="LFP", qc_cfg=eff_qc_cfg)
                    lfp_qc_eff, lfp_bad_df, _ = scan_artifacts_closed_loop(
                        lfp_rec, lfp_qc_init, recording_id=rid, stream_domain="LFP", qc_cfg=eff_qc_cfg
                    )
                    lfp_usable_ids = lfp_qc_eff.loc[lfp_qc_eff["is_usable"].astype(bool), "channel_id"].astype(str).tolist()
                    lfp_ln_sum = audit_line_noise(
                        lfp_rec, lfp_usable_ids, recording_id=rid, candidate_freqs_hz=eff_qc_cfg.get("line_noise_freqs_hz", (50.0, 60.0))
                    )
                    lfp_bad_for_spectra = lfp_bad_df
                    if lfp_offset_s != 0.0 and not lfp_bad_df.empty:
                        lfp_bad_phys = lfp_bad_df.copy()
                        lfp_bad_phys["start_s"] = pd.to_numeric(lfp_bad_phys["start_s"], errors="coerce") + lfp_offset_s
                        lfp_bad_phys["stop_s"] = pd.to_numeric(lfp_bad_phys["stop_s"], errors="coerce") + lfp_offset_s
                    else:
                        lfp_bad_phys = lfp_bad_df
                    combined_bad_df = bad_df
                    if not lfp_bad_phys.empty:
                        combined_bad_df = lfp_bad_phys if bad_df.empty else pd.concat([bad_df, lfp_bad_phys], ignore_index=True)
                    write_table_pair(lay.qc, "lfp_channel_qc", lfp_qc_init)
                    write_table_pair(lay.artifacts, "lfp_channel_qc_effective", lfp_qc_eff)
                    (lay.qc / "lfp_line_noise_summary.json").write_text(
                        json.dumps(lfp_ln_sum, indent=2) + "\n", encoding="utf-8"
                    )
                    lfp_mask_domain = "LFP"
                else:
                    lfp_rec = wbc_rec
                    lfp_offset_s = 0.0
                    lfp_usable_ids = usable_ids
                    lfp_ln_sum = ln_sum
                    lfp_bad_for_spectra = bad_df
                    combined_bad_df = bad_df
                    lfp_mask_domain = "JOINT"
                    _remove_table_pair(lay.qc, "lfp_channel_qc")
                    _remove_table_pair(lay.artifacts, "lfp_channel_qc_effective")
                    if (lay.qc / "lfp_line_noise_summary.json").exists():
                        (lay.qc / "lfp_line_noise_summary.json").unlink()

                save_qc_outputs(lay.qc, lay.artifacts, qc_init, qc_eff, combined_bad_df, qc_sum, art_sum, ln_sum)

                drift_df, drift_sum = audit_recording_drift(
                    wbc_rec, recording_id=rid, usable_channel_ids=usable_ids, bad_intervals=combined_bad_df, drift_cfg=eff_drift_cfg
                )
                save_drift_audit(lay.drift_audit, drift_df, drift_sum)

                # Anti-aliased full-recording LFP extraction (zero 600s cap, zero folding/aliasing!)
                lfp_arr, lfp_sf = extract_antialiased_lfp(lfp_rec, lfp_usable_ids, target_sf_hz=1000.0)
                lfp_dur_s = lfp_arr.shape[0] / lfp_sf if lfp_sf > 0 else 0.0
                lfp_stream_coverage[rid] = {
                    "start_s": float(lfp_offset_s),
                    "stop_s": float(lfp_offset_s + lfp_dur_s),
                    "duration_s": float(lfp_dur_s),
                }
                if has_separate_lfp:
                    (lay.qc / "lfp_qc_summary.json").write_text(
                        json.dumps(
                            {
                                "recording_id": rid,
                                "stream_id": "LFP",
                                "lfp_start_time_s": float(lfp_offset_s),
                                "lfp_stop_time_s": float(lfp_offset_s + lfp_dur_s),
                                "lfp_duration_s": float(lfp_dur_s),
                                "sampling_rate_hz": float(lfp_rec.get_sampling_frequency()),
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                elif (lay.qc / "lfp_qc_summary.json").exists():
                    (lay.qc / "lfp_qc_summary.json").unlink()
                pad_s = float(cfg["qc"].get("mask_padding_sec", 0.5))

                spans_by_ch = {
                    ch: subtract_intervals(
                        0.0,
                        lfp_dur_s,
                        domain_masks_for_recording(
                            lfp_bad_for_spectra,
                            rid,
                            domain=lfp_mask_domain,
                            channel_ids=[ch],
                            pad_s=pad_s,
                            total_duration_s=lfp_dur_s,
                        ),
                    )
                    for ch in lfp_usable_ids
                }
                common_clean = subtract_intervals(
                    0.0,
                    lfp_dur_s,
                    domain_masks_for_recording(
                        lfp_bad_for_spectra,
                        rid,
                        domain=lfp_mask_domain,
                        channel_ids=lfp_usable_ids,
                        pad_s=pad_s,
                        total_duration_s=lfp_dur_s,
                    ),
                )
                explicit_mains_hz = cfg["lfp"].get("mains_freq_hz")
                if notch_mode_norm == "on":
                    if explicit_mains_hz is not None:
                        active_notches = [float(explicit_mains_hz)]
                    elif lfp_ln_sum.get("dominant_mains_hz"):
                        active_notches = [float(lfp_ln_sum["dominant_mains_hz"])]
                    else:
                        active_notches = []
                elif notch_mode_norm == "auto":
                    if lfp_ln_sum.get("dominant_mains_hz"):
                        active_notches = [float(explicit_mains_hz)] if explicit_mains_hz is not None else [float(lfp_ln_sum["dominant_mains_hz"])]
                    else:
                        active_notches = []
                else:
                    active_notches = []
                # Keep the declared primary path. A high mains peak gets a separate,
                # mask-matched sensitivity comparison, never an automatic change of endpoint.
                mains = float(explicit_mains_hz or lfp_ln_sum.get("dominant_mains_hz") or 0.0)
                compare_notch = (
                    str(lfp_ln_sum.get("severity")) in {"moderate", "high"}
                    and 0 < mains < 0.48 * lfp_sf and bool(lfp_usable_ids)
                    and bool(cfg["lfp"].get("notch_sensitivity", True))
                )
                alternate = None
                if active_notches or compare_notch:
                    filtered, _ = apply_per_channel_notch(
                        lfp_arr, lfp_sf, lfp_usable_ids, spans_by_ch,
                        notch_freqs_hz=active_notches or [mains],
                        notch_q=float(cfg["lfp"].get("notch_q", 30.0)),
                        min_settle_factor=float(cfg["lfp"].get("notch_min_settle_factor", 3.0)),
                    )
                    if compare_notch:
                        alternate = lfp_arr if active_notches else filtered
                    if active_notches:
                        lfp_arr = filtered
                    del filtered

                lfp_src_domain_rec = "LFP" if has_separate_lfp else "WBC"
                lfp_in_ref = (_clean_opt_str(row.get("lfp_input_reference")) or "unknown").lower()
                validate_input_reference_status(
                    lfp_in_ref,
                    reref_mode_cfg,
                    allow_rereference_nonnative_input=bool(hw_cfg.get("allow_rereference_nonnative_input", False)),
                    context=f"recording {rid!r} LFP",
                )
                reference_options = dict(
                    mode=reref_mode_cfg,
                    geometry_df=gdf_pre,
                    lfp_input_reference=lfp_in_ref,
                    recording_id=rid,
                    regions_df=reg_df_pre,
                    lfp_source_domain=lfp_src_domain_rec,
                    allow_cross_region_reference=allow_cross_reg_lfp,
                )
                lfp_arr_ref, lfp_ref_ids, reref_meta = apply_lfp_rereference(
                    lfp_arr, lfp_usable_ids, **reference_options
                )
                if lfp_arr_ref is not lfp_arr:
                    del lfp_arr
                _, _, const_map_ref, _, _ = _plan_lfp_spatial_rereference(
                    lfp_usable_ids,
                    mode=reref_mode_cfg,
                    geometry_df=gdf_pre,
                    recording_id=rid,
                    regions_df=reg_df_pre,
                    lfp_source_domain=lfp_src_domain_rec,
                    allow_cross_region_reference=allow_cross_reg_lfp,
                )
                if reref_mode_cfg in {"car", "cmr"}:
                    spans_by_ch_ref = {}
                    grp_span_cache: dict[tuple[str, ...], list[tuple[float, float]]] = {}
                    for ch in lfp_ref_ids:
                        parts = const_map_ref.get(ch) or lfp_usable_ids
                        p_key = tuple(parts)
                        if p_key not in grp_span_cache:
                            if len(parts) == len(lfp_usable_ids) and set(parts) == set(lfp_usable_ids):
                                grp_span_cache[p_key] = common_clean
                            elif parts:
                                sp_cur = spans_by_ch.get(parts[0], [])
                                for p_part in parts[1:]:
                                    sp_cur = intersect_intervals(sp_cur, spans_by_ch.get(p_part, []))
                                grp_span_cache[p_key] = sp_cur
                            else:
                                grp_span_cache[p_key] = common_clean
                        spans_by_ch_ref[ch] = grp_span_cache[p_key]
                elif reref_mode_cfg in {"bipolar_adjacent", "local_laplacian_1d"}:
                    spans_by_ch_ref = {}
                    known_lfp_df = pd.DataFrame({"channel_id": lfp_usable_ids})
                    for b_id in lfp_ref_ids:
                        parts = const_map_ref.get(b_id) or _resolve_lfp_mask_constituents(
                            b_id,
                            known_lfp_df,
                            rereference_mode=reref_mode_cfg,
                            all_lfp_channels=lfp_usable_ids,
                            geometry_df=gdf_pre,
                            recording_id=rid,
                            regions_df=reg_df_pre,
                            lfp_source_domain=lfp_src_domain_rec,
                            allow_cross_region_reference=allow_cross_reg_lfp,
                        )
                        if len(parts) >= 2:
                            sp_cur = spans_by_ch.get(parts[0], [])
                            for p_part in parts[1:]:
                                sp_cur = intersect_intervals(sp_cur, spans_by_ch.get(p_part, []))
                            spans_by_ch_ref[b_id] = sp_cur
                        else:
                            spans_by_ch_ref[b_id] = spans_by_ch.get(b_id, common_clean)
                else:
                    spans_by_ch_ref = {ch: spans_by_ch.get(ch, common_clean) for ch in lfp_ref_ids}

                dpss_cfg_lfp = {
                    "dpss_window_sec": float(cfg["lfp"].get("dpss_window_sec", 6.0)),
                    "dpss_step_sec": float(cfg["lfp"].get("dpss_step_sec", 1.0)),
                    "dpss_nw": float(cfg["lfp"].get("dpss_nw", 3.0)),
                    "dpss_ktap": int(cfg["lfp"].get("dpss_ktap", 5)),
                }
                psd_method_lfp = str(cfg["lfp"].get("psd_method", "welch")).strip().lower()
                bands = {k: (float(v[0]), float(v[1])) for k, v in cfg["lfp"]["bands"].items()}
                bp_df, ap_df, cpl_df, _ = compute_recording_lfp_products(
                    lfp_arr_ref,
                    lfp_sf,
                    lfp_ref_ids,
                    recording_id=rid,
                    clean_spans_by_channel=spans_by_ch_ref,
                    common_clean_spans=common_clean,
                    bands=bands,
                    events_df=None,
                    nperseg_sec=float(cfg["lfp"].get("welch_nperseg_sec", 2.0)),
                    edge_trim_sec=float(cfg["lfp"].get("edge_trim_sec", 2.0)),
                    phase_filter_cycles=float(cfg["lfp"].get("phase_evoked_filter_cycles", 3.0)),
                    psd_method=psd_method_lfp,
                    dpss_cfg=dpss_cfg_lfp,
                    notched_freqs_hz=active_notches,
                    volume_conduction_risk=str(reref_meta.get("volume_conduction_risk", "unspecified")),
                    max_coupling_channels=int(cfg["lfp"].get("max_coupling_channels", 128)),
                    stream_start_time_s=lfp_offset_s,
                )

                sensitivity = pd.DataFrame()
                if alternate is not None and not bp_df.empty:
                    alt_ref, alt_ids, _ = apply_lfp_rereference(alternate, lfp_usable_ids, **reference_options)
                    if list(alt_ids) != list(lfp_ref_ids):
                        raise RuntimeError("LFP channel mapping changed in notch sensitivity analysis")
                    alt_bp = compute_epoch_lfp_band_power(
                        alt_ref, lfp_sf, alt_ids, recording_id=rid,
                        epochs_df=pd.DataFrame([dict(recording_id=rid, epoch_id="all", phase="all",
                                                    start_s=0.0, stop_s=lfp_dur_s)]),
                        clean_spans_by_channel=spans_by_ch_ref, bands=bands,
                        nperseg_sec=float(cfg["lfp"].get("welch_nperseg_sec", 2.0)),
                        psd_method=psd_method_lfp, dpss_cfg=dpss_cfg_lfp,
                    )
                    off, on = (alt_bp, bp_df) if active_notches else (bp_df, alt_bp)
                    keys = ["recording_id", "channel_id", "band"]
                    metrics = ["band_power", "band_power_fraction", "total_power_1_100"]
                    sensitivity = off[keys + metrics].merge(
                        on[keys + metrics], on=keys, suffixes=("_off", "_on"), validate="one_to_one"
                    )
                    sensitivity["mains_hz"] = mains
                    sensitivity["primary_notched"] = bool(active_notches)
                    for metric in metrics:
                        baseline = sensitivity[f"{metric}_off"]
                        sensitivity[f"{metric}_change_pct"] = 100.0 * (
                            sensitivity[f"{metric}_on"] / baseline.where(baseline > 0) - 1.0
                        )
                    del alt_ref
                del alternate

                # Determine strictly causal notch parameters BEFORE saving lfp_trace_1khz.npz
                if notch_mode_norm == "on":
                    if explicit_mains_hz is not None:
                        causal_fixed_notches = [float(explicit_mains_hz)]
                        causal_auto_cands = []
                    else:
                        causal_fixed_notches = []
                        causal_auto_cands = list(cfg["qc"].get("line_noise_freqs_hz", (50.0, 60.0)))
                elif notch_mode_norm == "auto":
                    causal_fixed_notches = []
                    causal_auto_cands = (
                        [float(explicit_mains_hz)]
                        if explicit_mains_hz is not None
                        else list(cfg["qc"].get("line_noise_freqs_hz", (50.0, 60.0)))
                    )
                else:
                    causal_fixed_notches = []
                    causal_auto_cands = []

                # Section B1: Persist decimated ~1 kHz LFP trace (`lfp_trace_1khz.npz`), including strictly causal
                # un-notched FIR-decimated traces (`causal_traces_uV`) and `causal_nonfinite_mask`!
                lfp_trace_p = lay.lfp / "lfp_trace_1khz.npz"
                if bool(cfg["lfp"].get("persist_decimated_trace", True)) and lfp_arr_ref.size > 0:
                    causal_raw_arr, causal_sf, causal_step, causal_aa_delay, causal_nf_raw = extract_causal_decimated_lfp(
                        lfp_rec, lfp_usable_ids, target_sf_hz=1000.0, return_nonfinite_mask=True
                    )
                    causal_ref_arr, causal_ref_ids, _ = apply_lfp_rereference(
                        causal_raw_arr,
                        lfp_usable_ids,
                        mode=reref_mode_cfg,
                        geometry_df=gdf_pre,
                        lfp_input_reference=lfp_in_ref,
                        recording_id=rid,
                        regions_df=reg_df_pre,
                        lfp_source_domain=lfp_src_domain_rec,
                        allow_cross_region_reference=allow_cross_reg_lfp,
                    )
                    del causal_raw_arr
                    if reref_mode_cfg in {"bipolar_adjacent", "local_laplacian_1d", "car", "cmr"}:
                        known_c_df = pd.DataFrame({"channel_id": lfp_usable_ids})
                        c_idx_map = {str(c): idx_c for idx_c, c in enumerate(lfp_usable_ids)}
                        nf_cols = []
                        grp_nf_cache: dict[tuple[int, ...], np.ndarray] = {}
                        for b_id in causal_ref_ids:
                            parts = const_map_ref.get(b_id) or _resolve_lfp_mask_constituents(
                                b_id,
                                known_c_df,
                                rereference_mode=reref_mode_cfg,
                                all_lfp_channels=lfp_usable_ids,
                                geometry_df=gdf_pre,
                                recording_id=rid,
                                regions_df=reg_df_pre,
                                lfp_source_domain=lfp_src_domain_rec,
                                allow_cross_region_reference=allow_cross_reg_lfp,
                            )
                            valid_idxs = tuple(c_idx_map[p] for p in parts if p in c_idx_map)
                            if valid_idxs:
                                if valid_idxs not in grp_nf_cache:
                                    grp_nf_cache[valid_idxs] = np.any(causal_nf_raw[:, list(valid_idxs)], axis=1)
                                nf_cols.append(grp_nf_cache[valid_idxs])
                            else:
                                nf_cols.append(np.any(causal_nf_raw, axis=1))
                        causal_nf_ref = np.column_stack(nf_cols) if nf_cols else np.empty((causal_ref_arr.shape[0], 0), dtype=bool)
                    else:
                        causal_nf_ref = causal_nf_raw
                    del causal_nf_raw
                    lay.lfp.mkdir(parents=True, exist_ok=True)
                    tr_f32 = lfp_arr_ref.astype(np.float32, copy=False)
                    ct_f32 = causal_ref_arr.astype(np.float32, copy=False)
                    # Use uncompressed savez for very large multi-hour high-density traces (>=512 MiB)
                    # to avoid multi-minute zlib stalls while keeping typical recordings compact.
                    savez_fn = np.savez if (tr_f32.nbytes + ct_f32.nbytes) >= (512 * 1024 * 1024) else np.savez_compressed
                    savez_fn(
                        lfp_trace_p,
                        traces_uV=tr_f32,
                        causal_traces_uV=ct_f32,
                        causal_nonfinite_mask=np.asarray(causal_nf_ref, dtype=bool),
                        fs_hz=np.float64(lfp_sf),
                        causal_fs_hz=np.float64(causal_sf),
                        raw_fs_hz=np.float64(lfp_rec.get_sampling_frequency()),
                        decimation_step=np.int64(causal_step),
                        causal_aa_delay_samples=np.int64(causal_aa_delay),
                        channel_ids=np.asarray(lfp_ref_ids, dtype=str),
                        start_time_s=np.float64(lfp_offset_s),
                        rereference_mode=np.asarray(reref_mode_cfg),
                        allow_cross_region_reference=np.bool_(allow_cross_reg_lfp),
                        notch_mode=np.asarray(notch_mode_norm),
                        fixed_notches_hz=np.asarray(causal_fixed_notches, dtype=np.float64),
                        auto_notch_candidates_hz=np.asarray(causal_auto_cands, dtype=np.float64),
                    )
                    del causal_ref_arr, causal_nf_ref
                elif lfp_trace_p.exists():
                    lfp_trace_p.unlink()

                if bool(cfg["lfp"].get("enable_epoch_spectra", True)) and not ep_df.empty and lfp_arr_ref.size > 0:
                    ep_bp_df = compute_epoch_lfp_band_power(
                        lfp_arr_ref,
                        lfp_sf,
                        lfp_ref_ids,
                        recording_id=rid,
                        epochs_df=ep_df,
                        clean_spans_by_channel={
                            ch: [(a + lfp_offset_s, b + lfp_offset_s) for a, b in sps]
                            for ch, sps in spans_by_ch_ref.items()
                        },
                        bands=bands,
                        nperseg_sec=float(cfg["lfp"].get("welch_nperseg_sec", 2.0)),
                        psd_method=psd_method_lfp,
                        dpss_cfg=dpss_cfg_lfp,
                        stream_start_time_s=lfp_offset_s,
                    )
                else:
                    ep_bp_df = pd.DataFrame()

                if bool(cfg["lfp"].get("enable_state_windows", True)) and lfp_arr_ref.size > 0 and common_clean:
                    state_segs = []
                    for cs, ce in common_clean:
                        i0 = max(0, int(round(cs * lfp_sf)))
                        i1 = min(lfp_arr_ref.shape[0], int(round(ce * lfp_sf)))
                        if i1 > i0:
                            state_segs.append({"start_sec": float(cs + lfp_offset_s), "data": lfp_arr_ref[i0:i1, :]})
                    st_df = (
                        window_lzc_pac_states(
                            state_segs,
                            lfp_sf,
                            window_sec=float(cfg["lfp"].get("state_window_sec", 10.0)),
                            step_sec=float(cfg["lfp"].get("state_step_sec", 5.0)),
                            edge_trim_sec=float(cfg["lfp"].get("edge_trim_sec", 2.0)),
                            seed=int(cfg.get("project", {}).get("random_seed", 1729)),
                        )
                        if state_segs
                        else pd.DataFrame()
                    )
                    if not st_df.empty:
                        st_df.insert(0, "recording_id", rid)
                else:
                    st_df = pd.DataFrame()

                raw_pre_pb = cfg["lfp"].get("pre_onset_phase_band_hz", [4.0, 8.0])
                if not isinstance(raw_pre_pb, (list, tuple)) or len(raw_pre_pb) != 2:
                    raise ValueError(
                        f"lfp.pre_onset_phase_band_hz must be a 2-element [lo_hz, hi_hz] sequence; got {raw_pre_pb!r}"
                    )
                pb_lo, pb_hi = float(raw_pre_pb[0]), float(raw_pre_pb[1])
                if not (np.isfinite(pb_lo) and np.isfinite(pb_hi) and 0.0 < pb_lo < pb_hi):
                    raise ValueError(
                        f"lfp.pre_onset_phase_band_hz must satisfy finite 0 < lo_hz < hi_hz; got {raw_pre_pb!r}"
                    )
                pre_onset_band_cfg = (pb_lo, pb_hi)

                # Strictly causal pre-onset phase directly from raw stream (< t_onset samples ONLY!).
                # Uses `causal_fixed_notches` / `causal_auto_cands` computed above (never gated on post-onset samples!).
                ph_df = compute_causal_event_pre_onset_phases_from_recording(
                    lfp_rec,
                    lfp_usable_ids,
                    recording_id=rid,
                    clean_spans_by_channel=None,
                    events_df=ev_df if not ev_df.empty else None,
                    target_sf_hz=1000.0,
                    phase_band=pre_onset_band_cfg,
                    filter_cycles=float(cfg["lfp"].get("phase_evoked_filter_cycles", 3.0)),
                    notch_freqs_hz=causal_fixed_notches,
                    auto_notch_candidates_hz=causal_auto_cands,
                    stream_start_time_s=lfp_offset_s,
                    causal_qc_cfg=eff_qc_cfg,
                    causal_stream_domain=lfp_src_domain_rec,
                    rereference_mode=reref_mode_cfg,
                    geometry_df=gdf_pre,
                    lfp_input_reference=lfp_in_ref,
                    regions_df=reg_df_pre,
                    allow_cross_region_reference=allow_cross_reg_lfp,
                )
                for stem, tbl in (
                    ("lfp_band_power", bp_df),
                    ("lfp_notch_sensitivity", sensitivity),
                    ("lfp_aperiodic", ap_df),
                    ("lfp_coupling", cpl_df),
                    ("event_pre_onset_phases", ph_df),
                    ("lfp_epoch_band_power", ep_bp_df),
                    ("lfp_state_windows", st_df),
                ):
                    if not tbl.empty:
                        write_table_pair(lay.lfp, stem, tbl)
                    else:
                        # FIX (P1): Remove stale derived files when current run produces empty table!
                        _remove_table_pair(lay.lfp, stem)

                write_run_manifest(
                    lay.qc / "precheck_recording_manifest.json",
                    command="ephys:precheck:recording",
                    inputs=rec_src_paths_map.get(rid, []),
                    config={"qc": eff_qc_cfg, "drift_audit": eff_drift_cfg, "lfp": cfg["lfp"]},
                    extra={
                        **expected_rec_states[rid],
                        "random_seed": int(cfg.get("project", {}).get("random_seed", 1729)),
                        "lfp_band_algorithm_version": LFP_BAND_ALGORITHM_VERSION,
                        "lfp_band_integration_algorithm": LFP_BAND_INTEGRATION_ALGORITHM,
                        "n_lfp_ref_channels": int(len(lfp_ref_ids)),
                        "has_lfp_band_power": bool(not bp_df.empty),
                        "has_event_pre_onset_phases": bool(not ph_df.empty),
                        "has_epoch_band_power": bool(not ep_bp_df.empty),
                        "has_separate_lfp": bool(has_separate_lfp),
                        "derived_outputs_sha256": snapshot_precheck(lay),
                        "actual_stream_rates": dict(actual_stream_rates[rid]),
                        "lfp_stream_coverage": dict(lfp_stream_coverage[rid]),
                    },
                )
                rec_cache_valid[rid] = True

            # Atomically promote staged metadata ONLY after all recordings pass QC + LFP!
            with _dir_commit_lock(deriv):
                if staging_dir.is_dir():
                    if meta_dir.exists():
                        shutil.rmtree(meta_dir)
                    staging_dir.rename(meta_dir)
                    if comp is not None:
                        typer.echo(f"Compiled {comp['n_recordings']} recordings ({comp['n_animals']} animals) -> {meta_dir}")

                meta_files_present = sorted(
                    fname
                    for fname in ("recordings.csv", "hardware_topology.json", "events.csv", "epochs.csv", "regions.csv", "geometry.csv")
                    if (meta_dir / fname).is_file()
                )
                rec_committed = read_table(meta_dir / "recordings.csv")
                # Re-validate every recording's per-recording manifest from disk INSIDE the commit lock
                # so concurrent `--recording-id` shard workers converge atomically into the cohort seal!
                for r_chk in rec_committed["recording_id"].dropna().tolist():
                    rid_c = str(r_chk).strip()
                    if not rid_c:
                        continue
                    ok_c, rates_c, cov_c = _probe_rec_precheck_cache(rid_c)
                    rec_cache_valid[rid_c] = ok_c
                    if ok_c and rates_c is not None and cov_c is not None:
                        actual_stream_rates[rid_c] = rates_c
                        lfp_stream_coverage[rid_c] = cov_c
                all_prechecked = all(
                    rec_cache_valid.get(str(r).strip(), False)
                    and (RecordingLayout(deriv, str(r).strip(), sorting_mode=mode, sorter=sorter).artifacts / "bad_intervals.parquet").is_file()
                    and str(r).strip() in actual_stream_rates
                    for r in rec_committed["recording_id"].dropna().tolist()
                    if str(r).strip()
                )
                if all_prechecked:
                    src_paths, src_bindings = compute_precheck_source_bindings(
                        rec_committed,
                        actual_stream_rates=actual_stream_rates,
                        base_dir=ctx["project_dir"],
                    )
                    write_run_manifest(
                        precheck_manifest_p,
                        command="ephys:precheck",
                        inputs=[*(meta_dir / fname for fname in meta_files_present), *src_paths],
                        config={"hardware": hw_cfg, "qc": cfg["qc"], "lfp": cfg["lfp"]},
                        extra={
                            "present_metadata_files": meta_files_present,
                            "precheck_schema": PRECHECK_SCHEMA,
                            "precheck_manifests_sha256": {
                                rid: full_sha256(RecordingLayout(deriv, rid).qc / "precheck_recording_manifest.json")
                                for rid in all_rec_ids
                            },
                            "recording_source_bindings": src_bindings,
                            "actual_stream_sampling_rates_hz": actual_stream_rates,
                            "lfp_stream_coverage_s": lfp_stream_coverage,
                            "lfp_band_algorithm_version": LFP_BAND_ALGORITHM_VERSION,
                            "lfp_band_integration_algorithm": LFP_BAND_INTEGRATION_ALGORITHM,
                            "lfp_rereference_mode": reref_mode_cfg,
                            "allow_cross_region_reference": allow_cross_reg_lfp,
                            "experiment_sheet_sha256": sheet_sha_at_compile,
                            "qc_lfp_config_sha256": canonical_json_sha256({"qc": cfg["qc"], "lfp": cfg["lfp"]}),
                            "effective_qc_drift_config_sha256": eff_qd_sha,
                        },
                    )
                    qc_html = generate_qc_report_html(deriv)
                    _update_state(ctx["project_dir"], locked_dir=deriv, phase="precheck_complete", qc_report_html=str(qc_html))
                    typer.echo(f"Precheck complete! Inspect QC report: {qc_html}")
                else:
                    qc_html = generate_qc_report_html(deriv)
                    _update_state(ctx["project_dir"], locked_dir=deriv, phase="precheck_partial", qc_report_html=str(qc_html))
                    typer.echo(
                        f"Subset precheck finished for {sorted(selected_rids or [])}. "
                        f"Run full `ephys precheck {ctx['project_dir']} --skip-completed` across all recordings before `ephys upstream`/`ephys resume` "
                        f"(fresh recordings are reused automatically; pass `--force` to recompute). "
                        f"Partial QC report: {qc_html}"
                    )
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    @app.command("split-review", rich_help_panel=PROJECT_PANEL)
    def split_review_cmd(project: Annotated[Path, typer.Argument(help="Sorted project or derivatives folder.")]) -> None:
        """Screen complementary spike trains and render an offline pair review. Never edit a lock."""
        from .pairs import checked_sources, display
        ctx = _resolve_context(project)
        if not display(ctx["derivatives_dir"], checked_sources(ctx)):
            typer.echo("No pending split candidates. Insufficient evidence does not rule out splits.")

    @app.command("apply-pairs", rich_help_panel=PROJECT_PANEL)
    def apply_pairs_cmd(
        project: Annotated[Path, typer.Argument(help="Source project.")],
        pair_csv: Annotated[Path, typer.Option("--pair-csv", exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option("--out", help="New project for re-extraction and mandatory fresh waveform review.")],
        config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    ) -> None:
        """Apply explicit pair decisions to a NEW project. Recompute grades from raw signal and stop for review."""
        from .pairs import prepare_project
        ctx = _resolve_context(project, config_override=config, require_config=True)
        plans = prepare_project(ctx, out, pair_csv)
        precheck_cmd(out)
        _upstream(out, None, None, False, False, plans)

    @app.command("upstream", rich_help_panel=PROJECT_PANEL)
    def upstream_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder.")],
        config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
        recording_id: Annotated[list[str] | None, typer.Option("--recording-id", help="Optional recording ID(s) to sort (repeatable).")] = None,
        skip_completed: Annotated[bool, typer.Option("--skip-completed/--no-skip-completed", help="Reuse per-recording sorting and review outputs whose provenance manifest is fresh.")] = True,
        force: Annotated[bool, typer.Option("--force", "-f", help="Force re-sorting of target recordings even when fresh cached outputs exist.")] = False,
    ) -> None:
        """Run masked spike sorting, extract waveforms, and export `unit_review.html` (STOPS for human review)."""
        _upstream(project, config, recording_id, skip_completed, force)

    def _upstream(project, config, recording_id, skip_completed, force, plans=None):
        from .pairs import sources, display

        ctx = _resolve_context(project, config_override=config, require_config=True)
        deriv: Path = ctx["derivatives_dir"]
        cfg = load_config(ctx["config_path"])

        # Enforce fresh precheck completion before sorting (fail closed if workbook or QC/LFP config drifted!)
        precheck_manifest_p = deriv / "qc_precheck_manifest.json"
        pre_mf = read_run_manifest(precheck_manifest_p)
        if pre_mf is None:
            raise RuntimeError(
                f"Missing precheck completion manifest ({precheck_manifest_p}); run `ephys precheck` before `ephys upstream`."
            )
        stale_pre = stale_manifest_inputs(precheck_manifest_p)
        if stale_pre:
            raise RuntimeError(
                f"Metadata or raw WBC/LFP input files changed since `ephys precheck` ({stale_pre}); run `ephys precheck` before `ephys upstream`."
            )
        pre_extra = pre_mf.get("extra") or {}
        require_precheck_products(deriv, pre_extra)
        rec_sh_sha = pre_extra.get("experiment_sheet_sha256")
        if rec_sh_sha and ctx["sheet_path"].is_file() and full_sha256(ctx["sheet_path"]) != str(rec_sh_sha):
            raise RuntimeError(
                f"experiment_sheet.xlsx ({ctx['sheet_path']}) was modified after `ephys precheck`; run `ephys precheck` before `ephys upstream`."
            )
        rec_ql_sha = pre_extra.get("qc_lfp_config_sha256")
        if rec_ql_sha and canonical_json_sha256({"qc": cfg["qc"], "lfp": cfg["lfp"]}) != str(rec_ql_sha):
            raise RuntimeError(
                "QC/LFP configuration changed since `ephys precheck`; re-run `ephys precheck` before `ephys upstream`."
            )
        rec_eff_qd_sha = pre_extra.get("effective_qc_drift_config_sha256")
        if rec_eff_qd_sha and compute_effective_qc_drift_lfp_sha256(cfg) != str(rec_eff_qd_sha):
            raise RuntimeError(
                "Effective QC, drift_audit, or filtering.spike_low_hz configuration changed since `ephys precheck`; "
                "re-run `ephys precheck` before `ephys upstream`."
            )

        meta_dir = deriv / "metadata"
        hw_cfg = json.loads((meta_dir / "hardware_topology.json").read_text(encoding="utf-8"))
        if "enable_channel_mua" in hw_cfg:
            cfg.setdefault("sorting", {})["enable_channel_mua"] = bool(hw_cfg["enable_channel_mua"])
        rec_df = read_table(meta_dir / "recordings.csv")

        mode = str(hw_cfg["sorting_mode"])
        sorter = str(hw_cfg.get("sorter_name", cfg["sorting"]["primary_sorter"]))

        geom_p = meta_dir / "geometry.csv"
        gdf_up = read_table(geom_p) if geom_p.is_file() else pd.DataFrame()

        def _geom_xy_for_recording(rid_g: str) -> dict[str, tuple[float, float]] | None:
            if gdf_up.empty or not {"channel_id", "x_um", "y_um"} <= set(gdf_up.columns):
                return None
            out_g: dict[str, tuple[float, float]] = {}
            if "recording_id" in gdf_up.columns:
                rid_gs = gdf_up["recording_id"].astype(object).where(gdf_up["recording_id"].notna(), "").astype(str).str.strip()
                parts_g = (gdf_up.loc[rid_gs == ""], gdf_up.loc[rid_gs == str(rid_g).strip()])
            else:
                parts_g = (gdf_up,)
            for sub_g in parts_g:
                for gr in sub_g.itertuples(index=False):
                    cid_g = str(getattr(gr, "channel_id", "") or "").strip()
                    try:
                        xv = float(getattr(gr, "x_um"))
                        yv = float(getattr(gr, "y_um"))
                    except (TypeError, ValueError):
                        continue
                    if cid_g and np.isfinite(xv) and np.isfinite(yv):
                        out_g[cid_g] = (xv, yv)
            return out_g or None

        reg_df = read_table(meta_dir / "regions.csv") if (meta_dir / "regions.csv").is_file() else pd.DataFrame()

        all_up_rids = rec_df["recording_id"].astype(str).str.strip().tolist()
        if plans is not None and set(plans) != set(all_up_rids):
            raise ValueError("Parent recording set changed")
        selected_up_rids: set[str] | None = None
        if recording_id:
            req_u = [str(r).strip() for r in recording_id if str(r).strip()]
            unk_u = sorted(set(req_u) - set(all_up_rids))
            if unk_u:
                raise typer.BadParameter(
                    f"Unknown --recording-id value(s) {unk_u}; available recordings: {all_up_rids}"
                )
            selected_up_rids = set(req_u)

        review_pages: list[str] = []
        for row in rec_df.to_dict(orient="records"):
            rid = str(row["recording_id"]).strip()
            if selected_up_rids is not None and rid not in selected_up_rids:
                continue
            lay = RecordingLayout(deriv, rid, sorting_mode=mode, sorter=sorter)
            sort_mf_p = lay.sorting / "run_manifest.json"
            rev_html_p = lay.review / "unit_review.html"
            qc_eff = read_table(lay.artifacts / EFFECTIVE_CHANNEL_QC_NAME)
            bad_df = read_table(lay.artifacts / "bad_intervals.parquet")
            usable_ids = qc_eff.loc[qc_eff["is_usable"].astype(bool), "channel_id"].astype(str).tolist()

            reg_map: dict[str, str] | None = None
            if not reg_df.empty and {"channel_id", "region"} <= set(reg_df.columns):
                st_col = (
                    reg_df["stream_id"].astype(object).where(reg_df["stream_id"].notna(), "").astype(str).str.strip().str.upper()
                    if "stream_id" in reg_df.columns
                    else pd.Series("", index=reg_df.index)
                )
                rid_col = (
                    reg_df["recording_id"].astype(object).where(reg_df["recording_id"].notna(), "").astype(str).str.strip()
                    if "recording_id" in reg_df.columns
                    else pd.Series("", index=reg_df.index)
                )
                sub_glob = reg_df.loc[(rid_col == "") & st_col.isin({"", "WBC"})]
                sub_rec = reg_df.loc[(rid_col == rid) & st_col.isin({"", "WBC"})]
                merged_reg: dict[str, str] = {}
                for sub_part in (sub_glob, sub_rec):
                    for ch_r, rg_r in zip(sub_part["channel_id"].astype(str), sub_part["region"].astype(str)):
                        merged_reg[ch_r.strip()] = rg_r.strip()
                if merged_reg:
                    reg_map = merged_reg

            geom_xy_rec = _geom_xy_for_recording(rid)

            eff_skip_up = bool(skip_completed and not force)
            if (
                eff_skip_up
                and sort_mf_p.is_file()
                and rev_html_p.is_file()
                and (lay.sorting / AUTOMATIC_METRICS_NAME).is_file()
                and (lay.sorting / "waveform_templates.parquet").is_file()
                and (lay.review / "curation_overrides_template.csv").is_file()
                and not stale_manifest_inputs(sort_mf_p)
            ):
                sort_mf = read_run_manifest(sort_mf_p)
                sort_extra = (sort_mf.get("extra") or {}) if isinstance(sort_mf, dict) else {}
                expected_bind = compute_sorting_provenance_binding(
                    recording_id=rid,
                    recording_row=row,
                    usable_channel_ids=usable_ids,
                    bad_intervals=bad_df,
                    hardware_cfg=hw_cfg,
                    pipeline_cfg=cfg,
                    input_reference_status=str(row.get("wb_input_reference", "unknown")),
                    region_by_channel=reg_map,
                    geometry_xy=geom_xy_rec,
                    base_dir=ctx["project_dir"],
                )
                expected_cur_sha = canonical_json_sha256(dict(cfg["curation"]))
                cur_st_p = lay.review / CURATION_STATUS_NAME
                qm_p = lay.sorting / AUTOMATIC_METRICS_NAME
                rev_fresh = False
                if cur_st_p.is_file() and qm_p.is_file():
                    try:
                        rev_st = json.loads(cur_st_p.read_text(encoding="utf-8"))
                        rev_fresh = (
                            str(rev_st.get("curation_policy_sha256") or "") == expected_cur_sha
                            and str(rev_st.get("quality_metrics_sha256") or "") == full_sha256(qm_p)
                        )
                    except Exception:
                        rev_fresh = False
                if (
                    sort_extra.get("sorting_provenance_binding") == expected_bind
                    and str(sort_extra.get("curation_policy_sha256") or "") == expected_cur_sha
                    and sort_extra.get("quality_policy") == quality_policy(hw_cfg["electrode_type"], cfg.get("quality") or {})
                    and rev_fresh
                    and (sort_extra.get("sorter_name") == sorter or (sort_extra.get("quality_policy") or {}).get("profile") not in ("neuropixels", "microwire"))
                    and diagnostics_valid(lay.sorting, sort_extra)
                ):
                    from ..pair_review import inspect_state
                    inspect_state(lay.sorting, sort_extra, require_resolved=False)
                    typer.echo(f"  [{rid}] reusing fresh sorting cache")
                    if "split_screen_policy" not in sort_extra and sorter != "mock_threshold":
                        typer.echo(f"  [{rid}] Legacy cache. Run ephys split-review to check for possible split units.")
                    review_pages.append(str(rev_html_p))
                    continue

            if plans is None and ctx.get("pair_source_project"):
                raise ValueError("Refusing to replace reviewed pairs by re-sorting. Reapply the source CSV to a new project.")
            wbc_rec = _open_row_stream(row, "WBC", base_dir=ctx["project_dir"])
            sort_info = sort_recording(
                wbc_rec,
                recording_id=rid,
                usable_channel_ids=usable_ids,
                bad_intervals=bad_df,
                hardware_cfg=hw_cfg,
                pipeline_cfg=cfg,
                sorting_dir=lay.sorting,
                prepared_wbc_dir=lay.prepared_wbc,
                **({"pair_replay": plans[rid]} if plans is not None else {}),
                input_reference_status=str(row.get("wb_input_reference", "unknown")),
                region_by_channel=reg_map,
                geometry_xy=geom_xy_rec,
                recording_row=row,
                base_dir=ctx["project_dir"],
            )
            if sort_info and "wire_scan" in sort_info:
                scan = sort_info["wire_scan"]
                typer.echo(f"  [{rid}] {sort_info['wire_above_shifts']} cross-contact pairs above controls · "
                           f"{scan['status']} · {scan['windows']} clean windows")
            if sort_info and "n_overlap_pairs" in sort_info:
                typer.echo(f"  [{rid}] {sort_info['n_overlap_pairs']} overlap pairs · "
                           f"{sort_info['n_rp_insufficient_b']} grade B with insufficient RP evidence · "
                           f"preview A {sort_info['preview_A']}")
            rev_info = export_unit_review(
                review_dir=lay.review,
                quality_metrics_path=lay.sorting / AUTOMATIC_METRICS_NAME,
                waveform_templates_path=lay.sorting / "waveform_templates.parquet",
                curation_cfg=cfg["curation"],
                recording_id=rid,
            )
            review_pages.append(rev_info["review_html"])

        with _dir_commit_lock(deriv):
            all_cohort_rids = rec_df["recording_id"].astype(str).tolist()
            cohort_html = generate_cohort_review_html(
                deriv,
                all_cohort_rids,
                sorting_mode=mode,
                sorter=sorter,
                curation_cfg=cfg["curation"],
            )
            all_review_pages = [
                str(RecordingLayout(deriv, r_id_all, sorting_mode=mode, sorter=sorter).review / "unit_review.html")
                for r_id_all in all_cohort_rids
                if (RecordingLayout(deriv, r_id_all, sorting_mode=mode, sorter=sorter).review / "unit_review.html").is_file()
            ]
            _update_state(
                ctx["project_dir"],
                locked_dir=deriv,
                phase="awaiting_manual_review",
                review_pages=all_review_pages or review_pages,
                cohort_review_html=str(cohort_html),
            )
        pending = display(deriv, sources(deriv, pending_only=True))
        if pending:
            _update_state(ctx["project_dir"], phase="awaiting_pair_review", split_review_html=str(deriv / "split_review.html"))
            return
        typer.echo("Upstream sorting finished. MANDATORY HUMAN REVIEW REQUIRED:")
        typer.echo(f"  Unified Cohort Review (recommended): {cohort_html}")
        for p in review_pages:
            typer.echo(f"  Per-recording Review: {p}")
        typer.echo(
            f"After exporting curation_overrides.csv (valid decision values: 'retain' or 'excluded', or 'confirm_empty' for empty cohorts), "
            f"run: ephys resume {ctx['project_dir']} --review-csv <CSV_OR_DIR>"
        )

    @app.command("resume", rich_help_panel=PROJECT_PANEL)
    def resume_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder.")],
        unit_scope: Annotated[str, typer.Option("--unit-scope", help="Graded units after manual review: primary (A), extended (A+B). C remains review-only.")] = "primary",
        review_csv: Annotated[Path | None, typer.Option("--review-csv", help="Path to exported curation_overrides.csv (single-rec or cohort CSV)")] = None,
        phy_dir: Annotated[Path | None, typer.Option("--phy-dir", help="Phy curation directory (or parent dir with <recording_id>/ subfolders) containing cluster_group.tsv.")] = None,
        reviewer: Annotated[str | None, typer.Option("--reviewer", help="Reviewer name required when importing --phy-dir curation.")] = None,
        config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    ) -> None:
        """Apply & SHA-256-verify human SUA review CSV(s) (or Phy labels) and freeze immutable `derivatives/bundle_lock.json`."""
        if review_csv is not None and phy_dir is not None:
            raise typer.BadParameter("Pass either --review-csv or --phy-dir, not both.")
        ctx = _resolve_context(project, config_override=config, require_config=True)
        deriv: Path = ctx["derivatives_dir"]
        cfg = load_config(ctx["config_path"])

        # Enforce fresh precheck completion before sorting (fail closed if workbook or QC/LFP config drifted!)
        precheck_manifest_p = deriv / "qc_precheck_manifest.json"
        pre_mf = read_run_manifest(precheck_manifest_p)
        if pre_mf is None:
            raise RuntimeError(
                f"Missing precheck completion manifest ({precheck_manifest_p}); run `ephys precheck` before `ephys upstream`."
            )
        stale_pre = stale_manifest_inputs(precheck_manifest_p)
        if stale_pre:
            raise RuntimeError(
                f"Metadata or raw WBC/LFP input files changed since `ephys precheck` ({stale_pre}); run `ephys precheck` before `ephys upstream`."
            )
        pre_extra = pre_mf.get("extra") or {}
        require_precheck_products(deriv, pre_extra)
        rec_sh_sha = pre_extra.get("experiment_sheet_sha256")
        if rec_sh_sha and ctx["sheet_path"].is_file() and full_sha256(ctx["sheet_path"]) != str(rec_sh_sha):
            raise RuntimeError(
                f"experiment_sheet.xlsx ({ctx['sheet_path']}) was modified after `ephys precheck`; run `ephys precheck` before `ephys upstream`."
            )
        rec_ql_sha = pre_extra.get("qc_lfp_config_sha256")
        if rec_ql_sha and canonical_json_sha256({"qc": cfg["qc"], "lfp": cfg["lfp"]}) != str(rec_ql_sha):
            raise RuntimeError(
                "QC/LFP configuration changed since `ephys precheck`; re-run `ephys precheck` before `ephys upstream`."
            )
        rec_eff_qd_sha = pre_extra.get("effective_qc_drift_config_sha256")
        if rec_eff_qd_sha and compute_effective_qc_drift_lfp_sha256(cfg) != str(rec_eff_qd_sha):
            raise RuntimeError(
                "Effective QC, drift_audit, or filtering.spike_low_hz configuration changed since `ephys precheck`; "
                "re-run `ephys precheck` before `ephys upstream`."
            )

        meta_dir = deriv / "metadata"
        hw_cfg = json.loads((meta_dir / "hardware_topology.json").read_text(encoding="utf-8"))
        if "enable_channel_mua" in hw_cfg:
            cfg.setdefault("sorting", {})["enable_channel_mua"] = bool(hw_cfg["enable_channel_mua"])
        rec_df = read_table(meta_dir / "recordings.csv")

        mode = str(hw_cfg["sorting_mode"])
        sorter = str(hw_cfg.get("sorter_name", cfg["sorting"]["primary_sorter"]))

        # FIX (P1-7 & atomic cohort review): Validate EVERY recording's overrides BEFORE
        # writing a single curation decision to disk, using an auto-cleaned staging directory
        # for split cohort CSVs so a late-recording failure leaves prior recordings untouched!
        rec_ids_list = rec_df["recording_id"].astype(str).tolist()
        with tempfile.TemporaryDirectory(prefix="ephys_cohort_review_") as tmp_rev_dir:
            split_cohort_paths: dict[str, Path] = {}
            if review_csv is not None:
                rc = Path(review_csv).expanduser().resolve()
                if not rc.exists():
                    raise typer.BadParameter(f"--review-csv path does not exist: {rc}")
                if rc.is_file():
                    if len(rec_ids_list) == 1:
                        split_cohort_paths[rec_ids_list[0]] = rc
                    else:
                        # Combined cohort CSV: must carry valid recording_id column covering ALL recordings
                        cohort_ov = pd.read_csv(rc, dtype=str, keep_default_na=False)
                        if "recording_id" not in cohort_ov.columns:
                            raise typer.BadParameter(
                                f"Combined --review-csv ({rc}) for a {len(rec_ids_list)}-recording cohort "
                                "must contain a 'recording_id' column (or pass a directory containing per-recording CSVs)."
                            )
                        present_rids = set(cohort_ov["recording_id"].astype(str).str.strip())
                        missing_rids = sorted(set(rec_ids_list) - present_rids)
                        if missing_rids:
                            raise typer.BadParameter(
                                f"Combined --review-csv ({rc}) is missing review rows for recording(s): {missing_rids}"
                            )
                        for idx_r, rid in enumerate(rec_ids_list):
                            sub_ov = cohort_ov.loc[cohort_ov["recording_id"].astype(str).str.strip() == rid].copy()
                            staged = Path(tmp_rev_dir) / f"rec_{idx_r:04d}_curation_overrides.csv"
                            sub_ov.to_csv(staged, index=False)
                            split_cohort_paths[rid] = staged
                elif rc.is_dir():
                    combined_in_dir = rc / "curation_overrides.csv"
                    used_combined_dir = False
                    if combined_in_dir.is_file() and len(rec_ids_list) > 1:
                        try:
                            cohort_ov_d = pd.read_csv(combined_in_dir, dtype=str, keep_default_na=False)
                            if "recording_id" in cohort_ov_d.columns:
                                pres_d = set(cohort_ov_d["recording_id"].astype(str).str.strip())
                                if set(rec_ids_list) <= pres_d:
                                    for idx_r, rid in enumerate(rec_ids_list):
                                        sub_ov = cohort_ov_d.loc[cohort_ov_d["recording_id"].astype(str).str.strip() == rid].copy()
                                        staged = Path(tmp_rev_dir) / f"rec_{idx_r:04d}_curation_overrides.csv"
                                        sub_ov.to_csv(staged, index=False)
                                        split_cohort_paths[rid] = staged
                                    used_combined_dir = True
                        except Exception:
                            used_combined_dir = False
                    if not used_combined_dir:
                        for rid in rec_ids_list:
                            cand0 = rc / f"{rid}__curation_overrides.csv"
                            cand1 = rc / f"{rid}_curation_overrides.csv"
                            cand2 = rc / rid / "curation_overrides.csv"
                            if cand0.is_file():
                                split_cohort_paths[rid] = cand0
                            elif cand1.is_file():
                                split_cohort_paths[rid] = cand1
                            elif cand2.is_file():
                                split_cohort_paths[rid] = cand2
                            elif len(rec_ids_list) == 1 and combined_in_dir.is_file():
                                split_cohort_paths[rid] = combined_in_dir
                            else:
                                raise typer.BadParameter(
                                    f"--review-csv directory ({rc}) lacks review file for recording {rid!r} "
                                    f"(expected {cand0.name}, {cand1.name}, or {rid}/curation_overrides.csv)."
                                )

            elif phy_dir is not None:
                rev_name = str(reviewer or "").strip()
                if not rev_name:
                    raise typer.BadParameter("--reviewer is required when importing curation with --phy-dir.")
                p_root = Path(phy_dir).expanduser().resolve()
                if not p_root.is_dir():
                    raise typer.BadParameter(f"--phy-dir directory does not exist: {p_root}")
                direct_phy = any(
                    (p_root / fn).is_file()
                    for fn in ("cluster_group.tsv", "cluster_info.tsv", "cluster_KSLabel.tsv")
                )
                for idx_r, rid in enumerate(rec_ids_list):
                    lay = RecordingLayout(deriv, rid, sorting_mode=mode, sorter=sorter)
                    rec_phy_dir = p_root if (len(rec_ids_list) == 1 and direct_phy) else (p_root / rid)
                    ov_phy_df = import_phy_curation(
                        rec_phy_dir,
                        lay.sorting / AUTOMATIC_METRICS_NAME,
                        cfg["curation"],
                        reviewer=rev_name,
                        recording_id=rid,
                    )
                    staged = Path(tmp_rev_dir) / f"rec_{idx_r:04d}_phy_overrides.csv"
                    ov_phy_df.to_csv(staged, index=False)
                    split_cohort_paths[rid] = staged

            # Phase 1: Pure read-only validation across ALL recordings (zero disk mutations on failure)
            prepared_reviews: list[dict[str, Any]] = []
            for rid in rec_ids_list:
                lay = RecordingLayout(deriv, rid, sorting_mode=mode, sorter=sorter)
                expected = quality_policy(hw_cfg["electrode_type"], cfg.get("quality") or {})
                if expected["profile"] == "neuropixels" or (
                    expected["profile"] == "microwire" and sorter != "mock_threshold"
                ):
                    extra = (read_run_manifest(lay.sorting / "run_manifest.json") or {}).get("extra") or {}
                    if (extra.get("quality_policy") != expected or extra.get("sorter_name") != sorter
                            or not diagnostics_valid(lay.sorting, extra)):
                        label = "Neuropixels" if expected["profile"] == "neuropixels" else "Microwire"
                        raise RuntimeError(f"{rid}: {label} evidence changed. Run upstream and review again.")
                from ..pair_review import inspect_state
                pair_extra = (read_run_manifest(lay.sorting / "run_manifest.json") or {}).get("extra") or {}
                inspect_state(lay.sorting, pair_extra, require_resolved=True)
                ov_path = (
                    split_cohort_paths[rid]
                    if (review_csv is not None or phy_dir is not None)
                    else (lay.review / "curation_overrides.csv")
                )
                prepared_reviews.append(
                    prepare_manual_review(
                        review_dir=lay.review,
                        quality_metrics_path=lay.sorting / AUTOMATIC_METRICS_NAME,
                        overrides_csv_path=ov_path,
                        unit_scope=unit_scope,
                        curation_cfg=cfg["curation"],
                    )
                )

            for prep in prepared_reviews:
                typer.echo(f"Selection {prep['unit_scope']} · retained {prep['reviewed_count']} · included {len(prep['curated'])} · {prep['grade_counts']}")
            # Phase 2 + Phase 3 (Transactional + Locked): Snapshot every recording's review & features dir
            # plus bundle_lock.json under `_dir_commit_lock(deriv)` so concurrent precheck/resume calls
            # never interleave AND any failure cleanly rolls back ALL review decisions!
            with _dir_commit_lock(deriv):
                backup_root = Path(tmp_rev_dir) / "_rollback_snapshot"
                backup_root.mkdir(parents=True, exist_ok=True)
                rev_snapshots: list[tuple[Path, Path | None]] = []
                feat_snapshots: list[tuple[Path, Path | None]] = []
                for idx_b, rid in enumerate(rec_ids_list):
                    lay = RecordingLayout(deriv, rid, sorting_mode=mode, sorter=sorter)
                    if lay.review.exists():
                        b_rev = backup_root / f"rev_{idx_b:04d}"
                        shutil.copytree(lay.review, b_rev)
                        rev_snapshots.append((lay.review, b_rev))
                    else:
                        rev_snapshots.append((lay.review, None))
                    for fname_f in ("sorted_unit_spikes.parquet", "sorted_unit_spikes.csv"):
                        fp_f = lay.features / fname_f
                        if fp_f.is_file():
                            b_f = backup_root / f"feat_{idx_b:04d}_{fname_f}"
                            shutil.copy2(fp_f, b_f)
                            feat_snapshots.append((fp_f, b_f))
                        else:
                            feat_snapshots.append((fp_f, None))
                    for fname_l in ("spike_field_ppc.parquet", "spike_field_ppc.csv"):
                        fp_l = lay.lfp / fname_l
                        if fp_l.is_file():
                            b_l = backup_root / f"lfp_{idx_b:04d}_{fname_l}"
                            shutil.copy2(fp_l, b_l)
                            feat_snapshots.append((fp_l, b_l))
                        else:
                            feat_snapshots.append((fp_l, None))

                lock_p = bundle_lock_path(deriv)
                lock_backup = backup_root / "bundle_lock.json"
                had_lock = lock_p.is_file()
                if had_lock:
                    shutil.copy2(lock_p, lock_backup)

                try:
                    for prep in prepared_reviews:
                        commit_manual_review(prep)

                    bundle = freeze_canonical_bundle(
                        deriv,
                        experimental_design=str(hw_cfg["experimental_design"]),
                        electrode_type=str(hw_cfg["electrode_type"]),
                        sorting_mode=mode,
                        sorter=sorter,
                        curation_cfg=cfg["curation"],
                        recording_is_animal=bool(hw_cfg.get("recording_is_animal", False)),
                        hardware_cfg=hw_cfg,
                        pipeline_cfg=cfg,
                    )
                except BaseException:
                    for rev_dir_p, bak_p in rev_snapshots:
                        if rev_dir_p.exists():
                            shutil.rmtree(rev_dir_p)
                        if bak_p is not None and bak_p.exists():
                            shutil.copytree(bak_p, rev_dir_p)
                    for feat_p, bak_f in feat_snapshots:
                        if bak_f is not None and bak_f.is_file():
                            feat_p.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(bak_f, feat_p)
                        elif feat_p.is_file():
                            feat_p.unlink()
                    if had_lock and lock_backup.is_file():
                        shutil.copy2(lock_backup, lock_p)
                    elif not had_lock and lock_p.is_file():
                        lock_p.unlink()
                    raise
                _update_state(
                    ctx["project_dir"],
                    locked_dir=deriv,
                    phase="bundle_locked",
                    bundle_lock=str(bundle_lock_path(deriv)),
                )
        typer.echo(f"Manual review verified! Locked CanonicalEphysBundle: {bundle_lock_path(deriv)}")
        typer.echo(f"  Recordings locked : {len(bundle.recording_ids)}")

    from .advanced import register_advanced

    register_advanced(app, PROJECT_PANEL, _resolve_context)

    @app.command("analyze", rich_help_panel=PROJECT_PANEL)
    def analyze_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder or derivatives dir.")],
        recipe: Annotated[str, typer.Option("--recipe", "-r", help=f"One of: {', '.join(AVAILABLE_RECIPES)}")],
        event_name: Annotated[str | None, typer.Option("--event-name")] = None,
        pre_s: Annotated[float, typer.Option("--pre-sec")] = 5.0,
        post_s: Annotated[float, typer.Option("--post-sec")] = 5.0,
        baseline_start_s: Annotated[float, typer.Option("--baseline-start-sec")] = -5.0,
        baseline_stop_s: Annotated[float, typer.Option("--baseline-stop-sec")] = 0.0,
        response_start_s: Annotated[float, typer.Option("--response-start-sec")] = 0.0,
        response_stop_s: Annotated[float, typer.Option("--response-stop-sec")] = 5.0,
        bin_s: Annotated[float, typer.Option("--bin-sec", help="PSTH bin width in seconds.")] = 0.25,
        overlap_policy: Annotated[str, typer.Option("--overlap-policy")] = "exclude",
        baseline_phase: Annotated[str | None, typer.Option("--baseline-phase")] = None,
        treatment_phase: Annotated[str | None, typer.Option("--treatment-phase")] = None,
        vehicle_arm: Annotated[str | None, typer.Option("--vehicle-arm")] = None,
        treatment_arm: Annotated[str | None, typer.Option("--treatment-arm")] = None,
        minimum_n_for_test: Annotated[int | None, typer.Option("--min-n")] = None,
        primary_test: Annotated[str, typer.Option("--primary-test", help="Primary statistical test ('auto', 'parametric', 'nonparametric', 'wilcoxon_paired', 'paired_t', etc.).")] = "auto",
        use_mua_fallback: Annotated[bool, typer.Option("--use-mua-fallback/--no-use-mua-fallback", help="Fallback to locked channel-level MUA when 0 curated SUA units exist.")] = False,
        inference_level: Annotated[str, typer.Option("--inference-level", help="Statistical unit level: 'animal' (primary default), 'sub_animal', or 'both' (retains unit/channel tests with pseudoreplication caution).")] = "animal",
    ) -> None:
        """Run a built-in downstream recipe in seconds strictly from frozen `bundle_lock.json`."""
        ctx = _resolve_context(project)
        cfg_an = load_config(ctx["config_path"]) if ctx["config_path"] is not None else load_config(None)
        eff_min_n = (
            int(minimum_n_for_test)
            if minimum_n_for_test is not None
            else int(cfg_an.get("project", {}).get("minimum_n_for_test", 6))
        )
        eff_seed = int(cfg_an.get("project", {}).get("random_seed", 1729))
        ev_cfg = cfg_an.get("events") or {}
        eff_min_bin_frac = float(ev_cfg.get("min_bin_valid_fraction", 0.20))
        eff_min_bin_s = float(ev_cfg.get("min_bin_valid_sec", ev_cfg.get("min_bin_valid_s", 0.005)))
        eff_ep_min_frac = float(ev_cfg.get("epoch_min_valid_fraction", 0.25))
        res = run_standard_recipe(
            ctx["derivatives_dir"],
            recipe,
            event_name=event_name,
            pre_s=pre_s,
            post_s=post_s,
            baseline_start_s=baseline_start_s,
            baseline_stop_s=baseline_stop_s,
            response_start_s=response_start_s,
            response_stop_s=response_stop_s,
            bin_s=bin_s,
            overlap_policy=overlap_policy,
            baseline_phase=baseline_phase,
            treatment_phase=treatment_phase,
            vehicle_arm=vehicle_arm,
            treatment_arm=treatment_arm,
            minimum_n_for_test=eff_min_n,
            seed=eff_seed,
            primary_test=primary_test,
            min_bin_valid_fraction=eff_min_bin_frac,
            min_bin_valid_s=eff_min_bin_s,
            epoch_min_valid_fraction=eff_ep_min_frac,
            use_mua_fallback=use_mua_fallback,
            inference_level=inference_level,
        )
        if str(inference_level).strip().lower() != "animal":
            typer.secho(
                "[CAUTION: Pseudoreplication Risk] Sub-animal statistical tables were retained alongside primary outputs. "
                "Observations from the same animal are non-independent — interpret p/q values cautiously alongside animal-level results.",
                fg=typer.colors.YELLOW,
            )
        typer.echo(f"Recipe '{recipe}' finished: {json.dumps(res, ensure_ascii=False)}")

    @app.command("status", rich_help_panel=PROJECT_PANEL)
    def status_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder.")],
        as_json: Annotated[bool, typer.Option("--json")] = False,
        quick_qc: Annotated[bool, typer.Option(
            "--quick-qc", help="Check QC file presence only. Contents remain unverified until full status or precheck."
        )] = False,
    ) -> None:
        """Show per-recording QC, drift, sorting, manual review, and bundle-lock status."""
        ctx = _resolve_context(project)
        deriv: Path = ctx["derivatives_dir"]
        hw = ctx["hardware"]
        mode = str(hw.get("sorting_mode", "per_channel"))
        sorter = str(hw.get("sorter_name", "mountainsort5"))
        lock_ok, lock_state, lock_reason, verified = verify_bundle_lock_status(deriv)
        meta_rec_p = deriv / "metadata" / "recordings.csv"
        if meta_rec_p.is_file():
            meta_rec_df = read_table(meta_rec_p)
            active_rids = (
                list(
                    dict.fromkeys(
                        str(r).strip()
                        for r in meta_rec_df["recording_id"].dropna().tolist()
                        if str(r).strip()
                    )
                )
                if "recording_id" in meta_rec_df.columns
                else list_recording_ids(deriv)
            )
        else:
            active_rids = list_recording_ids(deriv)
        cfg_st = load_config(ctx["config_path"]) if ctx["config_path"] is not None else load_config(None)
        policy_sha_st = canonical_json_sha256(dict(cfg_st.get("curation", {})))
        retained_st = [str(t) for t in cfg_st.get("curation", {}).get("retained_tiers", ("strict_sua", "usable_responsive"))]
        rows = []
        for rid in active_rids:
            lay = RecordingLayout(deriv, rid, sorting_mode=mode, sorter=sorter)
            q_auto_st = lay.sorting / AUTOMATIC_METRICS_NAME
            cur_st_p = lay.review / CURATED_METRICS_NAME
            if q_auto_st.is_file() and cur_st_p.is_file():
                try:
                    require_current_review(
                        review_dir=lay.review,
                        quality_metrics_path=q_auto_st,
                        expected_policy_sha256=policy_sha_st,
                        expected_retained_tiers=retained_st,
                    )
                    rev_state = "locked"
                except Exception:
                    rev_state = "stale"
            else:
                rev_state = "pending"
            drift_p = lay.drift_audit / "drift_audit_summary.json"
            ln_p = lay.qc / "line_noise_summary.json"
            drift_stat = "pending"
            if drift_p.is_file():
                try:
                    drift_stat = str(json.loads(drift_p.read_text(encoding="utf-8")).get("primary_status", "pending"))
                except Exception:
                    drift_stat = "unknown"
            ln_sev = "pending"
            if ln_p.is_file():
                try:
                    ln_sev = str(json.loads(ln_p.read_text(encoding="utf-8")).get("severity", "pending"))
                except Exception:
                    ln_sev = "unknown"
            lfp_sev = ln_sev
            lfp_ln = lay.qc / "lfp_line_noise_summary.json"
            if lfp_ln.exists():
                try:
                    lfp_sev = str(json.loads(lfp_ln.read_text(encoding="utf-8")).get("severity", "pending"))
                except (OSError, ValueError, AttributeError):
                    lfp_sev = "unknown"
            pre_path = lay.qc / "precheck_recording_manifest.json"
            pre = read_run_manifest(pre_path)
            qc_state = "pending"
            if pre_path.exists():
                pre_info = (pre or {}).get("extra") or {}
                valid = precheck_products_valid(lay, pre_info, presence_only=quick_qc)
                qc_state = ("present_unverified" if quick_qc else "done") if valid else "stale"
                if lock_ok and verified is not None and pre and "precheck_schema" not in pre_info:
                    # Reuse the verified snapshot. Older frozen products lack the mutable cache inventory.
                    if verified.lock_payload.get("precheck_schema") is None and rid in verified.recording_ids:
                        qc_state = "legacy_locked"
            sorting_state = "done" if q_auto_st.is_file() else "pending"
            quality_stats = {}
            if q_auto_st.is_file() and (cfg_st.get("quality") or {}).get("profile") == "neuropixels":
                extra = (read_run_manifest(lay.sorting / "run_manifest.json") or {}).get("extra") or {}
                policy = extra.get("quality_policy") or {}
                if isinstance(policy, dict) and policy.get("version") == 4 and sorter != "mock_threshold":
                    if (extra.get("sorter_name") != sorter or policy.get("profile") != "neuropixels"
                            or not diagnostics_valid(lay.sorting, extra)):
                        sorting_state = "stale"
                    else:
                        quality_stats = {k:extra.get(k) for k in ("n_overlap_pairs", "n_rp_insufficient_b","preview_A")}
            from ..pair_review import inspect_state
            if q_auto_st.is_file():
                pair_extra = (read_run_manifest(lay.sorting / "run_manifest.json") or {}).get("extra") or {}
                if "wire_scan" in pair_extra and sorter != "mock_threshold":
                    if pair_extra.get("sorter_name") != sorter or not diagnostics_valid(lay.sorting, pair_extra):
                        sorting_state = "stale"
                    else:
                        quality_stats = {k: pair_extra.get(k) for k in ("wire_pairs", "wire_above_shifts", "wire_scan")}
                try:
                    state = inspect_state(lay.sorting, pair_extra, require_resolved=False)
                    if state:
                        quality_stats.update(n_split_pairs=len(state["pending"]),
                                             n_merged_pairs=pair_extra["n_merged_pairs"])
                        if state["pending"]:
                            rev_state = "pending_pairs"
                except (KeyError, ValueError, TypeError, OSError):
                    sorting_state = "stale"
            rows.append(
                {
                    "recording_id": rid,
                    "qc": qc_state,
                    **quality_stats,
                    "drift_status": drift_stat,
                    "line_noise_severity": ln_sev,
                    "lfp_line_noise_severity": lfp_sev,
                    "sorting": sorting_state,
                    "manual_review": rev_state,
                    "bundle_locked": lock_ok,
                    "bundle_status": lock_state,
                }
            )
        payload = {
            "project_dir": str(ctx["project_dir"]),
            "bundle_locked": lock_ok,
            "bundle_status": lock_state,
            "bundle_lock_reason": lock_reason,
            "recordings": rows,
        }
        if as_json:
            typer.echo(json.dumps(payload, indent=2))
            return
        state_note = f", status={lock_state}" + (f" ({lock_reason})" if lock_reason and lock_state == "pending_relock" else "")
        typer.echo(f"EphysFlow Status — {ctx['project_dir']} (bundle_locked={lock_ok}{state_note})")
        for r in rows:
            typer.echo(
                f"  {r['recording_id']}: qc={r['qc']}, drift={r['drift_status']}, "
                f"mains={r['line_noise_severity']}, lfp_mains={r['lfp_line_noise_severity']}, sorting={r['sorting']}, review={r['manual_review']}"
            )

    @app.command("report", rich_help_panel=PROJECT_PANEL)
    def report_cmd(project: Annotated[Path, typer.Argument(help="Project folder.")]) -> None:
        """Render `summary_report.html` and auto-populated English `methods_draft.md`."""
        ctx = _resolve_context(project)
        s_html, m_md = generate_summary_and_methods(ctx["derivatives_dir"])
        typer.echo(f"Summary HTML : {s_html}")
        typer.echo(f"Methods Draft: {m_md}")

    @app.command("clean", rich_help_panel=PROJECT_PANEL)
    def clean_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder.")],
        apply: Annotated[bool, typer.Option("--apply", help="Actually delete prepared_wbc caches (dry-run by default).")] = False,
    ) -> None:
        """Safely reclaim large `prepared_wbc/` caches ONLY after `bundle_lock.json` is verified."""
        ctx = _resolve_context(project)
        deriv: Path = ctx["derivatives_dir"]
        # Fail closed unless bundle is locked and hashes verify!
        load_canonical_bundle(deriv, verify_hashes=True)
        targets = sorted(
            {
                p.resolve()
                for pattern in (
                    "recordings/*/prepared_wbc",
                    "recordings/*/sorting/*/*/sorter_work_*",
                    "recordings/*/sorting/sorter_work_*",
                )
                for p in deriv.glob(pattern)
                if p.is_dir()
            }
        )
        total_bytes = sum(f.stat().st_size for t in targets for f in t.rglob("*") if f.is_file())
        if not apply:
            typer.echo(
                f"[DRY RUN] Verified bundle_lock.json. Reclaimable prepared_wbc / sorter_work cache: "
                f"{total_bytes / (1024**2):.2f} MiB across {len(targets)} dir(s)."
            )
            typer.echo("Pass --apply to remove.")
            return
        for t in targets:
            shutil.rmtree(t)
        typer.echo(f"Removed {len(targets)} cache dir(s), freed {total_bytes / (1024**2):.2f} MiB.")
