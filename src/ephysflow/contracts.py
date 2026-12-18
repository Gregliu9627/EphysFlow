"""Scientific & metadata contract enforcement for EphysFlow v2.

Enforces fail-closed gates on:
- Table I/O (`.parquet` and `.csv` pairs)
- Explicit `experimental_design` (`independent` | `paired`) and `animal_id` policy
- Explicit hardware topology (`single` | `microwire` | `tetrode` | `silicon_probe` | `other`)
  and compatible `sorting_mode` (`per_channel` | `tetrode` | `grouped`)
- Explicit stream acquisition reference status (`hardware_native` | `online_car` |
  `online_cmr` | `bipolar` | `unknown`) before any offline CAR/CMR
- Event-window and epoch overlap policies (`exclude` | `error` | `allow`)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VALID_DESIGNS = frozenset({"independent", "paired"})
VALID_ELECTRODE_TYPES = frozenset({"single", "microwire", "tetrode", "silicon_probe", "other"})
COMPATIBLE_SORTING_MODES: dict[str, tuple[str, ...]] = {
    "single": ("per_channel",),
    "microwire": ("per_channel", "grouped"),
    "tetrode": ("tetrode", "per_channel"),
    "silicon_probe": ("grouped",),
    "other": ("per_channel", "tetrode", "grouped"),
}
VALID_INPUT_REFERENCES = frozenset({"hardware_native", "online_car", "online_cmr", "bipolar", "unknown"})
VALID_SPIKE_REFERENCES = frozenset({"none", "car", "cmr"})
VALID_REFERENCE_SCOPES = frozenset({"sorting_group", "region", "hardware_group", "local_geometry"})


_CSV_STRING_DTYPES: dict[str, Any] = {
    c: str
    for c in (
        "recording_id",
        "animal_id",
        "group",
        "stream_id",
        "wbc_stream_id",
        "lfp_stream_id",
        "stream_name",
        "wbc_stream_name",
        "lfp_stream_name",
        "channel_id",
        "channel_ids",
        "wbc_channel_ids",
        "lfp_channel_ids",
        "region",
        "event_id",
        "event_name",
        "epoch_id",
        "phase",
        "unit_key",
        "competing_unit",
        "mask_key",
        "file_path",
        "wbc_file_path",
        "lfp_file_path",
        "file_format",
        "wbc_file_format",
        "lfp_file_format",
        "wb_input_reference",
        "spkc_input_reference",
        "lfp_input_reference",
        # Biological replicate / label identifiers MUST stay strings (e.g. animal IDs "001".."006"
        # must never be coerced to integers 1..6 when a CSV twin is read back).
        "inference_unit_id",
        "inference_unit_type",
        "analysis_label",
        "analysis_scope",
        "trial_label",
        "bin_label",
        "window_id",
        "parent_epoch_id",
        "source_event_id",
        "event_id_a",
        "event_id_b",
        "kinetics_scope",
        "phase_scope",
        "contrast",
        "endpoint",
        "experimental_design",
        "primary_test",
        "test_status",
        "effect_size_name",
        "vehicle_arm",
        "treatment_arm",
        "pre_label",
        "post_label",
        "band",
        "region_band",
        "pair_band_label",
        "region_i",
        "region_j",
        "region_pair",
        "pair_scope",
        "channel_i",
        "channel_j",
    )
}


def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Table not found: {p}")
    suf = p.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(p)
    if suf in {".csv", ".tsv"}:
        if p.stat().st_size == 0:
            return pd.DataFrame()
        has_non_ws = False
        with p.open("rb") as fh:
            while True:
                chunk_b = fh.read(4096)
                if not chunk_b:
                    break
                if chunk_b.strip():
                    has_non_ws = True
                    break
        if not has_non_ws:
            return pd.DataFrame()
        sep = "\t" if suf == ".tsv" else ","
        # Preserve literal text identifiers such as "NA" or "NULL" in CSV readback while
        # still parsing empty cells and explicit "NaN"/"nan" values as missing.
        return pd.read_csv(
            p,
            sep=sep,
            dtype=_CSV_STRING_DTYPES,
            keep_default_na=False,
            na_values=["", "nan", "NaN", "NAN"],
        )
    raise ValueError(f"Unsupported table format: {p.suffix}")


def write_table_pair(
    output_dir: str | Path,
    stem: str,
    df: pd.DataFrame,
    *,
    default_columns: Sequence[str] | None = None,
) -> tuple[Path, Path]:
    """Write synchronized `.parquet` and `.csv` files sharing `stem` (always headered when schema is provided)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pq_path = out / f"{stem}.parquet"
    csv_path = out / f"{stem}.csv"
    to_write = df if (df is not None and (not df.empty or len(df.columns) > 0)) else pd.DataFrame(columns=list(default_columns or ()))
    to_write.to_parquet(pq_path, index=False)
    to_write.to_csv(csv_path, index=False)
    return pq_path, csv_path


def validate_hardware_sorting_contract(
    *,
    electrode_type: str | None,
    sorting_mode: str | None,
    sorter_name: str = "mountainsort5",
    tetrode_groups: Mapping[str, Sequence[str]] | None = None,
    allow_irregular_tetrode_groups: bool = False,
    sorting_groups: Mapping[str, Sequence[str]] | None = None,
    spike_reference: str = "none",
    spike_reference_scope: str = "sorting_group",
    reference_groups: Mapping[str, Sequence[str]] | None = None,
    sorting_reference_map: Mapping[str, str] | None = None,
    allow_overlapping_reference_groups: bool = False,
    has_real_geometry: bool = False,
    spike_reference_local_radius_um: Sequence[float] | None = None,
) -> list[dict[str, str]]:
    """Return contract error dicts for hardware/sorting/reference topology."""
    errors: list[dict[str, str]] = []

    def err(code: str, msg: str) -> None:
        errors.append({"severity": "error", "code": code, "message": msg})

    elec = str(electrode_type or "").strip().lower()
    mode = str(sorting_mode or "").strip().lower()
    sorter = str(sorter_name or "mountainsort5").strip().lower()
    ref = str(spike_reference or "none").strip().lower()
    scope = str(spike_reference_scope or "sorting_group").strip().lower()

    if elec not in VALID_ELECTRODE_TYPES:
        err(
            "UNCONFIRMED_ELECTRODE_TYPE",
            f"electrode_type must be explicitly declared as one of {sorted(VALID_ELECTRODE_TYPES)}; got {electrode_type!r}.",
        )
        return errors

    if mode not in COMPATIBLE_SORTING_MODES[elec]:
        err(
            "INCOMPATIBLE_SORTING_MODE",
            f"sorting_mode={mode!r} is incompatible with electrode_type={elec!r} "
            f"(allowed: {list(COMPATIBLE_SORTING_MODES[elec])}). Never silently use 'auto'.",
        )

    if ref not in VALID_SPIKE_REFERENCES:
        err("INVALID_SPIKE_REFERENCE", f"spike_reference must be in {sorted(VALID_SPIKE_REFERENCES)}; got {ref!r}.")

    if ref != "none" and scope not in VALID_REFERENCE_SCOPES:
        err("INVALID_REFERENCE_SCOPE", f"spike_reference_scope must be in {sorted(VALID_REFERENCE_SCOPES)}; got {scope!r}.")

    if elec == "single" and ref != "none":
        err("SINGLE_CONTACT_CANNOT_REREFERENCE", "A single recorded contact has no CAR/CMR reference population.")

    if mode == "per_channel" and ref != "none" and scope not in {"hardware_group", "region"}:
        err(
            "PER_CHANNEL_REFERENCE_SCOPE",
            "per_channel sorting has no single-channel reference population; offline CAR/CMR is allowed "
            "only via pre-split hardware_group or region scope.",
        )

    if elec == "tetrode" or mode == "tetrode":
        tt_map = tetrode_groups or {}
        if not tt_map:
            err(
                "MISSING_TETRODE_GROUPS",
                "Tetrode topology requires explicit inline tetrode_groups (e.g. TT1=WB01,WB03,WB05,WB07).",
            )
        else:
            seen: set[str] = set()
            for tt_id, members in tt_map.items():
                clean = [str(m).strip() for m in members if str(m).strip()]
                if not clean:
                    err("EMPTY_TETRODE_GROUP", f"Tetrode {tt_id!r} is empty.")
                if len(clean) != len(set(clean)):
                    err("DUPLICATE_CHANNEL_IN_TETRODE", f"Tetrode {tt_id!r} contains duplicate channel IDs.")
                if not allow_irregular_tetrode_groups and len(clean) != 4:
                    err(
                        "IRREGULAR_TETRODE_GROUP",
                        f"Tetrode {tt_id!r} has {len(clean)} contacts (expected 4; pass allow_irregular_tetrode_groups=True if intentional).",
                    )
                overlap = seen & set(clean)
                if overlap:
                    err("OVERLAPPING_TETRODE_GROUPS", f"Channel(s) {sorted(overlap)} assigned to multiple tetrodes.")
                seen.update(clean)

    if sorting_groups:
        seen_sg: set[str] = set()
        for sg_id, members in sorting_groups.items():
            clean = [str(m).strip() for m in members if str(m).strip()]
            if not clean:
                err("EMPTY_SORTING_GROUP", f"Sorting group {sg_id!r} is empty.")
            if len(clean) != len(set(clean)):
                err("DUPLICATE_CHANNEL_IN_SORTING_GROUP", f"Sorting group {sg_id!r} contains duplicate channel IDs.")
            overlap = seen_sg & set(clean)
            if overlap:
                err("OVERLAPPING_SORTING_GROUPS", f"Sorting groups cannot overlap; shared channel(s): {sorted(overlap)}.")
            seen_sg.update(clean)

    needs_geometry = (
        mode == "grouped"
        or (mode == "tetrode" and sorter == "kilosort4")
        or (ref != "none" and scope == "local_geometry")
    )
    if needs_geometry and not has_real_geometry:
        err(
            "MISSING_PHYSICAL_GEOMETRY",
            f"Configuration (mode={mode!r}, sorter={sorter!r}, ref_scope={scope!r}) requires complete real physical channel_geometry.",
        )

    if ref != "none" and scope == "local_geometry" and spike_reference_local_radius_um is not None:
        rad_ok = False
        if (
            isinstance(spike_reference_local_radius_um, Sequence)
            and not isinstance(spike_reference_local_radius_um, (str, bytes))
            and len(spike_reference_local_radius_um) == 2
        ):
            try:
                r_in, r_out = float(spike_reference_local_radius_um[0]), float(spike_reference_local_radius_um[1])
                rad_ok = bool(np.isfinite(r_in) and np.isfinite(r_out) and 0.0 <= r_in < r_out)
            except Exception:
                rad_ok = False
        if not rad_ok:
            err(
                "INVALID_LOCAL_RADIUS_ANNULUS",
                f"spike_reference_local_radius_um must be a 2-number annulus (inner_um, outer_um) with 0 <= inner < outer; "
                f"got {spike_reference_local_radius_um!r}.",
            )

    if ref != "none" and scope == "hardware_group":
        rg_map = reference_groups or {}
        if not rg_map:
            err(
                "MISSING_REFERENCE_GROUPS",
                "hardware_group CAR/CMR requires explicit reference_groups declared independently of sorting groups.",
            )
        else:
            seen_rg: set[str] = set()
            overlaps_found = False
            for rg_id, members in rg_map.items():
                clean = [str(m).strip() for m in members if str(m).strip()]
                if len(clean) != len(set(clean)):
                    err("DUPLICATE_CHANNEL_IN_REFERENCE_GROUP", f"Reference group {rg_id!r} contains duplicate channel IDs.")
                if len(set(clean)) < 2:
                    err("UNDERPOPULATED_REFERENCE_GROUP", f"Reference group {rg_id!r} needs >=2 distinct contacts.")
                if seen_rg & set(clean):
                    overlaps_found = True
                seen_rg.update(clean)
            if overlaps_found:
                if not allow_overlapping_reference_groups:
                    err(
                        "OVERLAPPING_REFERENCE_GROUPS",
                        "Reference groups overlap; set allow_overlapping_reference_groups=True and provide complete sorting_reference_map.",
                    )
                elif not sorting_reference_map:
                    err(
                        "MISSING_SORTING_REFERENCE_MAP",
                        "Overlapping reference groups require an explicit sorting_reference_map assigning each sorting job to one reference group.",
                    )
            if sorting_reference_map:
                unknown_rgs = sorted({str(v).strip() for v in sorting_reference_map.values() if str(v).strip() not in rg_map})
                if unknown_rgs:
                    err(
                        "UNKNOWN_SORTING_REFERENCE_TARGET",
                        f"sorting_reference_map references unknown reference group(s): {unknown_rgs}.",
                    )
                expected_jobs = set((tetrode_groups or {}).keys()) if mode == "tetrode" else set((sorting_groups or {}).keys())
                if expected_jobs:
                    missing_jobs = sorted(expected_jobs - {str(k).strip() for k in sorting_reference_map.keys()})
                    if missing_jobs:
                        err(
                            "INCOMPLETE_SORTING_REFERENCE_MAP",
                            f"sorting_reference_map omits sorting job(s): {missing_jobs}.",
                        )

    return errors


VALID_OFFLINE_REFERENCES: frozenset[str] = frozenset(
    {"none", "car", "cmr", "bipolar_adjacent", "local_laplacian_1d"}
)


def _clean_str_series(series: pd.Series, fill: str = "") -> pd.Series:
    """Safely normalize any pandas Series (including nullable Int64/Float64/boolean/category) to stripped strings."""
    return series.astype(object).where(series.notna(), fill).astype(str).str.strip()


def validate_input_reference_status(
    input_reference: str | None,
    offline_reference: str,
    *,
    allow_rereference_nonnative_input: bool = False,
    context: str = "stream",
) -> dict[str, Any]:
    """Fail closed before offline spatial re-referencing unless stream acquisition status proves `hardware_native`."""
    status = str(input_reference or "unknown").strip().lower() or "unknown"
    if status not in VALID_INPUT_REFERENCES:
        raise ValueError(
            f"{context}: invalid input_reference={input_reference!r}; expected one of {sorted(VALID_INPUT_REFERENCES)}"
        )
    off_ref = str(offline_reference or "none").strip().lower() or "none"
    if off_ref not in VALID_OFFLINE_REFERENCES:
        raise ValueError(
            f"{context}: invalid offline_reference={offline_reference!r}; expected one of {sorted(VALID_OFFLINE_REFERENCES)}"
        )
    override_used = False
    warning = ""
    if off_ref != "none" and status != "hardware_native":
        if not allow_rereference_nonnative_input:
            raise ValueError(
                f"{context}: offline {off_ref.upper()} is refused for input_reference={status!r}. "
                "Declare explicit 'hardware_native' in the manifest, or pass allow_rereference_nonnative_input=True "
                "for a deliberate second re-reference sensitivity."
            )
        override_used = True
        warning = f"Deliberate offline {off_ref.upper()} applied to non-native input ({status})."
    return {
        "input_reference_status": status,
        "offline_reference_applied": off_ref,
        "rereference_override_used": override_used,
        "warning": warning,
    }


def validate_analysis_contracts(
    recordings: pd.DataFrame,
    events: pd.DataFrame | None = None,
    *,
    experimental_design: str | None = None,
    recording_is_animal: bool = False,
    epochs: pd.DataFrame | None = None,
    regions: pd.DataFrame | None = None,
    geometry: pd.DataFrame | None = None,
    require_source_files: bool = False,
    base_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate cohort metadata, biological replicate IDs, design consistency, and event/epoch bounds."""
    issues: list[dict[str, str]] = []

    def add_issue(severity: str, code: str, message: str) -> None:
        issues.append({"severity": severity, "code": code, "message": message})

    rec = recordings.copy() if recordings is not None else pd.DataFrame()
    ev = events.copy() if events is not None else pd.DataFrame()

    design = str(experimental_design or "").strip().lower()
    if design not in VALID_DESIGNS:
        add_issue(
            "error",
            "UNCONFIRMED_EXPERIMENTAL_DESIGN",
            f"experimental_design must be explicitly 'independent' or 'paired'; got {experimental_design!r}.",
        )

    if rec.empty:
        add_issue("error", "EMPTY_RECORDINGS", "recordings table is empty.")
    else:
        for req in ("recording_id", "group"):
            if req not in rec.columns:
                add_issue("error", "MISSING_COLUMN", f"recordings table missing required column {req!r}.")
        if {"recording_id", "group"} <= set(rec.columns):
            rec["recording_id"] = _clean_str_series(rec["recording_id"])
            rec["group"] = _clean_str_series(rec["group"])
            if rec["recording_id"].eq("").any():
                add_issue("error", "BLANK_RECORDING_ID", "recordings contains empty recording_id values.")
            if rec["recording_id"].duplicated().any():
                dups = rec.loc[rec["recording_id"].duplicated(), "recording_id"].unique().tolist()
                add_issue("error", "DUPLICATE_RECORDING_ID", f"Duplicate recording_id(s): {dups}")
            if rec["group"].eq("").any() or rec["group"].str.upper().str.startswith("UNCONFIRMED").any():
                add_issue("error", "BLANK_OR_UNCONFIRMED_GROUP", "recordings contains empty or UNCONFIRMED group values; fill real group names.")

            # Biological replicate (animal_id) contract: all-or-none, never silent fallback
            has_col = "animal_id" in rec.columns
            animal_series = _clean_str_series(rec["animal_id"]) if has_col else pd.Series("", index=rec.index)
            any_filled = bool(animal_series.ne("").any())
            all_filled = bool(animal_series.ne("").all()) and len(rec) > 0

            if any_filled and animal_series.str.upper().str.startswith("UNCONFIRMED").any():
                add_issue("error", "UNCONFIRMED_ANIMAL_ID", "animal_id contains UNCONFIRMED placeholder values; supply real animal IDs.")
            elif any_filled and not all_filled:
                add_issue(
                    "error",
                    "PARTIAL_ANIMAL_ID",
                    "animal_id is only partially populated; supply every recording's real animal_id.",
                )
            elif all_filled:
                rec["animal_id"] = animal_series
                if recording_is_animal and rec["animal_id"].duplicated().any():
                    add_issue(
                        "error",
                        "CONFLICTING_RECORDING_IS_ANIMAL",
                        "recording_is_animal=True conflicts with repeated animal_id entries in recordings.",
                    )
                groups_per_animal = rec.groupby("animal_id")["group"].nunique()
                if design == "independent" and (groups_per_animal > 1).any():
                    cross = sorted(groups_per_animal[groups_per_animal > 1].index.tolist())
                    add_issue(
                        "error",
                        "INDEPENDENT_ANIMAL_CROSS_GROUP",
                        f"Declared independent design, but animal_id(s) {cross} appear in multiple groups.",
                    )
                if design == "paired":
                    n_groups = int(rec["group"].nunique())
                    if n_groups < 2:
                        add_issue(
                            "error",
                            "PAIRED_REQUIRES_TWO_GROUPS",
                            f"Paired design requires at least 2 groups/conditions; found {n_groups}.",
                        )
                    elif not (groups_per_animal == n_groups).all():
                        incomplete = sorted(groups_per_animal[groups_per_animal != n_groups].index.tolist())
                        n_complete_animals = int((groups_per_animal == n_groups).sum())
                        sev_inc = "error" if n_complete_animals < 2 else "warning"
                        add_issue(
                            sev_inc,
                            "INCOMPLETE_PAIRED_ANIMALS",
                            f"Paired design has incomplete animal(s) missing one or more of {n_groups} conditions: "
                            f"{incomplete} ({n_complete_animals} complete animal(s) retained for paired tests).",
                        )
            else:
                if design == "paired":
                    add_issue(
                        "error",
                        "PAIRED_MISSING_ANIMAL_ID",
                        "Paired design requires explicit animal_id for every recording.",
                    )
                elif recording_is_animal:
                    rec["animal_id"] = rec["recording_id"]
                else:
                    add_issue(
                        "error",
                        "UNCONFIRMED_ANIMAL_ID",
                        "animal_id is absent. Supply real animal_id mapping or explicitly confirm recording_is_animal=True.",
                    )

            # Check stream input reference controlled vocabulary if present
            for ref_col in ("wb_input_reference", "spkc_input_reference", "lfp_input_reference"):
                if ref_col in rec.columns:
                    vals = _clean_str_series(rec[ref_col], "unknown").str.lower().replace("", "unknown")
                    bad_refs = sorted(set(vals) - VALID_INPUT_REFERENCES)
                    if bad_refs:
                        add_issue(
                            "error",
                            "INVALID_INPUT_REFERENCE_VALUE",
                            f"Column {ref_col!r} has invalid values {bad_refs}; allowed: {sorted(VALID_INPUT_REFERENCES)}.",
                        )
                    rec[ref_col] = vals

            if require_source_files:
                path_cols = [c for c in ("file_path", "wbc_file_path", "lfp_file_path") if c in rec.columns]
                if not path_cols:
                    add_issue("error", "MISSING_FILE_PATH_COLUMN", "recordings lacks file_path / wbc_file_path / lfp_file_path.")
                else:
                    for row in rec.itertuples(index=False):
                        found_any = False
                        for pc in path_cols:
                            raw_v = getattr(row, pc, None)
                            if raw_v is None or pd.isna(raw_v) or not str(raw_v).strip():
                                continue
                            found_any = True
                            p = Path(str(raw_v).strip()).expanduser()
                            if not p.is_absolute() and base_dir is not None:
                                p = (base_dir / p).resolve()
                            if not p.exists():
                                add_issue("error", "MISSING_SOURCE_FILE", f"Recording {row.recording_id!r} {pc} not found: {p}")
                        if not found_any:
                            add_issue("error", "EMPTY_SOURCE_PATH", f"Recording {row.recording_id!r} has no populated file path.")

    # Events contract (point events: recording_id, event_name, event_time_s)
    if not ev.empty:
        ev_name_col = "event_name" if "event_name" in ev.columns else ("mapped_event_name" if "mapped_event_name" in ev.columns else None)
        ev_time_col = "event_time_s" if "event_time_s" in ev.columns else ("event_time_sec" if "event_time_sec" in ev.columns else None)
        if "recording_id" not in ev.columns or ev_name_col is None or ev_time_col is None:
            add_issue(
                "error",
                "INVALID_EVENTS_SCHEMA",
                "events table must have recording_id, event_name (or mapped_event_name), and event_time_s (or event_time_sec).",
            )
        else:
            ev["recording_id"] = _clean_str_series(ev["recording_id"])
            ev["event_name"] = _clean_str_series(ev[ev_name_col])
            ev_t_arr = pd.to_numeric(ev[ev_time_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            ev["event_time_s"] = ev_t_arr
            if ev["event_name"].eq("").any() or ev["event_name"].str.upper().str.startswith("UNCONFIRMED").any():
                add_issue("error", "UNCONFIRMED_EVENT_NAME", "events table contains blank or UNCONFIRMED event_name values.")
            if (~np.isfinite(ev_t_arr)).any() or (ev_t_arr < 0).any():
                add_issue("error", "INVALID_EVENT_TIMES", "events table contains NaN, infinite, or negative event times.")
            if not rec.empty and "recording_id" in rec.columns:
                unknown = sorted(set(ev["recording_id"]) - set(rec["recording_id"]))
                if unknown:
                    add_issue("error", "UNKNOWN_EVENT_RECORDING", f"events references unknown recording_id(s): {unknown}")
                if "duration_s" in rec.columns:
                    rec_dur_arr = pd.to_numeric(rec["duration_s"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                    dur_map_ev = {
                        str(rid_d).strip(): float(d_v)
                        for rid_d, d_v in zip(rec["recording_id"], rec_dur_arr)
                        if np.isfinite(d_v) and float(d_v) > 0.0
                    }
                    oob_ev = [
                        f"{str(rid_e).strip()}@{float(t_e):.4f}s>{dur_map_ev[str(rid_e).strip()]:.4f}s"
                        for rid_e, t_e in zip(ev["recording_id"], ev_t_arr)
                        if str(rid_e).strip() in dur_map_ev
                        and np.isfinite(t_e)
                        and float(t_e) > dur_map_ev[str(rid_e).strip()] + 1e-3
                    ]
                    if oob_ev:
                        add_issue(
                            "error",
                            "OUT_OF_BOUNDS_EVENT_TIME",
                            f"events contains timestamp(s) after recording end: {oob_ev[:5]}",
                        )
            if "event_id" not in ev.columns:
                ev = ev.sort_values(["recording_id", "event_name", "event_time_s"]).reset_index(drop=True)
                ev["event_id"] = [f"ev_{i + 1:04d}" for i in range(len(ev))]
            else:
                ev["event_id"] = _clean_str_series(ev["event_id"])
                if ev["event_id"].eq("").any():
                    add_issue("error", "BLANK_EVENT_ID", "events table contains blank event_id value(s).")
                dup_ev_mask = ev.duplicated(["recording_id", "event_id"], keep=False) & ev["event_id"].ne("")
                if dup_ev_mask.any():
                    dup_desc = [
                        f"{rid_d}/{eid_d}@{sorted(float(x) for x in grp_d['event_time_s'].dropna().tolist())}"
                        for (rid_d, eid_d), grp_d in ev.loc[dup_ev_mask].groupby(["recording_id", "event_id"], sort=True)
                    ]
                    add_issue(
                        "error",
                        "DUPLICATE_EVENT_ID",
                        f"events table contains duplicate event_id(s) within the same recording: {dup_desc[:5]}. "
                        "Every event within a recording must carry a unique event_id.",
                    )

    # Optional Epochs contract
    if epochs is not None and not epochs.empty:
        ep = epochs.copy()
        s_col = "start_s" if "start_s" in ep.columns else ("epoch_start_sec" if "epoch_start_sec" in ep.columns else None)
        e_col = "stop_s" if "stop_s" in ep.columns else ("epoch_stop_sec" if "epoch_stop_sec" in ep.columns else None)
        if not {"recording_id", "phase"} <= set(ep.columns) or s_col is None or e_col is None:
            add_issue("error", "INVALID_EPOCHS_SCHEMA", "epochs table requires recording_id, phase, start_s, stop_s.")
        else:
            ep["recording_id"] = _clean_str_series(ep["recording_id"])
            ep_phase = _clean_str_series(ep["phase"])
            if ep_phase.eq("").any() or ep_phase.str.upper().str.startswith("UNCONFIRMED").any():
                add_issue("error", "UNCONFIRMED_EPOCH_PHASE", "epochs table contains blank or UNCONFIRMED phase values.")
            if not rec.empty and "recording_id" in rec.columns:
                unknown_ep = sorted(set(ep["recording_id"]) - set(rec["recording_id"]))
                if unknown_ep:
                    add_issue("error", "UNKNOWN_EPOCH_RECORDING", f"epochs references unknown recording_id(s): {unknown_ep}")
            if "epoch_id" in ep.columns:
                ep_ids = _clean_str_series(ep["epoch_id"])
                if ep_ids.eq("").any():
                    add_issue("error", "BLANK_EPOCH_ID", "epochs table contains blank epoch_id value(s).")
                dup_ep_m = ep.assign(_eid=ep_ids).duplicated(["recording_id", "_eid"], keep=False) & ep_ids.ne("")
                if dup_ep_m.any():
                    dup_ep_desc = sorted(
                        {
                            f"{r_e}/{eid_e}"
                            for r_e, eid_e in zip(ep.loc[dup_ep_m, "recording_id"], ep_ids.loc[dup_ep_m])
                        }
                    )
                    add_issue(
                        "error",
                        "DUPLICATE_EPOCH_ID",
                        f"epochs table contains duplicate epoch_id(s) within the same recording: {dup_ep_desc[:5]}.",
                    )
            starts_arr = pd.to_numeric(ep[s_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            stops_arr = pd.to_numeric(ep[e_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            if (
                (~np.isfinite(starts_arr)).any()
                or (~np.isfinite(stops_arr)).any()
                or (starts_arr < 0).any()
                or (stops_arr <= starts_arr).any()
            ):
                add_issue("error", "INVALID_EPOCH_BOUNDS", "epochs table has invalid, non-finite, or non-increasing [start_s, stop_s) bounds.")
            if not rec.empty and {"recording_id", "duration_s"} <= set(rec.columns):
                rec_dur_ep_arr = pd.to_numeric(rec["duration_s"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                dur_map_ep = {
                    str(rid_d).strip(): float(d_v)
                    for rid_d, d_v in zip(rec["recording_id"], rec_dur_ep_arr)
                    if np.isfinite(d_v) and float(d_v) > 0.0
                }
                oob_ep = [
                    f"{rid_e}:[{float(s_e):.4f},{float(e_e):.4f})>{dur_map_ep[rid_e]:.4f}s"
                    for rid_e, s_e, e_e in zip(ep["recording_id"], starts_arr, stops_arr)
                    if rid_e in dur_map_ep
                    and np.isfinite(s_e)
                    and np.isfinite(e_e)
                    and float(e_e) > dur_map_ep[rid_e] + 1e-3
                ]
                if oob_ep:
                    add_issue(
                        "error",
                        "OUT_OF_BOUNDS_EPOCH_WINDOW",
                        f"epochs contains window(s) extending past recording end: {oob_ep[:5]}",
                    )

    # Optional Regions contract
    if regions is not None and not regions.empty:
        reg_df = regions.copy()
        if not {"channel_id", "region"} <= set(reg_df.columns):
            add_issue("error", "INVALID_REGIONS_SCHEMA", "regions table requires channel_id and region columns.")
        else:
            reg_df["channel_id"] = _clean_str_series(reg_df["channel_id"])
            reg_df["region"] = _clean_str_series(reg_df["region"])
            if reg_df["channel_id"].eq("").any() or reg_df["region"].eq("").any() or reg_df["region"].str.upper().str.startswith("UNCONFIRMED").any():
                add_issue("error", "UNCONFIRMED_REGION_MAPPING", "regions table contains blank channel_id or blank/UNCONFIRMED region values.")
            r_rid = _clean_str_series(reg_df["recording_id"]) if "recording_id" in reg_df.columns else pd.Series("", index=reg_df.index)
            r_sid = _clean_str_series(reg_df["stream_id"]).str.upper() if "stream_id" in reg_df.columns else pd.Series("", index=reg_df.index)
            if not rec.empty and "recording_id" in rec.columns:
                unk_reg_rids = sorted({x for x in r_rid.tolist() if x} - set(rec["recording_id"]))
                if unk_reg_rids:
                    add_issue("error", "UNKNOWN_REGION_RECORDING", f"regions references unknown recording_id(s): {unk_reg_rids[:5]}")
            dup_reg = reg_df.assign(_r=r_rid, _s=r_sid).duplicated(["_r", "_s", "channel_id"], keep=False) & reg_df["channel_id"].ne("")
            if dup_reg.any():
                add_issue(
                    "error",
                    "DUPLICATE_REGION_MAPPING",
                    "regions table contains duplicate (recording_id, stream_id, channel_id) rows.",
                )

    # Optional Geometry contract
    if geometry is not None and not geometry.empty:
        geom_df = geometry.copy()
        if not {"channel_id", "x_um", "y_um"} <= set(geom_df.columns):
            add_issue("error", "INVALID_GEOMETRY_SCHEMA", "geometry table requires channel_id, x_um, and y_um columns.")
        else:
            geom_df["channel_id"] = _clean_str_series(geom_df["channel_id"])
            gx_arr = pd.to_numeric(geom_df["x_um"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            gy_arr = pd.to_numeric(geom_df["y_um"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            if geom_df["channel_id"].eq("").any() or not (np.isfinite(gx_arr).all() and np.isfinite(gy_arr).all()):
                add_issue("error", "INVALID_GEOMETRY_COORDS", "geometry table contains blank channel_id or non-finite x_um/y_um coordinates.")
            g_rid = _clean_str_series(geom_df["recording_id"]) if "recording_id" in geom_df.columns else pd.Series("", index=geom_df.index)
            if not rec.empty and "recording_id" in rec.columns:
                unk_geom_rids = sorted({x for x in g_rid.tolist() if x} - set(rec["recording_id"].astype(str).str.strip()))
                if unk_geom_rids:
                    add_issue("error", "UNKNOWN_GEOMETRY_RECORDING", f"geometry references unknown recording_id(s): {unk_geom_rids[:5]}")
            dup_geom = geom_df.assign(_r=g_rid).duplicated(["_r", "channel_id"], keep=False) & geom_df["channel_id"].ne("")
            if dup_geom.any():
                add_issue("error", "DUPLICATE_GEOMETRY_CHANNEL", "geometry table contains duplicate channel_id coordinates.")

    issues_df = pd.DataFrame(issues, columns=["severity", "code", "message"])
    n_errors = int((issues_df["severity"] == "error").sum()) if not issues_df.empty else 0
    n_warnings = int((issues_df["severity"] == "warning").sum()) if not issues_df.empty else 0
    n_animals = int(rec["animal_id"].nunique()) if (not rec.empty and "animal_id" in rec.columns) else 0
    report = {
        "valid": n_errors == 0,
        "n_errors": n_errors,
        "n_warnings": n_warnings,
        "experimental_design": design or None,
        "n_recordings": int(len(rec)),
        "n_animals": n_animals,
    }
    return rec, ev, issues_df, report
