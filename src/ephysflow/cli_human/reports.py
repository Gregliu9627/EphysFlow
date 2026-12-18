"""Self-contained offline HTML reports (`qc_report.html`, `summary_report.html`) & `methods_draft.md`."""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import __version__
from ..contracts import read_table
from ..core.bundle import verify_bundle_lock_status
from ..paths import bundle_lock_path, list_recording_ids
from ..review import ISI_FRACTION_ALERT, ISI_RATIO_ALERT
from ..provenance import full_sha256, read_run_manifest, stale_manifest_inputs

_CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       background:#f8fafc; color:#0f172a; margin:0; padding:26px 34px; line-height:1.55; }
.wrap { max-width:1200px; margin:0 auto; }
h1 { font-size:23px; margin:0 0 6px 0; }
h2 { font-size:17px; margin:24px 0 10px 0; border-bottom:2px solid #e2e8f0; padding-bottom:5px; }
.sub { color:#475569; font-size:13.5px; margin-bottom:18px; }
.cards { display:grid; grid-template-columns:repeat(auto-fit, minmax(185px, 1fr)); gap:12px; margin-bottom:20px; }
.card { background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:14px 16px; }
.card .k { font-size:11.5px; color:#64748b; text-transform:uppercase; }
.card .v { font-size:21px; font-weight:700; margin-top:4px; }
table { width:100%; border-collapse:collapse; background:#fff; border:1px solid #e2e8f0; border-radius:8px; font-size:13px; margin-bottom:16px; }
th { background:#f1f5f9; text-align:left; padding:9px 11px; color:#334155; border-bottom:1px solid #cbd5e1; }
td { padding:8px 11px; border-bottom:1px solid #f1f5f9; }
.badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11.5px; font-weight:600; }
.ok { background:#dcfce7; color:#166534; }
.warn { background:#fef3c7; color:#92400e; }
.err { background:#fee2e2; color:#991b1b; }
.muted { background:#f1f5f9; color:#475569; }
pre { background:#0f172a; color:#f8fafc; padding:16px; border-radius:8px; white-space:pre-wrap; font-size:12.5px; }
"""


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _badge(text: str, cls: str = "muted") -> str:
    return f'<span class="badge {cls}">{escape(text)}</span>'


def _adc_panel(rid: str, folder: Path) -> str:
    """Report effective channel decisions, including exceptions revoked by a full scan."""
    table = folder / "artifacts" / "channel_qc_effective.parquet"
    if not table.is_file():
        return ""
    df = read_table(table)
    if df.empty or "adc_mode" not in df:
        return ""
    warnings = df.channel_warning.fillna("").astype(str)
    candidates = df.adc_exception_candidate
    kept = df.adc_exception_applied & df.is_usable
    rows = []
    for r in df[candidates | warnings.ne("")].itertuples():
        def fmt(val, unit=""):
            return f"{val:.3g}{unit}" if np.isfinite(val) else "—"

        decision = "Exception kept" if r.adc_exception_applied and r.is_usable else (
            "Usable" if r.is_usable else "Excluded")
        values = [str(r.channel_id), decision, fmt(100*r.adc_equal_fraction, "%"), fmt(r.adc_step_counts),
                  fmt(r.adc_zero_ratio), fmt(r.adc_max_hold_ms), fmt(getattr(r, "full_scan_max_hold_ms", np.nan)),
                  fmt(r.hf_probe_ratio), fmt(r.hf_neighbor_ratio), str(r.channel_warning or r.qc_reason)]
        rows.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in values) + "</tr>")
    return (
        f"<details><summary>{escape(rid)} · {escape(str(df.adc_mode.iloc[0]))} · "
        f"{int(candidates.sum())} sampled candidates · {int(kept.sum())} exceptions kept · "
        f"{int(warnings.ne('').sum())} warnings</summary>"
        "<table><thead><tr><th>Contact</th><th>Effective</th><th>Equal</th><th>Step (counts)</th>"
        "<th>Zero ratio</th><th>Hold (ms)</th><th>Full scan (ms)</th><th>HF / probe</th>"
        "<th>HF / local</th><th>Warning or QC</th></tr></thead><tbody>"
        + ("".join(rows) or '<tr><td colspan="10">No flagged contacts</td></tr>') + "</tbody></table></details>"
    )


def generate_qc_report_html(derivatives: str | Path, *, output_path: str | Path | None = None) -> Path:
    root = Path(derivatives).expanduser().resolve()
    out = Path(output_path).expanduser().resolve() if output_path else (root / "qc_report.html")
    # Use the authoritative current cohort in metadata/recordings.csv rather than scanning
    # historical derivatives/recordings/* directories that may contain removed recordings.
    meta_recs_p = root / "metadata" / "recordings.csv"
    if meta_recs_p.is_file():
        meta_df = read_table(meta_recs_p)
        if "recording_id" in meta_df.columns:
            rec_ids = list(
                dict.fromkeys(
                    str(r).strip()
                    for r in meta_df["recording_id"].dropna().tolist()
                    if str(r).strip()
                )
            )
        else:
            rec_ids = list_recording_ids(root)
    else:
        rec_ids = list_recording_ids(root)
    rows_html: list[str] = []
    total_demoted = 0
    n_drift_warn = 0
    n_mains_warn = 0
    sensitivity_rows: list[str] = []
    adc_panels = []

    for rid in rec_ids:
        rroot = root / "recordings" / rid
        qc_sum = _load_json(rroot / "qc" / "qc_summary.json")
        if qc_sum.get("neuropixels_adc_mode"):
            adc_panels.append(_adc_panel(rid, rroot))
        art_sum = _load_json(rroot / "artifacts" / "artifact_scan_summary.json")
        ln_sum = _load_json(rroot / "qc" / "line_noise_summary.json")
        dr_sum = _load_json(rroot / "drift_audit" / "drift_audit_summary.json")

        dur_s = float(art_sum.get("scan_duration_s") or qc_sum.get("duration_s") or 0.0)
        n_ch = int(qc_sum.get("n_channels", 0))
        n_ok = int(art_sum.get("n_usable_after_demotion", qc_sum.get("n_usable_initial", 0)))
        n_dem = int(art_sum.get("n_demoted_channels", 0))
        total_demoted += n_dem
        sh_pct = float(art_sum.get("shared_bad_fraction", 0.0)) * 100.0

        ln_sev = str(ln_sum.get("severity", "unknown"))
        fp_ln = _load_json(rroot / "qc" / "lfp_line_noise_summary.json") or ln_sum
        if ln_sev in {"moderate", "high"} or fp_ln.get("severity") in {"moderate", "high"}:
            n_mains_warn += 1
        ln_badge = _badge(
            f"{ln_sev} ({ln_sum.get('max_prominence_db', 0)} dB)",
            "ok" if ln_sev == "clean" else ("warn" if ln_sev == "moderate" else "err"),
        )

        hz = fp_ln.get("dominant_mains_hz")
        if hz:
            ln_badge += f'<br>LFP {float(hz):g} Hz ({float(fp_ln.get("max_prominence_db", 0)):.1f} dB)'
        table = rroot / "lfp" / "lfp_notch_sensitivity.parquet"
        if table.is_file():
            sensitivity = read_table(table)
            for band, group in sensitivity.groupby("band", sort=False):
                values = group[["band_power_change_pct", "band_power_fraction_change_pct",
                                "total_power_1_100_change_pct"]].median()
                cells = "".join(f"<td>{v:+.3f}%</td>" if np.isfinite(v) else "<td>n/a</td>" for v in values)
                primary = "on" if group["primary_notched"].iloc[0] else "off"
                sensitivity_rows.append(
                    f'<tr><td>{escape(rid)}</td><td>{escape(str(band))}</td>'
                    f'<td>{group["mains_hz"].iloc[0]:g} Hz</td><td>{primary}</td>{cells}</tr>'
                )

        d_stat = str(dr_sum.get("primary_status", "pending"))
        if d_stat in {"AMPLITUDE_DRIFT_OR_MICROMOTION", "THRESHOLD_NOISE_DRIFT"}:
            n_drift_warn += 1
        d_badge = _badge(
            d_stat,
            "ok" if d_stat == "STABLE" else ("warn" if "DRIFT" in d_stat else "muted"),
        )

        rows_html.append(
            f"<tr><td><b>{escape(rid)}</b></td>"
            f"<td>{dur_s/60.0:.1f} min ({dur_s:.1f}s)</td>"
            f"<td>{n_ok} / {n_ch}</td>"
            f"<td>-{n_dem}</td>"
            f"<td>{sh_pct:.2f}%</td>"
            f"<td>{ln_badge}</td>"
            f"<td>{d_badge}</td></tr>"
        )

    sensitivity_section = ""
    if n_mains_warn:
        sensitivity_section = (
            "<h2>Line noise and normalized power</h2>"
            "<p>Check the absolute band power and the 1–100 Hz denominator together. "
            "A mains peak can change relative power even outside the affected band. "
            "Keep a prespecified notch policy across groups.</p>"
        )
    if sensitivity_rows:
        sensitivity_section += (
            "<p>Channel median change when switching the notch from off to on, using the same masks. "
            "Primary identifies the setting used for the main results.</p>"
            "<table><thead><tr><th>Recording</th><th>Band</th><th>Notch</th><th>Primary</th>"
            "<th>Absolute power</th><th>Relative power</th><th>Total 1–100 Hz</th></tr></thead>"
            "<tbody>" + "".join(sensitivity_rows) + "</tbody></table>"
        )
    adc_section = (
        "<h2>Neuropixels AP contact evidence</h2>"
        "<p>Audit keeps the repeat gate. Guarded can rescue borderline contacts with compatible integer steps "
        "and nearby spectral evidence. Full scans revoke exceptions for holds ≥0.5 ms. "
        "Zero ratio compares zero steps with the mean count at ±1 estimated step. "
        "HF uses the upper fifth of the Nyquist band. Warnings require inspection. A dash means unavailable.</p>"
        + "".join(adc_panels)
    ) if adc_panels else ""
    group_info = ""
    if meta_recs_p.is_file() and "group" in meta_df and not meta_df.empty:
        from ..downstream.inference import _cohort_order
        order, source = _cohort_order(meta_df)
        if len(order) == 2:
            group_info = (f"<p>Default comparison uses {escape(str(order[1]))} minus {escape(str(order[0]))} "
                          f"({escape(source)}). Check Recordings.group_index before inference.</p>")

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>EphysFlow Pre-Sorting QC Report</title><style>{_CSS}</style></head>
<body><div class="wrap">
<h1>EphysFlow Upstream QC, Line-Noise &amp; Drift Precheck Report (v{escape(__version__)})</h1>
<div class="sub">Directory: {escape(str(root))} · Verify usable channels, closed-loop bad-channel demotion, mains interference, and long-horizon drift before spike sorting</div>
<div class="cards">
  <div class="card"><div class="k">Recordings</div><div class="v">{len(rec_ids)}</div></div>
  <div class="card"><div class="k">Demoted Bad Channels</div><div class="v">{total_demoted}</div></div>
  <div class="card"><div class="k">Line-Noise Warnings</div><div class="v">{n_mains_warn}</div></div>
  <div class="card"><div class="k">Drift Warnings</div><div class="v">{n_drift_warn}</div></div>
</div>
{group_info}
<h2>Per-Recording Precheck Overview</h2>
<table><thead><tr><th>Recording ID</th><th>Duration</th><th>Usable / Total Ch</th><th>Closed-Loop Demoted</th><th>Shared Artifact %</th><th>Mains Diagnosis</th><th>Long-Horizon Drift</th></tr></thead>
<tbody>{"".join(rows_html) or '<tr><td colspan="7">No recordings found</td></tr>'}</tbody></table>
<p>Drift labels are screening flags. Stable noise and changing threshold counts alone do not establish biological modulation.</p>
{adc_section}
{sensitivity_section}
</div></body></html>
"""
    out.write_text(html, encoding="utf-8")
    return out


def inspect_recipe_freshness(derivatives: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    """Classify discovered recipe directories into `(completed_current_names, stale_pending_records)`."""
    root = Path(derivatives).expanduser().resolve()
    lock_p = bundle_lock_path(root).resolve()
    lock_ok, lock_state, lock_reason, _ = verify_bundle_lock_status(root)
    cur_lock_sha = full_sha256(lock_p) if (lock_ok and lock_p.is_file()) else None
    recipes_dir = root / "recipes"
    if not recipes_dir.is_dir():
        return [], []

    completed: list[str] = []
    stale: list[dict[str, str]] = []
    for p in sorted(recipes_dir.iterdir()):
        if not p.is_dir() or not (p / "recipe_summary.json").is_file():
            continue
        mf_path = p / "run_manifest.json"
        mf = read_run_manifest(mf_path)
        if not lock_ok or cur_lock_sha is None:
            reason_msg = (
                f"bundle pending re-lock ({lock_reason}); run `ephys resume` and re-run recipe"
                if lock_state == "pending_relock"
                else "bundle_lock.json is not currently locked"
            )
            stale.append({"recipe": p.name, "reason": reason_msg})
            continue
        if mf is None:
            stale.append({"recipe": p.name, "reason": "missing or unreadable run_manifest.json"})
            continue
        in_fp = mf.get("input_fingerprints")
        lock_entry = in_fp.get(str(lock_p)) if isinstance(in_fp, dict) else None
        if not isinstance(lock_entry, dict) or lock_entry.get("sha256") != cur_lock_sha:
            stale.append({"recipe": p.name, "reason": "bound to an older bundle_lock.json SHA-256"})
            continue
        if stale_manifest_inputs(mf_path):
            stale.append({"recipe": p.name, "reason": "manifest inputs changed since recipe execution"})
            continue
        out_fp = (mf.get("extra") or {}).get("output_fingerprints")
        if isinstance(out_fp, dict):
            tampered = any(
                not (p / str(rel)).is_file() or full_sha256(p / str(rel)) != str(exp_sha)
                for rel, exp_sha in out_fp.items()
            )
            if tampered:
                stale.append({"recipe": p.name, "reason": "recipe output file missing or hash-mismatched"})
                continue
        completed.append(p.name)
    return completed, stale


def _retention_evidence(root: Path, recs: dict[str, Any], locked: bool) -> tuple[str, str]:
    """Summarize only frozen evidence. Absent or incomplete fields are unknown."""
    if not locked or not recs:
        return "", "Current retained-unit evidence is unavailable until the bundle is locked."

    def counts(frame: pd.DataFrame) -> list[int | None]:
        if frame.empty:
            return [0, 0, 0, 0]
        tiers = frame.get("auto_tier", pd.Series(index=frame.index, dtype=str)).fillna("")
        labels = frame.get("kilosort_label", pd.Series(index=frame.index, dtype=str)).fillna("").astype(str).str.strip().str.lower()
        quality = frame.reindex(columns=["isi_violation_fraction", "isi_violations_ratio"]).apply(pd.to_numeric, errors="coerce")
        high = (quality.iloc[:, 0] > ISI_FRACTION_ALERT) | (quality.iloc[:, 1] > ISI_RATIO_ALERT)
        known_tiers = tiers.isin(["strict_sua", "usable_responsive"]).all()
        return [
            int((tiers == "strict_sua").sum()) if known_tiers else None,
            int((tiers == "usable_responsive").sum()) if known_tiers else None,
            int(high.sum()) if np.isfinite(quality.to_numpy(dtype=float)).all() else None,
            int((labels == "mua").sum()) if labels.ne("").all() else None,
        ]

    rows = {}
    for rid, info in recs.items():
        rel = ((info.get("artifacts") or {}).get("curated_units") or {}).get("relpath")
        if rel and (root / rel).is_file():
            rows[rid] = counts(read_table(root / rel))
        else:
            rows[rid] = [None] * 4

    def show(value: int | None) -> str:
        return str(value) if value is not None else "unavailable"

    labels = ("strict_sua", "usable_responsive", "High ISI", "Kilosort mua")
    totals = [show(sum(col) if None not in col else None) for col in zip(*rows.values())]
    note = (
        "Counts by tier and overlapping quality flag were "
        + ", ".join(f"{label} {total}" for label, total in zip(labels, totals))
        + ". High ISI flags a violation fraction above 2% or a normalized ratio above 0.5. "
        "Neither retention nor an automatic tier establishes single-unit isolation or stimulus responsiveness."
    )
    table = (
        "<h3>Evidence for included candidates</h3><table><thead><tr><th>Recording ID</th>"
        + "".join(f"<th>{label}</th>" for label in labels)
        + "</tr></thead><tbody>"
        + "".join(
            f"<tr><td>{escape(rid)}</td>" + "".join(f"<td>{show(v)}</td>" for v in values) + "</tr>"
            for rid, values in rows.items()
        )
        + "</tbody></table>"
    )
    graded = [r for r in recs.values() if r.get("unit_scope") in {"primary", "extended"}]
    if any(r.get("unit_scope", "legacy") == "legacy" for r in recs.values()):
        graded = [r for r in graded if r.get("n_review_retained", 0) or r.get("n_curated_sua_units", 0)]
    if graded:
        scopes = ", ".join(sorted({r["unit_scope"] for r in graded}))
        retained = sum(r["n_review_retained"] for r in graded)
        counts_by_grade = ", ".join(f"{g} {sum(r['retained_by_grade'].get(g,0) for r in graded)}" for g in "ABC")
        note += (f" Of {retained} manually retained candidates ({counts_by_grade}), the locked analysis scope was {scopes}."
                 " Primary includes A only. Extended includes A and B. C remains review-only.")
    np_policies = [r.get("quality_policy") or {} for r in graded]
    current = [p for p in np_policies if p.get("profile") == "neuropixels" and p.get("version") == 4]
    if current:
        modes = ", ".join(sorted({p["neuropixels_adc_mode"] for p in current}))
        thresholds = ", ".join(sorted({str(p["min_local_separation"]) for p in current}))
        note += (f" Neuropixels v4 used AP contact mode {modes} and local separation threshold {thresholds}. "
                 "All cluster pairs within each recording were screened on common clean segments with at least "
                 "50 spikes per train. One-to-one matches within ±0.5 ms covering at least half of a train "
                 "excluded that cluster from SUA and precluded grade A for its partner. "
                 "Insufficient refractory evidence means even zero violations would not support the limit.")
    wire = [p for p in np_policies if p.get("profile") == "microwire" and p.get("version") == 5]
    if wire:
        note += (f" Microwire v5 screening covered {len(wire)} recording(s). Cross-contact matching "
                 "used one-to-one coincidences within ±0.1 ms on shared clean segments ≥200 ms, "
                 "with ≥50 spikes per train. Matching ≥50% of a unit's spikes at ≥2 times the largest "
                 "of eight within-segment circular shift counts limited that unit to grade C. "
                 "A less-overlapping peer was limited to B. Shared spectral peaks and waveform residuals, "
                 "where available, were review aids only. No predicted component was subtracted from analysis data.")
    screens = [r["split_screen"] for r in recs.values() if "split_screen" in r]
    if screens:
        merged = sum(s["n_merge"] for s in screens)
        separate = sum(s["n_separate"] for s in screens)
        note += (f" Screening for possible split units covered {len(screens)} recording(s) before scope selection."
                 " It compared grade A/B clusters within a common mask using template and footprint similarity,"
                 " short-lag cross-correlations and pooled interspike intervals."
                 f" Reviewers selected {merged} merge(s) and kept {separate} pair(s) separate across all rounds.")
        if merged:
            note += (" Merged spike times were pooled without shifts or deletions. Waveforms and quality grades"
                     " were recomputed before fresh manual review.")
    return table, note


def generate_summary_and_methods(derivatives: str | Path) -> tuple[Path, Path]:
    """Generate `summary_report.html` and auto-populated English `methods_draft.md`."""
    root = Path(derivatives).expanduser().resolve()
    lock_ok, lock_state, lock_reason, _ = verify_bundle_lock_status(root)
    lock = _load_json(bundle_lock_path(root))
    recs = lock.get("recordings") or {}
    total_units = sum(int(r.get("n_curated_sua_units", 0)) for r in recs.values())
    reviewers = sorted({rev for r in recs.values() for rev in (r.get("reviewers") or [])})

    from .result_figures import render_results

    recipe_names, stale_recipes = inspect_recipe_freshness(root)
    figures_html = render_results(root, recipe_names, lock)
    stale_names = [r["recipe"] for r in stale_recipes]
    relock_methods_note = (
        " Bundle status: PENDING RE-LOCK (metadata or upstream QC/LFP changed since bundle_lock.json was frozen; run `ephys resume` before final reporting)."
        if lock_state == "pending_relock"
        else ""
    )
    stale_methods_note = (
        f" Outdated recipes pending re-run against current bundle_lock.json: {', '.join(stale_names)}."
        if stale_names
        else ""
    )

    guard_vals: set[float] = set()
    mua_guard_vals: set[float] = set()
    for info in recs.values():
        cim_entry = ((info.get("artifacts") or {}).get("clean_interval_map") or {})
        rel = cim_entry.get("relpath")
        if not rel:
            continue
        cim_path = (root / str(rel)).resolve()
        if cim_path.is_file():
            try:
                cim_df = read_table(cim_path)
                if "boundary_exclusion_ms" in cim_df.columns and not cim_df.empty:
                    if "mask_key" in cim_df.columns:
                        is_mua_mk = cim_df["mask_key"].fillna("").astype(str).str.startswith("mua__")
                        sua_vals = pd.to_numeric(cim_df.loc[~is_mua_mk, "boundary_exclusion_ms"], errors="coerce").dropna().to_numpy(float)
                        mua_vals = pd.to_numeric(cim_df.loc[is_mua_mk, "boundary_exclusion_ms"], errors="coerce").dropna().to_numpy(float)
                    else:
                        sua_vals = pd.to_numeric(cim_df["boundary_exclusion_ms"], errors="coerce").dropna().to_numpy(float)
                        mua_vals = np.empty(0, dtype=float)
                    for v in sua_vals:
                        if np.isfinite(v) and v >= 0.0:
                            guard_vals.add(round(float(v), 6))
                    for v in mua_vals:
                        if np.isfinite(v) and v >= 0.0:
                            mua_guard_vals.add(round(float(v), 6))
            except Exception:
                pass
    if guard_vals:
        sorted_g = sorted(guard_vals)
        guard_label = (
            f"{sorted_g[0]:g} ms"
            if len(sorted_g) == 1
            else "/".join(f"{v:g}" for v in sorted_g) + " ms"
        )
    elif mua_guard_vals:
        sorted_mg = sorted(mua_guard_vals)
        guard_label = (
            f"{sorted_mg[0]:g} ms"
            if len(sorted_mg) == 1
            else "/".join(f"{v:g}" for v in sorted_mg) + " ms"
        )
    else:
        guard_label = "20 ms"

    hw_meta = _load_json(root / "metadata" / "hardware_topology.json")
    pre_mf = read_run_manifest(root / "qc_precheck_manifest.json") or {}
    pre_cfg = pre_mf.get("config") or {}
    pre_extra = pre_mf.get("extra") or {}

    spike_ref = str(hw_meta.get("spike_reference", "none")).strip().lower()
    spike_ref_scope = str(hw_meta.get("spike_reference_scope", "sorting_group")).strip().lower()
    if spike_ref in {"", "none"}:
        ref_clause = "No spatial cross-channel re-referencing was applied prior to spike sorting (`spike_reference: none`)."
    else:
        ref_clause = f"Explicit leave-one-out spatial re-referencing (`spike_reference: {spike_ref}`, scope: `{spike_ref_scope}`) was applied prior to spike sorting."

    qc_cfg = pre_cfg.get("qc") or {}
    qc_profile = str(qc_cfg.get("profile", "standard")).strip().lower() or "standard"
    lfp_cfg = pre_cfg.get("lfp") or {}
    lfp_reref = str(pre_extra.get("lfp_rereference_mode", lock.get("lfp_rereference_mode", "none"))).strip().lower()
    raw_nm = lfp_cfg.get("notch_mode", "off")
    notch_mode = "on" if raw_nm is True else ("off" if raw_nm is False else str(raw_nm).strip().lower())
    psd_method = str(lfp_cfg.get("psd_method", "welch")).strip().lower()

    # Inspect actual spike bandpass cutoffs, taper/padding parameters, curation source (Phy vs HTML),
    # and observed psd_method_used across locked manifests/tables.
    bp_cutoffs: set[tuple[float, float]] = set()
    ks_pre_ref_cutoffs: set[float] = set()
    taper_vals: set[float] = set()
    obs_psd_methods: set[str] = set()
    used_phy_curation = False
    used_html_curation = False
    actual_rates_map = pre_extra.get("actual_stream_sampling_rates_hz") or {}
    mask_pad_sec = float(qc_cfg.get("mask_padding_sec", 0.5))
    for rid_m, info_m in recs.items():
        bp_rel = ((info_m.get("artifacts") or {}).get("lfp_band_power") or {}).get("relpath")
        if bp_rel:
            bp_p = (root / str(bp_rel)).resolve()
            if bp_p.is_file():
                try:
                    bp_df_m = read_table(bp_p)
                    if not bp_df_m.empty and "psd_method_used" in bp_df_m.columns:
                        for pm in bp_df_m["psd_method_used"].dropna().astype(str).str.strip().tolist():
                            if pm:
                                obs_psd_methods.add(pm)
                except Exception:
                    pass
        sort_mf_p = root / "recordings" / str(rid_m) / "sorting" / str(lock.get("sorting_mode", "per_channel")) / str(lock.get("sorter", "mountainsort5")) / "run_manifest.json"
        if sort_mf_p.is_file():
            try:
                smf = read_run_manifest(sort_mf_p) or {}
                smf_cfg = smf.get("config") or {}
                fcfg = smf_cfg.get("filtering") or {}
                scfg = smf_cfg.get("sorting") or {}
                lo_bp = float(fcfg.get("spike_low_hz", scfg.get("bandpass_min_hz", 300.0)))
                hi_bp = float(fcfg.get("spike_high_hz", scfg.get("bandpass_max_hz", 6000.0)))
                if lock.get("sorter") == "kilosort4":
                    if spike_ref == "cmr":
                        ks_pre_ref_cutoffs.add(lo_bp)
                    lo_bp = float(fcfg.get("waveform_low_hz", lo_bp))
                    hi_bp = float(fcfg.get("waveform_high_hz", hi_bp))
                rec_sf_info = actual_rates_map.get(str(rid_m)) or {}
                wbc_sf_m = float(rec_sf_info.get("wbc_sampling_rate_hz", 0.0) or 0.0)
                if wbc_sf_m > 0.0:
                    hi_bp = min(hi_bp, round(0.45 * wbc_sf_m, 3))
                if np.isfinite(lo_bp) and np.isfinite(hi_bp) and hi_bp > lo_bp:
                    bp_cutoffs.add((round(lo_bp, 3), round(hi_bp, 3)))
                tap_v = scfg.get("silence_taper_ms")
                if tap_v is not None and np.isfinite(float(tap_v)):
                    taper_vals.add(round(float(tap_v), 3))
            except Exception:
                pass
        arts_m = info_m.get("artifacts") or {}
        cur_rel = (
            (arts_m.get("curated_units") or arts_m.get("curation_status") or arts_m.get("curated_unit_metrics") or {})
            .get("relpath")
        )
        if cur_rel:
            cur_p = (root / str(cur_rel)).resolve()
            cand_note_files = [cur_p.parent / "curation_overrides.csv", cur_p]
            for cand_np in cand_note_files:
                if not cand_np.is_file():
                    continue
                try:
                    cur_df_m = read_table(cand_np)
                    if not cur_df_m.empty and "note" in cur_df_m.columns:
                        notes_s = cur_df_m["note"].fillna("").astype(str).str.strip().str.lower()
                        if notes_s.str.startswith("phy:").any():
                            used_phy_curation = True
                        if (~notes_s.str.startswith("phy:")).any():
                            used_html_curation = True
                        break
                except Exception:
                    pass
    if len(bp_cutoffs) == 1:
        lo_b, hi_b = next(iter(bp_cutoffs))
        bandpass_clause = f" ({lo_b:g}–{hi_b:g} Hz)"
    elif len(bp_cutoffs) > 1:
        bandpass_clause = " (" + ", ".join(f"{lo_b:g}–{hi_b:g} Hz" for lo_b, hi_b in sorted(bp_cutoffs)) + ")"
    else:
        bandpass_clause = ""
    filter_description = f"Bandpass filtering{bandpass_clause} was applied to the spike sorting input."
    if lock.get("sorter") == "kilosort4":
        filter_description = f"The separate waveform extraction branch used bandpass filtering{bandpass_clause}."
        if ks_pre_ref_cutoffs:
            cuts = ", ".join(f"{v:g}" for v in sorted(ks_pre_ref_cutoffs))
            filter_description += f" Before common median referencing, the sorting branch removed low frequencies (lower cutoff {cuts} Hz)."
    taper_label = (
        f"{next(iter(taper_vals)):g} ms"
        if len(taper_vals) == 1
        else ("/".join(f"{v:g}" for v in sorted(taper_vals)) + " ms" if taper_vals else "3 ms")
    )
    sorter_name_str = str(lock.get("sorter", "unknown"))
    sorter_extra_clause = (
        " (with internal Kilosort4 median re-referencing disabled)"
        if "kilosort" in sorter_name_str.lower()
        else ""
    )
    if used_phy_curation and used_html_curation:
        curation_iface = "Phy (`cluster_group.tsv` / `cluster_info.tsv`) and the offline `unit_review.html` / `cohort_unit_review.html` interface"
    elif used_phy_curation:
        curation_iface = "Phy (`cluster_group.tsv` / `cluster_info.tsv` imported via `ephys resume --phy-dir`)"
    else:
        curation_iface = "the offline review workflow (HTML export or completed CSV)"
    psd_fallback_note = (
        f" (observed methods: {', '.join(sorted(obs_psd_methods))})"
        if (obs_psd_methods and obs_psd_methods != {psd_method})
        else ""
    )

    # Scan completed recipe statistics tables for small-N permutation/rank-test power warnings
    # and for sub-animal exploratory statistics carrying pseudoreplication caution flags.
    power_warn_recipes: list[str] = []
    sub_animal_caution_sources: list[str] = []
    mua_fallback_recipes: list[str] = []
    _sub_entity_cols = {"unit_key", "unit_id", "channel_id", "channel_i", "channel_j", "recording_id"}
    _inf_p_cols = {"p_value", "pvalue", "fdr_q_value", "q_value", "p_adj", "padj"}
    scan_dirs: list[tuple[str, Path]] = [(f"recipes/{rn}", root / "recipes" / rn) for rn in recipe_names]
    for extra_root_name in ("downstream", "custom"):
        er = root / extra_root_name
        if er.is_dir():
            scan_dirs.append((extra_root_name, er))
            for sub_d in sorted(p for p in er.iterdir() if p.is_dir()):
                scan_dirs.append((f"{extra_root_name}/{sub_d.name}", sub_d))

    for label_dir, rdir in scan_dirs:
        if not rdir.is_dir():
            continue
        is_recipe_dir = label_dir.startswith("recipes/")
        rn = label_dir.split("/", 1)[1] if is_recipe_dir else label_dir
        if is_recipe_dir:
            rsum_p = rdir / "recipe_summary.json"
            if rsum_p.is_file():
                try:
                    rsum = json.loads(rsum_p.read_text(encoding="utf-8"))
                    if rsum.get("mua_fallback_recordings"):
                        mua_fallback_recipes.append(rn)
                except Exception:
                    pass
        for sp in sorted(list(rdir.glob("*.parquet")) + list(rdir.glob("*.csv"))):
            try:
                sdf = read_table(sp)
                if sdf.empty:
                    continue
                scols = set(sdf.columns)
                if (
                    is_recipe_dir
                    and sp.name.endswith(("_statistics.parquet", "_contrasts.parquet", "_paired.parquet"))
                    and "alpha_0p05_achievable" in scols
                    and rn not in power_warn_recipes
                ):
                    tested_mask = (
                        sdf["test_status"].fillna("").astype(str).str.strip().str.lower().str.startswith("tested")
                        if "test_status" in scols
                        else pd.Series(True, index=sdf.index)
                    )
                    if ((sdf["alpha_0p05_achievable"] == False) & tested_mask).any():  # noqa: E712
                        power_warn_recipes.append(rn)
                has_caution_col = "pseudoreplication_caution" in scols and sdf["pseudoreplication_caution"].fillna(False).astype(bool).any()
                has_sub_inf_cols = bool(_inf_p_cols & scols) and bool(_sub_entity_cols & scols)
                if has_caution_col or has_sub_inf_cols:
                    src_tag = f"{label_dir}/{sp.stem}"
                    if src_tag not in sub_animal_caution_sources:
                        sub_animal_caution_sources.append(src_tag)
            except Exception:
                pass
    power_warn_note = (
        f" Small-sample nonparametric power note: at least one tested contrast in {', '.join(power_warn_recipes)} "
        "had minimum achievable exact p-value > 0.05 (`alpha_0p05_achievable=False`); interpret effect sizes and confidence intervals alongside p-values."
        if power_warn_recipes
        else ""
    )
    mua_methods_note = (
        f" Channel-level MUA fallback (`--use-mua-fallback`) was invoked for zero-SUA recordings in: {', '.join(sorted(set(mua_fallback_recipes)))}; these rows are explicitly labeled `entity_type=channel_mua`."
        if mua_fallback_recipes
        else ""
    )
    phenotype_clause = (
        " Phenotype composition fractions preserved complete animal-by-cluster grids (including 0% entries) after excluding quality sentinels (`waveform_invalid`, `waveform_ambiguous`)."
        if "phenotype-compare" in recipe_names
        else ""
    )
    sub_animal_methods_note = (
        " Sub-animal exploratory inference caution (pseudoreplication risk): exploratory unit-, channel-, or recording-level statistical tables "
        f"({', '.join(sub_animal_caution_sources[:8])}) were retained with explicit caution metadata. Because multiple units/channels from the same "
        "animal are statistically non-independent, sub-animal p/q values should be interpreted cautiously as exploratory sensitivity analyses alongside primary animal-level statistics."
        if sub_animal_caution_sources
        else ""
    )

    evidence_table, evidence_note = _retention_evidence(root, recs, lock_ok)
    review_statement = (
        f"Manual review decisions recorded via {curation_iface} yielded {total_units} included candidates after scope selection "
        f"(reviewers {', '.join(reviewers) or 'recorded in curation_status.json'}). "
        "SHA-256 checksums in `bundle_lock.json` bind the reviewed inputs."
        if lock_ok else (
            "The current review lock has not been verified."
            + (f" Unverified review notes indicate use of {curation_iface}." if used_phy_curation else "")
        )
    )
    methods_text = f"""# Methods Draft (Auto-Populated by EphysFlow v{__version__})

## Electrophysiological Signal Processing and Spike Sorting
In-vivo extracellular recordings (n = {len(recs)} recordings; electrode topology: `{lock.get('electrode_type', 'unknown')}`; sorting mode: `{lock.get('sorting_mode', 'unknown')}`) were processed using **EphysFlow v{__version__}**. Channel health was assessed under QC profile `{qc_profile}` via DC-removed AC RMS, stationary MAD ratio screening, ADC stuck-sample/rail-clipping checks, finite-sample verification, and chunked band-aware artifact detection with closed-loop bad-channel demotion (artifact mask padding: {mask_pad_sec:g} s). Recordings were median-centered and masked artifact spans were silenced on the native continuous acquisition axis using smooth {taper_label} half-cosine tapers. {filter_description} {ref_clause} LFP spectra were estimated on clean spans via `{psd_method}`{psd_fallback_note} (spatial re-referencing: `{lfp_reref}`; mains notch mode: `{notch_mode}`). Spike sorting was performed with `{sorter_name_str}`{sorter_extra_clause}. Spikes falling within masked intervals or within the {guard_label} segment-boundary guard were excluded from both counts and exposure denominators.

## Mandatory Manual Single-Unit Curation
Automatic multi-metric screening (`strict_sua` / `usable_responsive`) served solely as candidate triage. {review_statement} {evidence_note}

## Statistical Inference
All downstream analyses consumed the hash-locked `CanonicalEphysBundle` through guardrailed `ephysflow.downstream` primitives. Firing rates used exact mask- and guard-corrected `valid_duration_s` denominators on complete zero-preserving rectangular unit-by-window grids. Primary confirmatory inference aggregates unit and channel metrics within each recording and then averages with equal recording weight within each biological replicate (`animal_id`; declared experimental design: `{lock.get('experimental_design', 'unknown')}`).{phenotype_clause} Underpowered cohorts (`N < minimum_n_for_test`) were reported descriptively with effect sizes only; multiplicity was controlled within coherent hypothesis families using Benjamini–Hochberg FDR (`fdr_q_value`). Completed standard downstream recipes: {', '.join(recipe_names) or 'none yet'}.{power_warn_note}{mua_methods_note}{sub_animal_methods_note}{relock_methods_note}{stale_methods_note}
"""
    methods_path = root / "methods_draft.md"
    methods_path.write_text(methods_text, encoding="utf-8")

    rec_badge = _badge("LOCKED", "ok") if lock_ok else (
        _badge("PENDING RE-LOCK", "warn") if lock_state == "pending_relock" else _badge("UNLOCKED", "muted")
    )
    count_display = str(total_units) if lock_ok else "Unverified"
    rec_rows = "".join(
        f"<tr><td><b>{escape(rid)}</b></td><td>{float(info.get('duration_s', 0))/60.0:.1f} min</td>"
        f"<td>{int(info.get('n_usable_channels', 0))}</td>"
        f"<td>{int(info.get('n_curated_sua_units', 0)) if lock_ok else 'Unverified'}</td>"
        f"<td>{rec_badge}</td></tr>"
        for rid, info in recs.items()
    )
    recipe_rows_list = [
        f"<tr><td><b>{escape(rn)}</b></td><td>{_badge('COMPLETED', 'ok')}</td><td>SHA-256 matches current bundle_lock.json</td></tr>"
        for rn in recipe_names
    ] + [
        f"<tr><td><b>{escape(sr['recipe'])}</b></td><td>{_badge('PENDING RE-RUN', 'warn')}</td><td>{escape(sr['reason'])}</td></tr>"
        for sr in stale_recipes
    ]
    stale_card_html = (
        f'  <div class="card"><div class="k">Stale Recipes Pending Re-Run</div><div class="v">{len(stale_recipes)}</div></div>\n'
        if stale_recipes
        else ""
    )

    sub_animal_banner_html = (
        '<div class="card" style="border-left:4px solid #d97706; background:#fffbeb; margin:14px 0;">'
        '<b>⚠ Sub-Animal Statistical Unit Caution (Pseudoreplication Risk)</b><br/>'
        f'Exploratory sub-animal (unit/channel/recording-level) inferential tables were detected: <code>{escape(", ".join(sub_animal_caution_sources[:10]))}</code>. '
        'Multiple units or channels recorded from the same animal are statistically non-independent. '
        'Interpret sub-animal p/q values cautiously as exploratory sensitivity analyses alongside primary animal-level statistics.'
        '</div>\n'
        if sub_animal_caution_sources
        else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>EphysFlow Study Summary Report</title><style>{_CSS}</style></head>
<body><div class="wrap">
<h1>EphysFlow Analysis Summary Report (v{escape(__version__)})</h1>
<div class="sub">Design: {escape(str(lock.get('experimental_design', '?')))} · Electrode: {escape(str(lock.get('electrode_type', '?')))} · Sorting Mode: {escape(str(lock.get('sorting_mode', '?')))} ({escape(str(lock.get('sorter', '?')))})</div>
{sub_animal_banner_html}<div class="cards">
  <div class="card"><div class="k">Locked Recordings</div><div class="v">{len(recs)}</div></div>
  <div class="card"><div class="k">Included candidates</div><div class="v">{count_display}</div></div>
  <div class="card"><div class="k">Completed Recipes</div><div class="v">{len(recipe_names)}</div></div>
{stale_card_html}  <div class="card"><div class="k">Bundle Status</div><div class="v">{'LOCKED' if lock_ok else ('PENDING RE-LOCK' if lock_state == 'pending_relock' else 'UNLOCKED')}</div></div>
</div>
<h2>1. Locked Cohort Overview (CanonicalEphysBundle)</h2>
<table><thead><tr><th>Recording ID</th><th>Duration</th><th>Usable Channels</th><th>Included candidates</th><th>SHA-256 Lock</th></tr></thead>
<tbody>{rec_rows or '<tr><td colspan="5">bundle_lock.json is not locked yet</td></tr>'}</tbody></table>
{evidence_table}
<div class="sub">{escape(evidence_note)}</div>
<h2>2. Standard Downstream Recipes</h2>
<table><thead><tr><th>Recipe</th><th>Freshness Status</th><th>Bundle Hash Verification</th></tr></thead>
<tbody>{"".join(recipe_rows_list) or '<tr><td colspan="3">No standard downstream recipes completed yet</td></tr>'}</tbody></table>
{figures_html}
<h2>3. Auto-Generated Methods Draft</h2>
<pre>{escape(methods_text)}</pre>
</div></body></html>
"""
    summary_path = root / "summary_report.html"
    summary_path.write_text(html, encoding="utf-8")
    return summary_path, methods_path
