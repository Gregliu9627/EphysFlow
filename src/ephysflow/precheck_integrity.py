"""Content checks for mutable precheck products, before any manual-review lock."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .paths import RecordingLayout
from .provenance import full_sha256, read_run_manifest

PRECHECK_SCHEMA = 2
_TABLES = {
    "qc": ("channel_qc", "lfp_channel_qc"),
    "artifacts": ("channel_qc_effective", "lfp_channel_qc_effective", "bad_intervals"),
    "drift_audit": ("recording_drift_audit",),
    "lfp": ("lfp_band_power", "lfp_aperiodic", "lfp_coupling", "lfp_epoch_band_power",
            "event_pre_onset_phases", "lfp_state_windows", "lfp_notch_sensitivity"),
}
_PRODUCTS = (
    "qc/qc_summary.json", "qc/lfp_qc_summary.json", "qc/line_noise_summary.json",
    "qc/lfp_line_noise_summary.json", "artifacts/artifact_scan_summary.json",
    "drift_audit/drift_audit_summary.json", "lfp/lfp_trace_1khz.npz",
    *(f"{folder}/{stem}.{ext}" for folder, stems in _TABLES.items() for stem in stems for ext in ("csv", "parquet")),
)


def snapshot_precheck(lay: RecordingLayout) -> dict[str, str]:
    root = lay.root
    return {rel: full_sha256(root / rel) for rel in _PRODUCTS if (root / rel).is_file()}


def precheck_products_valid(lay: RecordingLayout, extra: dict[str, Any], *, presence_only: bool = False) -> bool:
    """Presence-only mode is for an explicitly labelled status display. Reuse always hashes."""
    if extra.get("precheck_schema") != PRECHECK_SCHEMA:
        return False
    expected = extra.get("derived_outputs_sha256")
    if not isinstance(expected, dict):
        return False
    required = {"qc/qc_summary.json", "qc/line_noise_summary.json", "artifacts/artifact_scan_summary.json",
                "drift_audit/drift_audit_summary.json"}
    pairs = ["qc/channel_qc", "artifacts/channel_qc_effective", "artifacts/bad_intervals",
             "drift_audit/recording_drift_audit"]
    if extra.get("has_separate_lfp"):
        required.update(("qc/lfp_qc_summary.json", "qc/lfp_line_noise_summary.json"))
        pairs.extend(("qc/lfp_channel_qc", "artifacts/lfp_channel_qc_effective"))
    for flag, stem in (("has_lfp_band_power", "lfp_band_power"),
                       ("has_event_pre_onset_phases", "event_pre_onset_phases"),
                       ("has_epoch_band_power", "lfp_epoch_band_power")):
        if extra.get(flag):
            pairs.append(f"lfp/{stem}")
    if extra.get("lfp_persist_decimated_trace") and extra.get("n_lfp_ref_channels"):
        required.add("lfp/lfp_trace_1khz.npz")
    required.update(f"{stem}.{ext}" for stem in pairs for ext in ("csv", "parquet"))
    if not required.issubset(expected):
        return False
    try:
        if presence_only:
            return set(expected) == {rel for rel in _PRODUCTS if (lay.root / rel).is_file()}
        return expected == snapshot_precheck(lay)
    except OSError:
        return False


def require_precheck_products(root: Path, cohort: dict[str, Any]) -> None:
    """Validate the commitment to each per-recording manifest, then the actual files."""
    if "precheck_schema" not in cohort:
        # Legacy non-PLX projects can still be reviewed with their original provenance.
        if any(str(binding.get(key, "")).lower().endswith(".plx")
               for binding in (cohort.get("recording_source_bindings") or {}).values()
               for key in ("wbc_source_path", "lfp_source_path")):
            raise RuntimeError("Legacy PLX reader. Run `ephys precheck` and re-sort before review.")
        return
    manifests = cohort.get("precheck_manifests_sha256")
    if (cohort["precheck_schema"] != PRECHECK_SCHEMA or not isinstance(manifests, dict)
            or not manifests or set(manifests) != set(cohort.get("actual_stream_sampling_rates_hz") or {})):
        raise RuntimeError("Incomplete or obsolete QC inventory. Run `ephys precheck`.")
    for rid, digest in manifests.items():
        lay = RecordingLayout(root, rid)
        path = lay.qc / "precheck_recording_manifest.json"
        mf = read_run_manifest(path)
        if not mf or full_sha256(path) != digest or not precheck_products_valid(lay, mf.get("extra") or {}):
            raise RuntimeError(f"{rid}: missing or modified QC/LFP products. Run `ephys precheck`.")
