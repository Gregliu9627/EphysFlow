"""CanonicalEphysBundle: immutable, SHA-256-locked handoff from Upstream to Downstream.

Once upstream QC, drift audit, masked spike sorting, and mandatory human SUA
review finish, ``freeze_canonical_bundle`` verifies every contract and writes
``derivatives/bundle_lock.json``. Built-in recipes and bespoke AI playbooks
consume ONLY this locked bundle via ``load_canonical_bundle()``, running in
seconds on CPU without touching raw multi-GB recordings or sorting caches.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .. import __version__
from ..contracts import read_table, validate_analysis_contracts, write_table_pair
from ..intervals import domain_masks_for_recording, mask_times_to_intervals, subtract_intervals
from ..precheck_integrity import PRECHECK_SCHEMA, require_precheck_products
from ..lfp import (
    LFP_BAND_ALGORITHM_VERSION,
    LFP_BAND_INTEGRATION_ALGORITHM,
    causal_pre_onset_phase_from_1khz_trace as _lfp_causal_pre_onset_phase_1khz,
    compute_spike_field_ppc as _lfp_compute_spike_field_ppc,
    is_causal_1khz_pre_onset_clean as _lfp_is_causal_1khz_pre_onset_clean,
    pre_onset_phase as _lfp_pre_onset_phase,
)
from ..paths import (
    AUTOMATIC_METRICS_NAME,
    BUNDLE_LOCK_NAME as BUNDLE_LOCK_NAME,
    CURATED_METRICS_NAME as CURATED_METRICS_NAME,
    EFFECTIVE_CHANNEL_QC_NAME,
    RecordingLayout,
    bundle_lock_path,
)
from ..provenance import (
    canonical_json_sha256,
    full_sha256,
    input_fingerprint,
    pipeline_git_commit,
    read_run_manifest,
    stale_manifest_inputs,
)
from ..review import require_current_review


def _resolve_lfp_mask_constituents(
    ch: str,
    bad_df: pd.DataFrame | None,
    *,
    rereference_mode: str = "none",
    all_lfp_channels: Sequence[str] | None = None,
    geometry_df: pd.DataFrame | None = None,
    recording_id: str | None = None,
    regions_df: pd.DataFrame | None = None,
    lfp_source_domain: str = "WBC",
    allow_cross_region_reference: bool = False,
) -> list[str]:
    """Resolve unipolar constituent channel ID(s) for LFP mask queries across bipolar, 1D-Laplacian, CAR, and CMR."""
    ch_s = str(ch).strip()
    if not ch_s:
        return []
    reref_norm = str(rereference_mode or "none").strip().lower()
    if all_lfp_channels and reref_norm in {"car", "cmr", "local_laplacian_1d"}:
        from ..lfp import _plan_lfp_spatial_rereference

        _, _, const_map, _, _ = _plan_lfp_spatial_rereference(
            list(all_lfp_channels),
            mode=reref_norm,
            geometry_df=geometry_df,
            recording_id=recording_id,
            regions_df=regions_df,
            lfp_source_domain=lfp_source_domain,
            allow_cross_region_reference=allow_cross_region_reference,
        )
        if ch_s in const_map and const_map[ch_s]:
            return list(const_map[ch_s])
    known: set[str] = set()
    if bad_df is not None and not bad_df.empty and "channel_id" in bad_df.columns:
        known.update(str(x).strip() for x in bad_df["channel_id"].dropna().tolist() if str(x).strip())
    if geometry_df is not None and not geometry_df.empty and "channel_id" in geometry_df.columns:
        if "recording_id" in geometry_df.columns and recording_id is not None:
            gr = geometry_df["recording_id"].astype(object).where(geometry_df["recording_id"].notna(), "").astype(str).str.strip()
            g_sub = geometry_df.loc[gr.isin({"", str(recording_id).strip()})]
        else:
            g_sub = geometry_df
        known.update(str(x).strip() for x in g_sub["channel_id"].dropna().tolist() if str(x).strip())
    if "-" not in ch_s or ch_s in known:
        return [ch_s]
    # Prefer exact split where BOTH sides are known unipolar contacts (handles hyphenated names like A-000-A-001!)
    for idx, c in enumerate(ch_s):
        if c == "-":
            left = ch_s[:idx].strip()
            right = ch_s[idx + 1 :].strip()
            if left and right and (left in known and right in known):
                return [left, right]
    for idx, c in enumerate(ch_s):
        if c == "-":
            left = ch_s[:idx].strip()
            right = ch_s[idx + 1 :].strip()
            if left and right and (left in known or right in known):
                return [left, right]
    parts = [p.strip() for p in ch_s.split("-") if p.strip()]
    return parts or [ch_s]


def compute_effective_qc_drift_lfp_sha256(pipeline_cfg: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 of effective QC + drift_audit + LFP config after default inheritance."""
    filt_cfg = pipeline_cfg.get("filtering") or {}
    filt_spike_low = float(filt_cfg.get("spike_low_hz", 300.0))
    from ..neuropixels_qc import effective_qc
    eff_qc = effective_qc(pipeline_cfg)
    if eff_qc.get("spike_low_hz") is None:
        eff_qc["spike_low_hz"] = filt_spike_low
    eff_drift = dict(pipeline_cfg.get("drift_audit") or {})
    if eff_drift.get("spike_low_hz") is None:
        eff_drift["spike_low_hz"] = filt_spike_low
    if eff_drift.get("mask_padding_sec") is None:
        eff_drift["mask_padding_sec"] = float(eff_qc.get("mask_padding_sec", 0.5))
    return canonical_json_sha256(
        {"qc": eff_qc, "drift_audit": eff_drift, "lfp": dict(pipeline_cfg.get("lfp") or {})}
    )


def compute_precheck_source_bindings(
    rec_df: pd.DataFrame,
    *,
    actual_stream_rates: dict[str, dict[str, float]] | None = None,
    base_dir: Path | None = None,
) -> tuple[list[Path], dict[str, dict[str, Any]]]:
    """Return `(unique_resolved_source_paths, per_recording_wbc_and_lfp_source_bindings)`.

    Binds BOTH raw WBC AND independent LFP source files + stream parameters into
    `qc_precheck_manifest.json` so replacing an LFP (or WBC) file in-place cannot bypass `ephys precheck`.
    For independent LFP streams (e.g. separate EDF files with header sampling rates), NEVER falls back
    to WBC's `sampling_rate_hz`; records the actual opened LFP sampling rate when supplied.
    """
    seen_paths: dict[str, Path] = {}
    bindings: dict[str, dict[str, Any]] = {}
    if rec_df is None or rec_df.empty:
        return [], bindings
    rates_map = dict(actual_stream_rates or {})

    def _val(row: dict[str, Any], *keys: str) -> str:
        for k in keys:
            v = row.get(k)
            if v is not None and not (isinstance(v, float) and np.isnan(v)) and not pd.isna(v):
                s = str(v).strip()
                if s:
                    return s
        return ""

    def _num(s: str) -> str:
        if not s:
            return ""
        try:
            f = float(s)
            if np.isfinite(f):
                return f"{f:.6f}"
        except ValueError:
            pass
        return s

    def _sid(s: str) -> str:
        if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
            return s[:-2]
        return s

    def _resolve_src(raw_p: str) -> Path | None:
        if not raw_p:
            return None
        p = Path(raw_p).expanduser()
        if not p.is_absolute() and base_dir is not None:
            return (Path(base_dir).expanduser().resolve() / p).resolve()
        return p.resolve()

    for row in rec_df.to_dict(orient="records"):
        rid = str(row.get("recording_id", "")).strip()
        rec_rates = rates_map.get(rid) or {}
        wbc_raw = _val(row, "wbc_file_path", "file_path")
        wbc_p = _resolve_src(wbc_raw)
        if wbc_p is not None and wbc_p.exists():
            seen_paths[str(wbc_p)] = wbc_p

        has_sep_lfp = any(_val(row, c) != "" for c in ("lfp_file_path", "lfp_stream_id", "lfp_stream_name"))
        lfp_raw = (_val(row, "lfp_file_path") or wbc_raw) if has_sep_lfp else wbc_raw
        lfp_p = _resolve_src(lfp_raw)
        if lfp_p is not None and lfp_p.exists():
            seen_paths[str(lfp_p)] = lfp_p

        wbc_fs_str = _num(_val(row, "wbc_sampling_rate_hz", "sampling_rate_hz"))
        if not wbc_fs_str and rec_rates.get("wbc_sampling_rate_hz") is not None:
            wbc_fs_str = _num(str(rec_rates["wbc_sampling_rate_hz"]))

        if has_sep_lfp:
            lfp_fs_str = _num(_val(row, "lfp_sampling_rate_hz"))
            if not lfp_fs_str and rec_rates.get("lfp_sampling_rate_hz") is not None:
                lfp_fs_str = _num(str(rec_rates["lfp_sampling_rate_hz"]))
            lfp_spec = {
                "file_format": _val(row, "lfp_file_format").lower(),
                "sampling_rate_hz": lfp_fs_str,
                "dtype": _val(row, "lfp_dtype"),
                "num_channels": _num(_val(row, "lfp_num_channels", "lfp_n_channels")),
                "channel_ids": _val(row, "lfp_channel_ids"),
                "stream_id": _sid(_val(row, "lfp_stream_id")),
                "stream_name": _val(row, "lfp_stream_name"),
                "gain_to_uV": _num(_val(row, "lfp_gain_to_uV")),
                "lfp_input_reference": _val(row, "lfp_input_reference").lower() or "unknown",
            }
        else:
            lfp_spec = {
                "file_format": _val(row, "lfp_file_format", "file_format").lower(),
                "sampling_rate_hz": _num(_val(row, "lfp_sampling_rate_hz", "sampling_rate_hz")) or wbc_fs_str,
                "dtype": _val(row, "lfp_dtype", "dtype"),
                "num_channels": _num(_val(row, "lfp_num_channels", "lfp_n_channels", "num_channels", "n_channels")),
                "channel_ids": _val(row, "lfp_channel_ids", "channel_ids"),
                "stream_id": _sid(_val(row, "lfp_stream_id", "stream_id")),
                "stream_name": _val(row, "lfp_stream_name", "stream_name"),
                "gain_to_uV": _num(_val(row, "lfp_gain_to_uV", "gain_to_uV")),
                "lfp_input_reference": _val(row, "lfp_input_reference").lower() or "unknown",
            }

        bindings[rid] = {
            "wbc_source_path": str(wbc_p) if wbc_p is not None else "",
            "wbc_source_fingerprint": input_fingerprint(wbc_p) if wbc_p is not None else {"kind": "unspecified"},
            "wbc_stream_spec": {
                "file_format": _val(row, "wbc_file_format", "file_format").lower(),
                "sampling_rate_hz": wbc_fs_str,
                "dtype": _val(row, "wbc_dtype", "dtype"),
                "num_channels": _num(_val(row, "wbc_num_channels", "wbc_n_channels", "num_channels", "n_channels")),
                "channel_ids": _val(row, "wbc_channel_ids", "channel_ids"),
                "stream_id": _sid(_val(row, "wbc_stream_id", "stream_id")),
                "stream_name": _val(row, "wbc_stream_name", "stream_name"),
                "gain_to_uV": _num(_val(row, "wbc_gain_to_uV", "gain_to_uV")),
                "wb_input_reference": _val(row, "wb_input_reference").lower() or "unknown",
            },
            "has_separate_lfp": bool(has_sep_lfp),
            "lfp_source_path": str(lfp_p) if lfp_p is not None else "",
            "lfp_source_fingerprint": input_fingerprint(lfp_p) if lfp_p is not None else {"kind": "unspecified"},
            "lfp_stream_spec": lfp_spec,
        }
    return list(seen_paths.values()), bindings


def _record_file(root: Path, path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    rel = resolved.relative_to(root.resolve())
    return {
        "relpath": rel.as_posix(),
        "kind": "file",
        "size_bytes": int(resolved.stat().st_size),
        "sha256": full_sha256(resolved),
    }


def _validate_unit_spikes_integrity(
    recording_id: str,
    cur_units_df: pd.DataFrame,
    spikes_df: pd.DataFrame,
    *,
    duration_s: float,
    clean_interval_map: pd.DataFrame | None = None,
) -> None:
    """Enforce spike-table integrity: finite timestamps, within [0, duration_s], inside clean spans, exact counts."""
    if spikes_df is not None and not spikes_df.empty and "time_s" in spikes_df.columns:
        t_all = pd.to_numeric(spikes_df["time_s"], errors="coerce").to_numpy(float)
        if not np.all(np.isfinite(t_all)):
            raise RuntimeError(f"Non-finite spike timestamp(s) found in {recording_id!r}.")
        if duration_s > 0.0:
            if np.any(t_all < -1e-6) or np.any(t_all > float(duration_s) + 1e-6):
                raise RuntimeError(
                    f"Out-of-bounds spike timestamp(s) in {recording_id!r}: "
                    f"observed range [{float(np.min(t_all)):.4f}, {float(np.max(t_all)):.4f}] s "
                    f"exceeds recording bounds [0.0, {float(duration_s):.4f}] s."
                )

    if cur_units_df is None or cur_units_df.empty:
        return

    spans_by_mk: dict[str, list[tuple[float, float]]] = {}
    if (
        clean_interval_map is not None
        and not clean_interval_map.empty
        and {"mask_key", "analysis_start_s", "analysis_stop_s"} <= set(clean_interval_map.columns)
    ):
        for mk, grp in clean_interval_map.groupby("mask_key", sort=False):
            spans_by_mk[str(mk)] = [
                (float(a) - 1e-4, float(b) + 1e-4)
                for a, b in zip(
                    pd.to_numeric(grp["analysis_start_s"], errors="coerce").to_numpy(float),
                    pd.to_numeric(grp["analysis_stop_s"], errors="coerce").to_numpy(float),
                )
                if np.isfinite(a) and np.isfinite(b) and b > a
            ]

    by_unit: dict[str, np.ndarray] = {}
    if spikes_df is not None and not spikes_df.empty and {"unit_key", "time_s"} <= set(spikes_df.columns):
        for uk, grp in spikes_df.groupby(spikes_df["unit_key"].astype(str), sort=False):
            by_unit[str(uk)] = pd.to_numeric(grp["time_s"], errors="coerce").to_numpy(float)

    for row_u in cur_units_df.itertuples(index=False):
        uk = str(row_u.unit_key)
        ts = by_unit.get(uk, np.empty(0, dtype=float))
        if hasattr(row_u, "num_spikes"):
            exp_n = int(row_u.num_spikes)
            if ts.size != exp_n:
                raise RuntimeError(
                    f"Spike count integrity violation for {recording_id}/{uk}: curated_units reports {exp_n} spikes, "
                    f"but spike table has {ts.size}."
                )
        mk = str(getattr(row_u, "mask_key", "") or "")
        if ts.size and mk and mk in spans_by_mk:
            inside = mask_times_to_intervals(ts, spans_by_mk[mk])
            if not np.all(inside):
                n_out = int(np.count_nonzero(~inside))
                raise RuntimeError(
                    f"Spike clean-span integrity violation for {recording_id}/{uk}: "
                    f"{n_out}/{ts.size} spike timestamp(s) fall outside valid clean_interval_map spans for mask_key={mk!r}."
                )


def _validate_clean_interval_map_integrity(
    recording_id: str,
    cur_units_df: pd.DataFrame,
    clean_interval_map: pd.DataFrame | None,
) -> None:
    """Fail closed if clean_interval_map.parquet is missing or lacks any curated unit's mask_key."""
    if clean_interval_map is None:
        raise FileNotFoundError(
            f"Missing required clean_interval_map.parquet for recording {recording_id!r}; "
            "refusing to lock or load bundle without exact sorting exposure intervals."
        )
    req_cols = {"mask_key", "analysis_start_s", "analysis_stop_s"}
    if not clean_interval_map.empty and not req_cols <= set(clean_interval_map.columns):
        raise RuntimeError(
            f"clean_interval_map.parquet for {recording_id!r} lacks required columns {sorted(req_cols)}."
        )
    if cur_units_df is None or cur_units_df.empty:
        return
    if clean_interval_map.empty:
        raise RuntimeError(
            f"Recording {recording_id!r} has {len(cur_units_df)} curated unit(s), "
            "but clean_interval_map.parquet is empty."
        )
    if "mask_key" not in cur_units_df.columns:
        raise RuntimeError(f"curated_units for {recording_id!r} lacks 'mask_key' column.")

    valid_spans_by_mk: dict[str, int] = {}
    for mk, grp in clean_interval_map.groupby(clean_interval_map["mask_key"].astype(str), sort=False):
        a = pd.to_numeric(grp["analysis_start_s"], errors="coerce").to_numpy(float)
        b = pd.to_numeric(grp["analysis_stop_s"], errors="coerce").to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b) & (b > a) & (a >= -1e-6)
        if not np.all(ok):
            raise RuntimeError(f"Invalid interval bounds in clean_interval_map for {recording_id!r} mask_key={mk!r}.")
        valid_spans_by_mk[str(mk)] = int(len(grp))

    missing_mks = sorted(
        {
            str(mk).strip()
            for mk in cur_units_df["mask_key"].tolist()
            if not str(mk).strip() or str(mk).strip() not in valid_spans_by_mk
        }
    )
    if missing_mks:
        raise RuntimeError(
            f"clean_interval_map for {recording_id!r} is missing exposure intervals for curated unit mask_key(s): {missing_mks}."
        )


def _validate_phase_table_matches_events(
    recording_id: str,
    phase_df: pd.DataFrame | None,
    events_df: pd.DataFrame,
    *,
    require_when_events_exist: bool = False,
) -> None:
    """Fail closed if event_pre_onset_phases disagrees with current events.csv in ID, event_name, or event_time_s."""
    has_events = (
        events_df is not None
        and not events_df.empty
        and "recording_id" in events_df.columns
    )
    rec_ev = (
        events_df.loc[events_df["recording_id"].astype(str) == str(recording_id)]
        if has_events
        else pd.DataFrame()
    )

    if rec_ev.empty:
        if phase_df is not None and not phase_df.empty:
            raise RuntimeError(
                f"Stale event_pre_onset_phases found for {recording_id!r} ({len(phase_df)} rows) "
                "even though current events.csv has 0 events for this recording. Re-run `ephys precheck`."
            )
        return

    if phase_df is None or phase_df.empty:
        if require_when_events_exist:
            raise RuntimeError(
                f"Missing event_pre_onset_phases for {recording_id!r} despite {len(rec_ev)} declared event(s) in events.csv. "
                "Re-run `ephys precheck` so pre-onset phases match current events."
            )
        return

    exp_by_id: dict[str, tuple[str, float]] = {}
    for er in rec_ev.itertuples(index=False):
        eid = str(er.event_id).strip()
        ename = str(getattr(er, "event_name", "")).strip()
        etime = float(er.event_time_s)
        exp_by_id[eid] = (ename, etime)

    if not {"event_id", "event_time_s"} <= set(phase_df.columns):
        raise RuntimeError(f"event_pre_onset_phases for {recording_id!r} lacks required columns ('event_id', 'event_time_s').")

    obs_ids = set(phase_df["event_id"].astype(str).str.strip())
    exp_ids = set(exp_by_id.keys())
    if obs_ids != exp_ids:
        extra_ids = sorted(obs_ids - exp_ids)
        miss_ids = sorted(exp_ids - obs_ids)
        raise RuntimeError(
            f"event_pre_onset_phases event_id mismatch for {recording_id!r}: "
            f"extra={extra_ids[:6]}, missing={miss_ids[:6]}. Re-run `ephys precheck`."
        )

    for pr in phase_df.itertuples(index=False):
        eid = str(pr.event_id).strip()
        exp_name, exp_time = exp_by_id[eid]
        obs_time = float(pr.event_time_s)
        if not np.isfinite(obs_time) or not np.isclose(obs_time, exp_time, rtol=0.0, atol=1e-6):
            raise RuntimeError(
                f"Stale event_pre_onset_phases timestamp for {recording_id}/{eid}: "
                f"phase table has event_time_s={obs_time:.6f}s, but events.csv has {exp_time:.6f}s. "
                "Re-run `ephys precheck`."
            )
        if hasattr(pr, "event_name"):
            obs_name = str(pr.event_name).strip()
            if obs_name != exp_name:
                raise RuntimeError(
                    f"Stale event_pre_onset_phases event_name for {recording_id}/{eid}: "
                    f"phase table has {obs_name!r}, but events.csv has {exp_name!r}. Re-run `ephys precheck`."
                )


def _verify_file(root: Path, entry: dict[str, Any], label: str) -> None:
    target = (root / str(entry["relpath"])).resolve()
    if not target.is_file():
        raise RuntimeError(f"CanonicalEphysBundle integrity failure: missing {label} at {target}")
    actual = full_sha256(target)
    if actual != entry["sha256"]:
        raise RuntimeError(
            f"CanonicalEphysBundle SHA-256 mismatch for {label} ({target}): "
            f"expected {entry['sha256'][:16]}..., got {actual[:16]}..."
        )


class CanonicalEphysBundle:
    """Read-only, SHA-256-verified interface to frozen upstream in-vivo ephys products."""

    def __init__(
        self,
        derivatives: Path,
        lock_payload: dict[str, Any],
        *,
        lock_fingerprint: dict[str, Any] | None = None,
    ) -> None:
        self.derivatives = Path(derivatives).resolve()
        self.lock_path: Path = bundle_lock_path(self.derivatives).resolve()
        self.lock_fingerprint: dict[str, Any] = (
            dict(lock_fingerprint)
            if lock_fingerprint is not None
            else input_fingerprint(self.lock_path)
        )
        self.lock_sha256: str = str(self.lock_fingerprint.get("sha256", ""))
        self.pinned_input_fingerprints: dict[str, dict[str, Any]] = {
            str(self.lock_path): dict(self.lock_fingerprint)
        }
        self.lock_payload = lock_payload
        self.experimental_design: str = str(lock_payload["experimental_design"])
        self.electrode_type: str = str(lock_payload["electrode_type"])
        self.sorting_mode: str = str(lock_payload["sorting_mode"])
        self.sorter: str = str(lock_payload["sorter"])
        self.lfp_band_algorithm_version: str = str(
            lock_payload.get("lfp_band_algorithm_version", "2.0.0-legacy")
        )
        self.lfp_band_integration_algorithm: str = str(
            lock_payload.get("lfp_band_integration_algorithm", "legacy_half_open_trapezoid")
        )

        meta = lock_payload["metadata"]
        self.tetrode_groups: dict[str, list[str]] = {}
        if "hardware_topology" in meta and (self.electrode_type == "tetrode" or self.sorting_mode == "tetrode"):
            topology = self.derivatives / meta["hardware_topology"]["relpath"]
            self.tetrode_groups = json.loads(topology.read_text(encoding="utf-8")).get("tetrode_groups") or {}
        self.recordings: pd.DataFrame = read_table(self.derivatives / meta["recordings"]["relpath"])
        self.events: pd.DataFrame = (
            read_table(self.derivatives / meta["events"]["relpath"])
            if "events" in meta
            else pd.DataFrame(columns=["recording_id", "event_id", "event_name", "event_time_s"])
        )
        self.epochs: pd.DataFrame = (
            read_table(self.derivatives / meta["epochs"]["relpath"])
            if "epochs" in meta
            else pd.DataFrame(columns=["recording_id", "epoch_id", "phase", "start_s", "stop_s"])
        )
        self.regions: pd.DataFrame = (
            read_table(self.derivatives / meta["regions"]["relpath"])
            if "regions" in meta
            else pd.DataFrame(columns=["recording_id", "stream_id", "channel_id", "region"])
        )
        self.geometry: pd.DataFrame = (
            read_table(self.derivatives / meta["geometry"]["relpath"])
            if "geometry" in meta
            else pd.DataFrame(columns=["channel_id", "x_um", "y_um"])
        )
        self._table_cache: dict[tuple[str, str], pd.DataFrame] = {}
        self._entries: dict[str, dict[str, Any]] = {
            str(rid): dict(info) for rid, info in lock_payload["recordings"].items()
        }

    @property
    def recording_ids(self) -> list[str]:
        return list(self._entries.keys())

    def entry(self, recording_id: str) -> dict[str, Any]:
        key = str(recording_id)
        if key not in self._entries:
            raise KeyError(f"Recording {recording_id!r} not in bundle_lock.json (available: {self.recording_ids})")
        return self._entries[key]

    def _artifact_path(self, recording_id: str, key: str) -> Path | None:
        rec = self.entry(recording_id).get("artifacts", {}).get(key)
        if not rec:
            return None
        return self.derivatives / str(rec["relpath"])

    def recording_duration_s(self, recording_id: str) -> float:
        return float(self.entry(recording_id)["duration_s"])

    def stream_coverage_s(self, recording_id: str, *, domain: str = "WBC") -> tuple[float, float]:
        """Return physical `[start_s, stop_s)` coverage of the requested stream domain (`WBC`, `LFP`, or `JOINT`)."""
        ent = self.entry(recording_id)
        wbc_dur = float(ent["duration_s"])
        dom = str(domain or "WBC").strip().upper()
        if dom == "WBC":
            return (0.0, wbc_dur)
        lfp_s = float(ent.get("lfp_start_time_s", 0.0))
        lfp_e = float(ent.get("lfp_stop_time_s", wbc_dur))
        if not np.isfinite(lfp_s):
            lfp_s = 0.0
        if not np.isfinite(lfp_e):
            lfp_e = wbc_dur
        if dom == "LFP":
            return (lfp_s, lfp_e)
        # JOINT requires simultaneous WBC [0, wbc_dur) and LFP [lfp_s, lfp_e) coverage
        lo = max(0.0, lfp_s)
        hi = min(wbc_dur, lfp_e)
        return (lo, hi) if hi > lo else (lo, lo)

    def _read_cached_table(self, recording_id: str, key: str) -> pd.DataFrame | None:
        ck = (str(recording_id), str(key))
        cached = self._table_cache.get(ck)
        if cached is not None:
            return cached.copy()
        p = self._artifact_path(recording_id, key)
        if p is None or not p.is_file():
            return None
        df = read_table(p)
        self._table_cache[ck] = df
        return df.copy()

    def channel_qc(self, recording_id: str) -> pd.DataFrame:
        df = self._read_cached_table(recording_id, "channel_qc")
        if df is None:
            raise FileNotFoundError(f"Missing channel_qc for {recording_id!r}")
        return df

    def bad_intervals(self, recording_id: str) -> pd.DataFrame:
        df = self._read_cached_table(recording_id, "bad_intervals")
        if df is None:
            raise FileNotFoundError(f"Missing bad_intervals for {recording_id!r}; refusing to assume zero artifacts.")
        return df

    def pair_review(self, recording_id: str) -> dict | None:
        """Only expose the record pinned in this lock, never an unsigned neighbouring file."""
        path = self._artifact_path(recording_id, "pair_review")
        pin = self.entry(recording_id).get("pair_review_sha256")
        if path is None and pin is None:
            return None
        if path is None or not path.is_file() or full_sha256(path) != pin:
            raise ValueError(f"Missing or changed pair review for {recording_id!r}")
        return json.loads(path.read_text(encoding="utf-8"))

    def clean_interval_map(self, recording_id: str) -> pd.DataFrame:
        df = self._read_cached_table(recording_id, "clean_interval_map")
        if df is None:
            return pd.DataFrame(
                columns=["recording_id", "mask_key", "mask_channels", "analysis_start_s", "analysis_stop_s"]
            )
        return df

    def curated_units(self, recording_id: str) -> pd.DataFrame:
        df = self._read_cached_table(recording_id, "curated_units")
        if df is None:
            raise FileNotFoundError(f"Missing curated_units for {recording_id!r}")
        if not df.empty:
            df["unit_key"] = df["unit_key"].astype(str)
            df["unit_id"] = df["unit_id"].astype(str)
        return df

    def unit_spike_trains(self, recording_id: str) -> dict[str, np.ndarray]:
        """Return clean spike timestamps (seconds) keyed by `unit_key`, preserving 0-spike curated units."""
        units = self.curated_units(recording_id)
        roster = units["unit_key"].astype(str).tolist() if not units.empty else []
        trains: dict[str, np.ndarray] = {uk: np.empty(0, dtype=float) for uk in roster}
        if not roster:
            return trains
        sp_path = self._artifact_path(recording_id, "sorted_unit_spikes")
        if sp_path is None or not sp_path.is_file():
            raise FileNotFoundError(f"Missing sorted_unit_spikes for {recording_id!r}")
        sp = read_table(sp_path)
        if not sp.empty:
            sp["unit_key"] = sp["unit_key"].astype(str)
            sp = sp.loc[sp["unit_key"].isin(set(roster))]
            for uk, grp in sp.groupby("unit_key", sort=False):
                trains[str(uk)] = np.sort(pd.to_numeric(grp["time_s"], errors="coerce").dropna().to_numpy(float))
        return trains

    def waveform_templates(self, recording_id: str) -> pd.DataFrame:
        p = self._artifact_path(recording_id, "waveform_templates")
        if p is None or not p.is_file():
            return pd.DataFrame()
        return read_table(p)

    def _spectrum_table(self, recording_id: str, key: str) -> pd.DataFrame | None:
        """Disambiguate older FFT-bin labels without rewriting locked data or extrapolating power."""
        p = self._artifact_path(recording_id, key)
        if p is None or not p.is_file():
            return None
        table = read_table(p)
        if "nyquist_hz" not in table or "spectrum_max_hz" in table or table.empty:
            return table
        # Earlier tables stored the last frequency bin in nyquist_hz. Only use
        # the actual decimated sampling rate, never the nominal/raw stream rate.
        trace = self._artifact_path(recording_id, "lfp_trace_1khz")
        if trace is None or not trace.is_file():
            return table
        with np.load(trace, allow_pickle=False) as npz:
            if "fs_hz" not in npz:
                return table
            fs = float(np.asarray(npz["fs_hz"]).reshape(-1)[0])
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError(f"Invalid locked LFP sampling rate for {recording_id}")
        table["spectrum_max_hz"] = table["nyquist_hz"]
        table["nyquist_hz"] = fs / 2.0
        return table

    def lfp_band_power(self, recording_id: str) -> pd.DataFrame | None:
        return self._spectrum_table(recording_id, "lfp_band_power")

    def lfp_notch_sensitivity(self, recording_id: str) -> pd.DataFrame | None:
        """Read matched on/off power estimates from the frozen QC products."""
        p = self._artifact_path(recording_id, "lfp_notch_sensitivity")
        return read_table(p) if (p is not None and p.is_file()) else None

    def lfp_aperiodic(self, recording_id: str) -> pd.DataFrame | None:
        return self._spectrum_table(recording_id, "lfp_aperiodic")

    def lfp_coupling(self, recording_id: str) -> pd.DataFrame | None:
        p = self._artifact_path(recording_id, "lfp_coupling")
        return read_table(p) if (p is not None and p.is_file()) else None

    def event_pre_onset_phases(self, recording_id: str) -> pd.DataFrame | None:
        p = self._artifact_path(recording_id, "event_pre_onset_phases")
        return read_table(p) if (p is not None and p.is_file()) else None

    def lfp_traces(self, recording_id: str) -> dict[str, Any] | None:
        """Load locked decimated (~1 kHz) LFP traces (`lfp_trace_1khz.npz`) when persisted by `ephys precheck`."""
        from collections import OrderedDict

        rid_k = str(recording_id)
        cache = getattr(self, "_lfp_traces_cache", None)
        if isinstance(cache, OrderedDict) and rid_k in cache:
            cache.move_to_end(rid_k)
            return dict(cache[rid_k])
        p = self._artifact_path(recording_id, "lfp_trace_1khz")
        if p is None or not p.is_file():
            return None
        with np.load(p, allow_pickle=False) as npz:
            traces = np.asarray(npz["traces_uV"], dtype=np.float32)
            fs_hz = float(np.asarray(npz["fs_hz"]).reshape(-1)[0])
            ch_ids = [str(c) for c in np.asarray(npz["channel_ids"]).tolist()]
            t0 = float(np.asarray(npz["start_time_s"]).reshape(-1)[0]) if "start_time_s" in npz else 0.0
            reref = (
                str(np.asarray(npz["rereference_mode"]).reshape(-1)[0])
                if "rereference_mode" in npz
                else str(self.lock_payload.get("lfp_rereference_mode", "none"))
            )
            allow_cr = (
                bool(np.asarray(npz["allow_cross_region_reference"]).reshape(-1)[0])
                if "allow_cross_region_reference" in npz
                else bool(self.lock_payload.get("allow_cross_region_reference", False))
            )
            out: dict[str, Any] = {
                "traces_uV": traces,
                "fs_hz": fs_hz,
                "channel_ids": ch_ids,
                "start_time_s": t0,
                "rereference_mode": reref,
                "allow_cross_region_reference": allow_cr,
            }
            if "causal_traces_uV" in npz:
                out["causal_traces_uV"] = np.asarray(npz["causal_traces_uV"], dtype=np.float32)
                out["causal_fs_hz"] = float(np.asarray(npz["causal_fs_hz"]).reshape(-1)[0]) if "causal_fs_hz" in npz else fs_hz
                out["raw_fs_hz"] = float(np.asarray(npz["raw_fs_hz"]).reshape(-1)[0]) if "raw_fs_hz" in npz else fs_hz
                out["decimation_step"] = int(np.asarray(npz["decimation_step"]).reshape(-1)[0]) if "decimation_step" in npz else 1
                out["causal_aa_delay_samples"] = int(np.asarray(npz["causal_aa_delay_samples"]).reshape(-1)[0]) if "causal_aa_delay_samples" in npz else 0
                out["notch_mode"] = str(np.asarray(npz["notch_mode"]).reshape(-1)[0]) if "notch_mode" in npz else "off"
                out["fixed_notches_hz"] = [float(x) for x in np.asarray(npz["fixed_notches_hz"]).reshape(-1).tolist()] if "fixed_notches_hz" in npz else []
                out["auto_notch_candidates_hz"] = [float(x) for x in np.asarray(npz["auto_notch_candidates_hz"]).reshape(-1).tolist()] if "auto_notch_candidates_hz" in npz else []
                if "causal_nonfinite_mask" in npz:
                    out["causal_nonfinite_mask"] = np.asarray(npz["causal_nonfinite_mask"], dtype=bool)
        for v_arr in out.values():
            if isinstance(v_arr, np.ndarray):
                v_arr.setflags(write=False)
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict()
            self._lfp_traces_cache = cache
        cache[rid_k] = out
        cache.move_to_end(rid_k)
        while len(cache) > 2:
            cache.popitem(last=False)
        return dict(out)

    def lfp_epoch_band_power(self, recording_id: str) -> pd.DataFrame | None:
        return self._spectrum_table(recording_id, "lfp_epoch_band_power")

    def lfp_state_windows(self, recording_id: str) -> pd.DataFrame | None:
        p = self._artifact_path(recording_id, "lfp_state_windows")
        return read_table(p) if (p is not None and p.is_file()) else None

    def spike_field_ppc(self, recording_id: str) -> pd.DataFrame | None:
        p = self._artifact_path(recording_id, "spike_field_ppc")
        return read_table(p) if (p is not None and p.is_file()) else None

    def channel_mua_summary(self, recording_id: str) -> pd.DataFrame | None:
        p = self._artifact_path(recording_id, "channel_mua_summary")
        return read_table(p) if (p is not None and p.is_file()) else None

    def channel_mua_spike_trains(self, recording_id: str) -> dict[str, np.ndarray]:
        """Return optional channel-level MUA threshold-crossing spike trains keyed by `channel_id`."""
        summary = self.channel_mua_summary(recording_id)
        roster = summary["channel_id"].astype(str).tolist() if (summary is not None and not summary.empty and "channel_id" in summary.columns) else []
        trains: dict[str, np.ndarray] = {cid: np.empty(0, dtype=float) for cid in roster}
        sp_p = self._artifact_path(recording_id, "channel_mua_spikes")
        if sp_p is None or not sp_p.is_file():
            return trains
        sp = read_table(sp_p)
        if not sp.empty and {"channel_id", "time_s"} <= set(sp.columns):
            sp["channel_id"] = sp["channel_id"].astype(str)
            for cid, grp in sp.groupby("channel_id", sort=False):
                if not roster or str(cid) in trains:
                    trains[str(cid)] = np.sort(pd.to_numeric(grp["time_s"], errors="coerce").dropna().to_numpy(float))
        return trains

    def compute_event_pre_onset_phases(
        self,
        recording_id: str,
        *,
        band_hz: tuple[float, float] = (6.0, 10.0),
        event_name: str | None = None,
        filter_cycles: float = 3.0,
    ) -> pd.DataFrame:
        """Zero-Fork on-demand strictly causal pre-onset phase on any custom band using locked `lfp_trace_1khz.npz`."""
        rid = str(recording_id)
        lfp_obj = self.lfp_traces(rid)
        if lfp_obj is None:
            raise FileNotFoundError(
                f"Locked decimated LFP trace ('lfp_trace_1khz.npz') is absent for recording {rid!r}. "
                "Re-run `ephys precheck` with `lfp.persist_decimated_trace: true` and `ephys resume`."
            )
        lo_hz, hi_hz = float(band_hz[0]), float(band_hz[1])
        if not (np.isfinite(lo_hz) and np.isfinite(hi_hz) and 0.0 < lo_hz < hi_hz):
            raise ValueError(f"Invalid custom phase band_hz={band_hz!r}; expected finite 0 < lo < hi.")

        cols = [
            "recording_id", "event_id", "event_name", "event_time_s", "channel_id",
            "phase_band_lo_hz", "phase_band_hi_hz", "band_lo_hz", "band_hi_hz",
            "phase_rad", "phase_deg", "amplitude", "method", "ar_order",
        ]
        ev = self.events
        if ev is None or ev.empty or "recording_id" not in ev.columns:
            return pd.DataFrame(columns=cols)
        sub_ev = ev.loc[ev["recording_id"].astype(str).str.strip() == rid].copy()
        if event_name is not None and "event_name" in sub_ev.columns:
            sub_ev = sub_ev.loc[sub_ev["event_name"].astype(str).str.strip() == str(event_name).strip()]
        if sub_ev.empty:
            return pd.DataFrame(columns=cols)

        has_causal = "causal_traces_uV" in lfp_obj and lfp_obj["causal_traces_uV"] is not None
        traces = np.asarray(lfp_obj["causal_traces_uV"] if has_causal else lfp_obj["traces_uV"], dtype=np.float32)
        causal_nf_mask = lfp_obj.get("causal_nonfinite_mask") if has_causal else None
        sf = float(lfp_obj["causal_fs_hz"] if has_causal else lfp_obj["fs_hz"])
        raw_sf = float(lfp_obj.get("raw_fs_hz", sf))
        dec_step = int(lfp_obj.get("decimation_step", 1))
        aa_delay = int(lfp_obj.get("causal_aa_delay_samples", 0))
        fixed_notches = tuple(float(x) for x in (lfp_obj.get("fixed_notches_hz") or ()))
        auto_cands = tuple(float(x) for x in (lfp_obj.get("auto_notch_candidates_hz") or ()))
        ch_ids = list(lfp_obj["channel_ids"])
        t0_off = float(lfp_obj["start_time_s"])
        dur_s = traces.shape[0] / sf if (sf > 0.0 and traces.ndim == 2) else 0.0
        if dur_s <= 0.0 or not ch_ids or hi_hz >= 0.49 * sf:
            rows_nan = [
                {
                    "recording_id": rid,
                    "event_id": str(er.event_id),
                    "event_name": str(getattr(er, "event_name", "")),
                    "event_time_s": float(er.event_time_s),
                    "channel_id": ch,
                    "phase_band_lo_hz": lo_hz,
                    "phase_band_hi_hz": hi_hz,
                    "band_lo_hz": lo_hz,
                    "band_hi_hz": hi_hz,
                    "phase_rad": float("nan"),
                    "phase_deg": float("nan"),
                    "amplitude": float("nan"),
                    "method": "band_exceeds_nyquist",
                    "ar_order": 0,
                }
                for er in sub_ev.itertuples(index=False)
                for ch in ch_ids
            ]
            return pd.DataFrame(rows_nan, columns=cols)

        bad_df = self.bad_intervals(rid)
        lfp_src_dom = self.lfp_source_domain(rid)
        lfp_dom = "LFP" if lfp_src_dom == "LFP" else "JOINT"
        pad_s = float(self.lock_payload.get("qc_mask_padding_sec", 0.5))
        reref_lfp_m = str(lfp_obj.get("rereference_mode", "none") or "none")
        allow_cr_lfp = bool(lfp_obj.get("allow_cross_region_reference", self.lock_payload.get("allow_cross_region_reference", False)))
        causal_spans_by_ch: dict[str, list[tuple[float, float]]] = {}
        if not has_causal:
            for ch in ch_ids:
                constituents = _resolve_lfp_mask_constituents(
                    ch,
                    bad_df,
                    rereference_mode=reref_lfp_m,
                    all_lfp_channels=ch_ids,
                    geometry_df=self.geometry,
                    recording_id=rid,
                    regions_df=self.regions,
                    lfp_source_domain=lfp_src_dom,
                    allow_cross_region_reference=allow_cr_lfp,
                )
                raw_masks = domain_masks_for_recording(
                    bad_df,
                    rid,
                    domain=lfp_dom,
                    channel_ids=constituents,
                    pad_s=0.0,
                    total_duration_s=t0_off + dur_s,
                    clip_start_s=min(0.0, t0_off),
                )
                fwd_masks = [(max(0.0, a - t0_off), min(dur_s, b - t0_off + pad_s)) for a, b in raw_masks if b > t0_off]
                causal_spans_by_ch[ch] = subtract_intervals(0.0, dur_s, fwd_masks)

        rows: list[dict[str, Any]] = []
        # Propagate causal 1 kHz artifact flags across spatially coupled contacts under CAR/CMR/local_laplacian_1d
        # strictly within each reference group (region-isolated when Regions is populated!)
        reref_norm = reref_lfp_m.strip().lower()
        causal_const_map: dict[str, list[str]] | None = None
        causal_ch_to_idx: dict[str, int] = {str(c): idx_c for idx_c, c in enumerate(ch_ids)}
        if has_causal and reref_norm in {"car", "cmr", "local_laplacian_1d"}:
            from ..lfp import _plan_lfp_spatial_rereference

            _, _, planned_cm, _, _ = _plan_lfp_spatial_rereference(
                ch_ids,
                mode=reref_norm,
                geometry_df=self.geometry,
                recording_id=rid,
                regions_df=self.regions,
                lfp_source_domain=lfp_src_dom,
                allow_cross_region_reference=allow_cr_lfp,
            )
            causal_const_map = planned_cm
        # Precompute nominal pre-onset window length for causal 1 kHz artifact gating
        numtaps_est = int(round(float(filter_cycles) * sf / lo_hz)) | 1
        n_notches_est = max(1, len(fixed_notches)) if fixed_notches else (1 if auto_cands else 0)
        extra_notch_taps = n_notches_est * (max(31, int(round(0.20 * sf))) | 1)
        half_est = (numtaps_est + extra_notch_taps) // 2
        n_pre_est = max(int(round(6.0 * sf / lo_hz)), 2 * half_est + 64)

        for er in sub_ev.itertuples(index=False):
            ev_t = float(er.event_time_s)
            onset_idx = int(math.floor((ev_t - t0_off) * sf + 1e-9))
            causal_clean_flags: list[bool] | None = None
            if has_causal:
                raw_onset = int(math.floor((ev_t - t0_off) * raw_sf + 1e-9))
                if raw_onset > 0:
                    j_last = (raw_onset - 1) // max(1, dec_step)
                    end_dec = j_last + 1
                    req_start_dec = max(0, end_dec - n_pre_est - 2 * max(0, aa_delay))
                    if end_dec <= traces.shape[0]:
                        causal_clean_flags = _lfp_is_causal_1khz_pre_onset_clean(
                            traces,
                            sf,
                            req_start_dec=req_start_dec,
                            end_dec=end_dec,
                            pad_s=pad_s,
                            causal_nonfinite_mask=causal_nf_mask,
                        )
                        if causal_clean_flags is not None and causal_const_map is not None:
                            causal_clean_flags = [
                                all(
                                    causal_clean_flags[causal_ch_to_idx[c_raw]]
                                    for c_raw in causal_const_map.get(str(ch_c), [str(ch_c)])
                                    if c_raw in causal_ch_to_idx
                                )
                                for ch_c in ch_ids
                            ]
            for ci, ch in enumerate(ch_ids):
                if has_causal:
                    if causal_clean_flags is not None and not causal_clean_flags[ci]:
                        res = {
                            "phase_rad": float("nan"),
                            "phase_deg": float("nan"),
                            "amplitude": float("nan"),
                            "method": "unobservable_pre_onset_masked",
                            "ar_order": 0,
                        }
                    else:
                        res = _lfp_causal_pre_onset_phase_1khz(
                            traces[:, ci],
                            sf=sf,
                            raw_sf=raw_sf,
                            decimation_step=dec_step,
                            aa_delay_samples=aa_delay,
                            event_time_s=ev_t,
                            stream_start_time_s=t0_off,
                            lo_hz=lo_hz,
                            hi_hz=hi_hz,
                            filter_cycles=float(filter_cycles),
                            clean_spans=None,
                            fixed_notches_hz=fixed_notches,
                            auto_notch_candidates_hz=auto_cands,
                        )
                else:
                    res = _lfp_pre_onset_phase(
                        traces[:, ci],
                        sf,
                        onset_idx,
                        lo_hz,
                        hi_hz,
                        filter_cycles=float(filter_cycles),
                        clean_spans=causal_spans_by_ch[ch],
                    )
                rows.append(
                    {
                        "recording_id": rid,
                        "event_id": str(er.event_id),
                        "event_name": str(getattr(er, "event_name", "")),
                        "event_time_s": ev_t,
                        "channel_id": ch,
                        "phase_band_lo_hz": lo_hz,
                        "phase_band_hi_hz": hi_hz,
                        "band_lo_hz": lo_hz,
                        "band_hi_hz": hi_hz,
                        **res,
                    }
                )
        return pd.DataFrame(rows, columns=cols)

    def compute_spike_field_ppc(
        self,
        recording_id: str,
        *,
        bands: dict[str, tuple[float, float]] | None = None,
        edge_trim_sec: float = 2.0,
        min_spikes: int = 10,
        prefer_other_channel_in_region: bool = True,
    ) -> pd.DataFrame:
        """Zero-Fork on-demand unbiased Spike-Field PPC from locked `lfp_trace_1khz.npz` + `unit_spike_trains`."""
        rid = str(recording_id)
        lfp_obj = self.lfp_traces(rid)
        if lfp_obj is None:
            raise FileNotFoundError(
                f"Locked decimated LFP trace ('lfp_trace_1khz.npz') is absent for recording {rid!r}. "
                "Re-run `ephys precheck` with `lfp.persist_decimated_trace: true` and `ephys resume`."
            )
        traces = np.asarray(lfp_obj["traces_uV"], dtype=np.float32)
        sf = float(lfp_obj["fs_hz"])
        ch_ids = list(lfp_obj["channel_ids"])
        t0_off = float(lfp_obj["start_time_s"])
        dur_s = traces.shape[0] / sf if (sf > 0.0 and traces.ndim == 2) else 0.0
        bad_df = self.bad_intervals(rid)
        lfp_src_dom_ppc = self.lfp_source_domain(rid)
        lfp_dom = "LFP" if lfp_src_dom_ppc == "LFP" else "JOINT"
        reref_lfp_m = str(lfp_obj.get("rereference_mode", "none") or "none")
        allow_cr_ppc = bool(lfp_obj.get("allow_cross_region_reference", self.lock_payload.get("allow_cross_region_reference", False)))
        pad_s_ppc = float(self.lock_payload.get("qc_mask_padding_sec", 0.5))
        clean_lfp_by_ch: dict[str, list[tuple[float, float]]] = {}
        for ch in ch_ids:
            m = domain_masks_for_recording(
                bad_df,
                rid,
                domain=lfp_dom,
                channel_ids=_resolve_lfp_mask_constituents(
                    ch,
                    bad_df,
                    rereference_mode=reref_lfp_m,
                    all_lfp_channels=ch_ids,
                    geometry_df=self.geometry,
                    recording_id=rid,
                    regions_df=self.regions,
                    lfp_source_domain=lfp_src_dom_ppc,
                    allow_cross_region_reference=allow_cr_ppc,
                ),
                pad_s=pad_s_ppc,
                total_duration_s=t0_off + dur_s,
                clip_start_s=min(0.0, t0_off),
            )
            clean_lfp_by_ch[ch] = subtract_intervals(t0_off, t0_off + dur_s, m)

        cur_u = self.curated_units(rid)
        cim_df = self.clean_interval_map(rid)
        u_clean: dict[str, list[tuple[float, float]]] = {}
        if not cur_u.empty and not cim_df.empty and {"mask_key", "analysis_start_s", "analysis_stop_s"} <= set(cim_df.columns):
            spans_by_mk = {
                str(mk): list(zip(grp["analysis_start_s"].astype(float), grp["analysis_stop_s"].astype(float)))
                for mk, grp in cim_df.groupby(cim_df["mask_key"].astype(str), sort=False)
            }
            for r in cur_u.itertuples(index=False):
                mk = str(getattr(r, "mask_key", "") or "")
                if mk in spans_by_mk:
                    u_clean[str(r.unit_key)] = spans_by_mk[mk]

        return _lfp_compute_spike_field_ppc(
            traces,
            sf,
            ch_ids,
            recording_id=rid,
            unit_spike_trains=self.unit_spike_trains(rid),
            curated_units_df=cur_u,
            regions_df=self.regions,
            geometry_df=self.geometry if not self.geometry.empty else None,
            clean_spans_by_channel=clean_lfp_by_ch,
            unit_clean_spans_by_key=u_clean or None,
            bands=bands,
            edge_trim_sec=float(edge_trim_sec),
            stream_start_time_s=t0_off,
            min_spikes=int(min_spikes),
            prefer_other_channel_in_region=bool(prefer_other_channel_in_region),
            lfp_source_domain=self.lfp_source_domain(rid),
            tetrode_groups=self.tetrode_groups,
        )

    def drift_summary(self, recording_id: str) -> dict[str, Any] | None:
        p = self._artifact_path(recording_id, "drift_summary")
        return json.loads(p.read_text(encoding="utf-8")) if (p is not None and p.is_file()) else None

    def lfp_source_domain(self, recording_id: str) -> str:
        """Return `'LFP'` if recording used an independent LFP stream/file, else `'WBC'` (WBC-derived LFP)."""
        rec_meta = self._entries.get(str(recording_id), {})
        if rec_meta.get("lfp_source_domain"):
            return str(rec_meta["lfp_source_domain"]).upper()
        # Fallback for older locks: inspect recordings.csv row
        sub = self.recordings.loc[self.recordings["recording_id"].astype(str) == str(recording_id)]
        if not sub.empty:
            row = sub.iloc[0]
            for col in ("lfp_file_path", "lfp_stream_id", "lfp_stream_name"):
                if col in sub.columns:
                    v = row[col]
                    if v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v).strip():
                        return "LFP"
        return "WBC"


def freeze_canonical_bundle(
    derivatives: str | Path,
    *,
    experimental_design: str,
    electrode_type: str,
    sorting_mode: str,
    sorter: str,
    curation_cfg: dict[str, Any],
    recording_is_animal: bool = False,
    hardware_cfg: dict[str, Any] | None = None,
    pipeline_cfg: dict[str, Any] | None = None,
) -> CanonicalEphysBundle:
    """Validate metadata, enforce SHA-256 manual SUA review across every recording, and write `bundle_lock.json`."""
    root = Path(derivatives).expanduser().resolve()
    meta_dir = root / "metadata"
    rec_path = meta_dir / "recordings.csv"
    ev_path = meta_dir / "events.csv"
    ep_path = meta_dir / "epochs.csv"
    reg_path = meta_dir / "regions.csv"

    if not rec_path.is_file():
        raise FileNotFoundError(f"recordings.csv missing under {meta_dir}")

    # Enforce clean, un-aborted precheck seal matching current metadata SHA-256!
    precheck_manifest_p = root / "qc_precheck_manifest.json"
    pre_manifest = read_run_manifest(precheck_manifest_p)
    if pre_manifest is None:
        raise RuntimeError(
            f"Missing precheck completion manifest ({precheck_manifest_p}); "
            "either `ephys precheck` has not been run or the last `precheck` failed midway. "
            "Run a clean `ephys precheck` before `ephys resume`."
        )
    stale_pre = stale_manifest_inputs(precheck_manifest_p)
    cur_meta_files = sorted(
        fname
        for fname in ("recordings.csv", "hardware_topology.json", "events.csv", "epochs.csv", "regions.csv", "geometry.csv")
        if (meta_dir / fname).is_file()
    )
    pre_extra = pre_manifest.get("extra") or {}
    require_precheck_products(root, pre_extra)
    exp_meta_files = sorted(pre_extra.get("present_metadata_files") or [])
    if stale_pre or (exp_meta_files and cur_meta_files != exp_meta_files):
        raise RuntimeError(
            "Metadata or raw WBC/LFP input files changed after the last successful `ephys precheck` "
            f"(stale={stale_pre}, files={cur_meta_files} vs {exp_meta_files}). "
            "Run `ephys precheck` so QC and LFP/phase products match current inputs."
        )
    rec_sheet_sha = pre_extra.get("experiment_sheet_sha256")
    sheet_p = root.parent / "experiment_sheet.xlsx"
    if rec_sheet_sha and sheet_p.is_file() and full_sha256(sheet_p) != str(rec_sheet_sha):
        raise RuntimeError(
            f"experiment_sheet.xlsx ({sheet_p}) was modified after the last successful `ephys precheck`. "
            "Run `ephys precheck` before `ephys resume` so compiled metadata and LFP/QC match the workbook."
        )
    rec_qc_lfp_sha = pre_extra.get("qc_lfp_config_sha256")
    if rec_qc_lfp_sha and pipeline_cfg is not None:
        cur_qc_lfp_sha = canonical_json_sha256(
            {"qc": pipeline_cfg.get("qc", {}), "lfp": pipeline_cfg.get("lfp", {})}
        )
        if cur_qc_lfp_sha != str(rec_qc_lfp_sha):
            raise RuntimeError(
                "QC/LFP configuration changed after the last successful `ephys precheck`. "
                "Re-run `ephys precheck` before `ephys resume`."
            )
    rec_eff_qd_sha = pre_extra.get("effective_qc_drift_config_sha256")
    if rec_eff_qd_sha and pipeline_cfg is not None:
        if compute_effective_qc_drift_lfp_sha256(pipeline_cfg) != str(rec_eff_qd_sha):
            raise RuntimeError(
                "Effective QC, drift_audit, or filtering.spike_low_hz configuration changed after `ephys precheck`. "
                "Re-run `ephys precheck` before `ephys resume`."
            )

    rec_df = read_table(rec_path)
    ev_df = read_table(ev_path) if ev_path.is_file() else pd.DataFrame()
    ep_df = read_table(ep_path) if ep_path.is_file() else None
    reg_df_pre = read_table(reg_path) if reg_path.is_file() else None
    geom_path_pre = meta_dir / "geometry.csv"
    geom_df_pre = read_table(geom_path_pre) if geom_path_pre.is_file() else None

    rec_val, _, issues_df, report = validate_analysis_contracts(
        rec_df,
        ev_df if not ev_df.empty else None,
        experimental_design=experimental_design,
        recording_is_animal=recording_is_animal,
        epochs=ep_df,
        regions=reg_df_pre,
        geometry=geom_df_pre,
        require_source_files=False,
    )
    if not report["valid"]:
        raise ValueError("Cannot freeze bundle with invalid contracts: " + "; ".join(issues_df["message"].tolist()))

    # Verify per-recording WBC + independent LFP source fingerprints & stream parameters match precheck!
    raw_src_paths, current_src_bind = compute_precheck_source_bindings(
        rec_val,
        actual_stream_rates=pre_extra.get("actual_stream_sampling_rates_hz"),
        base_dir=root.parent,
    )
    recorded_src_bind = pre_extra.get("recording_source_bindings")
    recorded_in_fp = pre_manifest.get("input_fingerprints")
    missing_raw_fp = [
        str(p)
        for p in raw_src_paths
        if not isinstance(recorded_in_fp, dict) or str(Path(p).expanduser().resolve()) not in recorded_in_fp
    ]
    if not isinstance(recorded_src_bind, dict) or missing_raw_fp:
        raise RuntimeError(
            "Precheck manifest lacks per-recording raw WBC/LFP source fingerprints (legacy format); "
            "run `ephys precheck` once before `ephys resume` so LFP spectra and QC are verified against current raw files."
        )
    if recorded_src_bind != current_src_bind:
        raise RuntimeError(
            "Raw WBC or independent LFP source files / stream parameters changed since `ephys precheck`; "
            "run `ephys precheck` before `ephys resume` so LFP spectra and QC reflect current files."
        )

    # Only rewrite recordings.csv if animal_id was actually populated here, and keep qc_precheck_manifest.json in sync
    if ("animal_id" not in rec_df.columns) or not rec_val["animal_id"].astype(str).equals(rec_df["animal_id"].fillna("").astype(str)):
        tmp_rec_p = rec_path.with_suffix(".csv.tmp")
        rec_val.to_csv(tmp_rec_p, index=False)
        tmp_rec_p.replace(rec_path)
        rec_key_resolved = str(rec_path.resolve())
        if isinstance(pre_manifest.get("input_fingerprints"), dict) and rec_key_resolved in pre_manifest["input_fingerprints"]:
            from ..provenance import input_fingerprint as _fp_now

            pre_manifest["input_fingerprints"][rec_key_resolved] = _fp_now(rec_path)
            tmp_pm = precheck_manifest_p.with_suffix(".json.tmp")
            tmp_pm.write_text(json.dumps(pre_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp_pm.replace(precheck_manifest_p)

    policy_sha = canonical_json_sha256(dict(curation_cfg))
    retained_tiers = [str(t) for t in curation_cfg.get("retained_tiers", ("strict_sua", "usable_responsive"))]

    from ..config import load_config as _load_default_cfg

    hw_resolved: dict[str, Any] = (
        dict(hardware_cfg)
        if hardware_cfg is not None
        else (
            json.loads((meta_dir / "hardware_topology.json").read_text(encoding="utf-8"))
            if (meta_dir / "hardware_topology.json").is_file()
            else {
                "experimental_design": experimental_design,
                "electrode_type": electrode_type,
                "sorting_mode": sorting_mode,
                "sorter_name": sorter,
            }
        )
    )
    pipe_resolved: dict[str, Any] = dict(pipeline_cfg) if pipeline_cfg is not None else _load_default_cfg()
    pipe_resolved["sorting"] = dict(pipe_resolved.get("sorting") or {})
    if "enable_channel_mua" in hw_resolved and hw_resolved["enable_channel_mua"] is not None:
        pipe_resolved["sorting"]["enable_channel_mua"] = bool(hw_resolved["enable_channel_mua"])
    reg_df_all = read_table(reg_path) if reg_path.is_file() else pd.DataFrame()
    geom_path = meta_dir / "geometry.csv"
    geom_df_all_loaded = read_table(geom_path) if geom_path.is_file() else pd.DataFrame()

    def _geom_xy_for_recording(rid_g: str) -> dict[str, tuple[float, float]] | None:
        if geom_df_all_loaded.empty or not {"channel_id", "x_um", "y_um"} <= set(geom_df_all_loaded.columns):
            return None
        if "recording_id" in geom_df_all_loaded.columns:
            gr = geom_df_all_loaded["recording_id"].astype(object).where(geom_df_all_loaded["recording_id"].notna(), "").astype(str).str.strip()
            g_srcs_r = (
                geom_df_all_loaded.loc[gr == ""],
                geom_df_all_loaded.loc[gr == str(rid_g).strip()],
            )
        else:
            g_srcs_r = (geom_df_all_loaded,)
        out_g: dict[str, tuple[float, float]] = {}
        for gs in g_srcs_r:
            for r_g in gs.itertuples(index=False):
                cid_g = str(getattr(r_g, "channel_id", "")).strip()
                xv_g, yv_g = float(getattr(r_g, "x_um", np.nan)), float(getattr(r_g, "y_um", np.nan))
                if cid_g and np.isfinite(xv_g) and np.isfinite(yv_g):
                    out_g[cid_g] = (xv_g, yv_g)
        return out_g or None
    rec_rows_by_id = {str(r["recording_id"]): r for r in rec_val.to_dict(orient="records")}

    rec_entries: dict[str, dict[str, Any]] = {}
    has_any_lfp_bp = False
    all_lfp_bp_have_v21_schema = True
    _v21_bp_cols = {"band_lo_hz", "band_hi_hz", "nyquist_hz", "band_fully_covered", "total_range_fully_covered"}
    for rid in rec_val["recording_id"].astype(str).tolist():
        lay = RecordingLayout(root, rid, sorting_mode=sorting_mode, sorter=sorter)
        arts: dict[str, dict[str, Any]] = {}

        qc_eff = lay.artifacts / EFFECTIVE_CHANNEL_QC_NAME
        qc_raw = lay.qc / "channel_qc.parquet"
        qc_p = qc_eff if qc_eff.is_file() else qc_raw
        if not qc_p.is_file():
            raise FileNotFoundError(f"Missing channel QC for recording {rid!r}")
        arts["channel_qc"] = _record_file(root, qc_p)

        bad_p = lay.artifacts / "bad_intervals.parquet"
        if not bad_p.is_file():
            raise FileNotFoundError(f"Missing bad_intervals.parquet for recording {rid!r}")
        arts["bad_intervals"] = _record_file(root, bad_p)

        # FIX (P1): Verify spike sorting provenance matches CURRENT raw WBC file, stream spec,
        # hardware/reference/sorting/filtering config, and effective WBC channel QC & masks!
        sort_manifest_p = lay.sorting / "run_manifest.json"
        sort_manifest = read_run_manifest(sort_manifest_p)
        if sort_manifest is None:
            raise RuntimeError(
                f"Missing spike-sorting provenance manifest for {rid!r} at {sort_manifest_p}; "
                "run `ephys upstream` and complete manual SUA review before `ephys resume`."
            )
        stale_sort_in = stale_manifest_inputs(sort_manifest_p)
        if stale_sort_in:
            raise RuntimeError(
                f"Raw WBC recording for {rid!r} changed or disappeared since `ephys upstream` "
                f"({stale_sort_in}); re-run `ephys upstream` and manual SUA review."
            )
        from ..sua_quality import quality_policy
        recorded_policy = (sort_manifest.get("extra") or {}).get("quality_policy")
        expected_policy = quality_policy(electrode_type, pipe_resolved.get("quality") or {})
        needs_evidence = expected_policy["profile"] == "neuropixels" or (
            expected_policy["profile"] == "microwire" and sorter != "mock_threshold"
        )
        if (recorded_policy is not None or needs_evidence) and recorded_policy != expected_policy:
            raise RuntimeError(f"Quality policy changed for {rid!r}. Rerun upstream and review.")
        from ..neuropixels import diagnostics_valid
        if ((needs_evidence and sort_manifest["extra"].get("sorter_name") != sorter)
                or not diagnostics_valid(lay.sorting, sort_manifest.get("extra") or {})):
            raise RuntimeError(f"{rid}: Automatic review evidence missing or changed. Run upstream and review again.")
        recorded_bind = (sort_manifest.get("extra") or {}).get("sorting_provenance_binding")
        if not isinstance(recorded_bind, dict):
            raise RuntimeError(
                f"Sorting manifest for {rid!r} lacks 'sorting_provenance_binding'; re-run `ephys upstream`."
            )
        qc_cur_df = read_table(qc_p)
        bad_cur_df = read_table(bad_p)
        usable_cur = (
            qc_cur_df.loc[qc_cur_df["is_usable"].astype(bool), "channel_id"].astype(str).tolist()
            if "is_usable" in qc_cur_df.columns
            else qc_cur_df["channel_id"].astype(str).tolist()
        )
        reg_map_cur: dict[str, str] | None = None
        if not reg_df_all.empty and {"channel_id", "region"} <= set(reg_df_all.columns):
            r_rid_s = (
                reg_df_all["recording_id"].fillna("").astype(str).str.strip()
                if "recording_id" in reg_df_all.columns
                else pd.Series("", index=reg_df_all.index)
            )
            r_st_s = (
                reg_df_all["stream_id"].fillna("").astype(str).str.strip().str.upper()
                if "stream_id" in reg_df_all.columns
                else pd.Series("", index=reg_df_all.index)
            )
            st_ok = r_st_s.isin({"", "WBC"})
            tmp_rm: dict[str, str] = {}
            for sub_r in (
                reg_df_all.loc[(r_rid_s == "") & st_ok],
                reg_df_all.loc[(r_rid_s == str(rid).strip()) & st_ok],
            ):
                for rr in sub_r.itertuples(index=False):
                    c_k = str(rr.channel_id).strip()
                    r_v = str(rr.region).strip()
                    if c_k and r_v:
                        tmp_rm[c_k] = r_v
            if tmp_rm:
                reg_map_cur = tmp_rm
        from ..sorting import compute_sorting_provenance_binding

        row_cur = rec_rows_by_id.get(rid, {})
        expected_bind = compute_sorting_provenance_binding(
            recording_id=rid,
            recording_row=row_cur,
            usable_channel_ids=usable_cur,
            bad_intervals=bad_cur_df,
            hardware_cfg=hw_resolved,
            pipeline_cfg=pipe_resolved,
            input_reference_status=str(row_cur.get("wb_input_reference", "unknown")),
            region_by_channel=reg_map_cur,
            geometry_xy=_geom_xy_for_recording(rid),
            base_dir=root.parent,
        )
        for bk, label_msg in (
            ("wbc_source_path", "raw WBC recording path changed"),
            ("wbc_source_fingerprint", "raw WBC recording contents changed"),
            ("wbc_stream_spec_sha256", "WBC stream parameters or input reference changed"),
            ("sorting_topology_and_params_sha256", "hardware topology, reference, or sorting/filtering config changed"),
            ("wbc_qc_and_masks_sha256", "effective WBC usable channels or artifact masks changed"),
        ):
            # When require_source_files=False and raw file was moved offline ONLY without changing path,
            # wbc_source_fingerprint would be {'kind': 'missing'} only if file disappeared (already caught above).
            if bk == "wbc_source_fingerprint" and expected_bind[bk].get("kind") == "missing":
                raise RuntimeError(
                    f"Raw WBC recording for {rid!r} no longer exists at {expected_bind['wbc_source_path']!r}; "
                    "cannot verify sorting provenance."
                )
            if recorded_bind.get(bk) != expected_bind.get(bk):
                raise RuntimeError(
                    f"Stale spike sorting for recording {rid!r} ({label_msg} since `ephys upstream`). "
                    "Re-run `ephys upstream` and manual SUA review before `ephys resume`."
                )

        qc_sum_p = lay.qc / "qc_summary.json"
        qc_sum = json.loads(qc_sum_p.read_text(encoding="utf-8")) if qc_sum_p.is_file() else {}
        dur_s = float(qc_sum.get("duration_s", 0.0))

        # Fail closed if any declared event lies outside [0, duration_s] (prevents out-of-bounds
        # events from poisoning valid events via overlap checks!)
        if not ev_df.empty and dur_s > 0.0 and {"recording_id", "event_time_s"} <= set(ev_df.columns):
            rec_ev_chk = ev_df.loc[ev_df["recording_id"].astype(str).str.strip() == rid]
            if not rec_ev_chk.empty:
                ev_ts_chk = pd.to_numeric(rec_ev_chk["event_time_s"], errors="coerce").to_numpy(float)
                bad_ev_m = (~np.isfinite(ev_ts_chk)) | (ev_ts_chk < 0.0) | (ev_ts_chk > dur_s + 1e-6)
                if np.any(bad_ev_m):
                    bad_vals = [float(x) for x in ev_ts_chk[bad_ev_m][:5]]
                    raise ValueError(
                        f"Out-of-bounds event timestamp(s) for recording {rid!r}: {bad_vals} s "
                        f"exceed measured recording duration [0.0, {dur_s:.4f}] s."
                    )

        # Fail closed if any declared epoch extends outside [0, duration_s]
        if ep_df is not None and not ep_df.empty and dur_s > 0.0 and "recording_id" in ep_df.columns:
            ep_s_col = "start_s" if "start_s" in ep_df.columns else ("epoch_start_sec" if "epoch_start_sec" in ep_df.columns else None)
            ep_e_col = "stop_s" if "stop_s" in ep_df.columns else ("epoch_stop_sec" if "epoch_stop_sec" in ep_df.columns else None)
            if ep_s_col is not None and ep_e_col is not None:
                rec_ep_chk = ep_df.loc[ep_df["recording_id"].astype(str).str.strip() == rid]
                if not rec_ep_chk.empty:
                    ep_starts = pd.to_numeric(rec_ep_chk[ep_s_col], errors="coerce").to_numpy(float)
                    ep_stops = pd.to_numeric(rec_ep_chk[ep_e_col], errors="coerce").to_numpy(float)
                    bad_ep_m = (
                        (~np.isfinite(ep_starts))
                        | (~np.isfinite(ep_stops))
                        | (ep_starts < 0.0)
                        | (ep_stops <= ep_starts)
                        | (ep_stops > dur_s + 1e-6)
                    )
                    if np.any(bad_ep_m):
                        bad_wins = [
                            (float(s_v), float(e_v))
                            for s_v, e_v in zip(ep_starts[bad_ep_m][:5], ep_stops[bad_ep_m][:5])
                        ]
                        raise ValueError(
                            f"Out-of-bounds epoch window(s) for recording {rid!r}: {bad_wins} s "
                            f"exceed measured recording duration [0.0, {dur_s:.4f}] s."
                        )

        # Mandatory fail-closed manual SUA review verification
        q_auto = lay.sorting / AUTOMATIC_METRICS_NAME
        if not q_auto.is_file():
            raise FileNotFoundError(f"Missing automatic sorting metrics for {rid!r} at {q_auto}")
        from ..pair_review import NAME as pair_name, PIN as pair_pin, inspect_state, check_roster, verify_screen
        pair_extra = sort_manifest.get("extra") or {}
        pair_state = inspect_state(lay.sorting, pair_extra, require_resolved=True)
        automatic_units = read_table(q_auto)
        check_roster(automatic_units, pair_state, pair_extra.get(pair_pin), rid)
        if pair_state:
            arts["pair_review"] = _record_file(root, lay.sorting / pair_name)
        cur_p, review_status = require_current_review(
            review_dir=lay.review,
            quality_metrics_path=q_auto,
            expected_policy_sha256=policy_sha,
            expected_retained_tiers=retained_tiers,
        )
        arts["curated_units"] = _record_file(root, cur_p)
        arts["curation_status"] = _record_file(root, lay.review / "curation_status.json")

        # FIX (P1): NEVER fabricate an empty spike table when sorted_spikes_raw.parquet is missing,
        # and ALWAYS verify exact per-unit spike counts against curated_units['num_spikes']!
        raw_spikes_p = lay.sorting / "sorted_spikes_raw.parquet"
        cur_units_df = read_table(cur_p)
        check_roster(cur_units_df, pair_state, pair_extra.get(pair_pin), rid)
        cur_keys = set(cur_units_df["unit_key"].astype(str)) if not cur_units_df.empty else set()
        if not raw_spikes_p.is_file():
            raise FileNotFoundError(
                f"Missing required spike timestamps file {raw_spikes_p} for recording {rid!r}; "
                "refusing to lock bundle with missing spikes (would misreport lost data as silent 0-Hz units)."
            )
        sp_raw = read_table(raw_spikes_p)
        sp_cur = (
            sp_raw.loc[sp_raw["unit_key"].astype(str).isin(cur_keys)].copy().reset_index(drop=True)
            if not sp_raw.empty and cur_keys
            else pd.DataFrame(columns=["recording_id", "unit_key", "unit_id", "mask_key", "time_s"])
        )
        # Mandatory clean_interval_map.parquet (preserves exact sorting boundary/mask exposure denominators!)
        cim_p = lay.sorting / "clean_interval_map.parquet"
        if not cim_p.is_file():
            raise FileNotFoundError(
                f"Missing required clean_interval_map.parquet for recording {rid!r} at {cim_p}; "
                "refusing to lock bundle because exposure denominators would change."
            )
        cim_df = read_table(cim_p)
        split_info = verify_screen(pair_extra, pair_state, automatic_units, sp_raw, cim_df)
        _validate_clean_interval_map_integrity(rid, cur_units_df, cim_df)
        arts["clean_interval_map"] = _record_file(root, cim_p)

        _validate_unit_spikes_integrity(
            rid,
            cur_units_df,
            sp_cur,
            duration_s=dur_s,
            clean_interval_map=cim_df,
        )
        sp_cur_pq, _ = write_table_pair(lay.features, "sorted_unit_spikes", sp_cur)
        arts["sorted_unit_spikes"] = _record_file(root, sp_cur_pq)

        # Optional waveform/LFP/drift artifacts + strict phase<->event parity check
        ph_p = lay.lfp / "event_pre_onset_phases.parquet"
        bp_p = lay.lfp / "lfp_band_power.parquet"
        if bp_p.is_file():
            has_any_lfp_bp = True
            bp_probe = read_table(bp_p)
            if not bp_probe.empty and not _v21_bp_cols <= set(bp_probe.columns):
                all_lfp_bp_have_v21_schema = False
        _validate_phase_table_matches_events(
            rid,
            read_table(ph_p) if ph_p.is_file() else None,
            ev_df,
            require_when_events_exist=bp_p.is_file(),
        )

        lfp_trace_p = lay.lfp / "lfp_trace_1khz.npz"
        ppc_p = lay.lfp / "spike_field_ppc.parquet"
        if lfp_trace_p.is_file() and bool(pipe_resolved.get("lfp", {}).get("enable_spike_field_ppc", True)):
            with np.load(lfp_trace_p, allow_pickle=False) as npz:
                lfp_tr = np.asarray(npz["traces_uV"], dtype=np.float32)
                lfp_tr_sf = float(np.asarray(npz["fs_hz"]).reshape(-1)[0])
                lfp_tr_chs = [str(c) for c in np.asarray(npz["channel_ids"]).tolist()]
                lfp_tr_t0 = float(np.asarray(npz["start_time_s"]).reshape(-1)[0]) if "start_time_s" in npz else 0.0
                lfp_tr_reref = (
                    str(np.asarray(npz["rereference_mode"]).reshape(-1)[0])
                    if "rereference_mode" in npz
                    else str((pre_manifest.get("extra") or {}).get("lfp_rereference_mode", "none"))
                )
                lfp_tr_allow_cr = (
                    bool(np.asarray(npz["allow_cross_region_reference"]).reshape(-1)[0])
                    if "allow_cross_region_reference" in npz
                    else bool((pre_manifest.get("extra") or {}).get("allow_cross_region_reference", False))
                )
            lfp_tr_dur = lfp_tr.shape[0] / lfp_tr_sf if (lfp_tr_sf > 0.0 and lfp_tr.ndim == 2) else 0.0
            has_sep_lfp_cur = (lay.artifacts / "lfp_channel_qc_effective.parquet").is_file()
            lfp_dom_cur = "LFP" if has_sep_lfp_cur else "JOINT"
            lfp_src_dom_cur = "LFP" if has_sep_lfp_cur else "WBC"
            pad_s_cur = float(pipe_resolved.get("qc", {}).get("mask_padding_sec", 0.5))
            geom_df_all = geom_df_all_loaded
            clean_lfp_ch = {
                ch: subtract_intervals(
                    lfp_tr_t0,
                    lfp_tr_t0 + lfp_tr_dur,
                    domain_masks_for_recording(
                        bad_cur_df,
                        rid,
                        domain=lfp_dom_cur,
                        channel_ids=_resolve_lfp_mask_constituents(
                            ch,
                            bad_cur_df,
                            rereference_mode=lfp_tr_reref,
                            all_lfp_channels=lfp_tr_chs,
                            geometry_df=geom_df_all if not geom_df_all.empty else None,
                            recording_id=rid,
                            regions_df=reg_df_all if not reg_df_all.empty else None,
                            lfp_source_domain=lfp_src_dom_cur,
                            allow_cross_region_reference=lfp_tr_allow_cr,
                        ),
                        pad_s=pad_s_cur,
                        total_duration_s=lfp_tr_t0 + lfp_tr_dur,
                        clip_start_s=min(0.0, lfp_tr_t0),
                    ),
                )
                for ch in lfp_tr_chs
            }
            spans_by_mk_cur = (
                {
                    str(mk): list(zip(grp["analysis_start_s"].astype(float), grp["analysis_stop_s"].astype(float)))
                    for mk, grp in cim_df.groupby(cim_df["mask_key"].astype(str), sort=False)
                }
                if not cim_df.empty
                else {}
            )
            u_clean_cur = {
                str(r.unit_key): spans_by_mk_cur[str(getattr(r, "mask_key", "") or "")]
                for r in cur_units_df.itertuples(index=False)
                if str(getattr(r, "mask_key", "") or "") in spans_by_mk_cur
            }
            trains_cur: dict[str, np.ndarray] = {str(uk): np.empty(0, dtype=float) for uk in cur_units_df["unit_key"].astype(str).tolist()} if not cur_units_df.empty else {}
            if not sp_cur.empty:
                for uk_s, grp_s in sp_cur.groupby(sp_cur["unit_key"].astype(str), sort=False):
                    if str(uk_s) in trains_cur:
                        trains_cur[str(uk_s)] = np.sort(pd.to_numeric(grp_s["time_s"], errors="coerce").dropna().to_numpy(float))
            lfp_bands_cfg = pipe_resolved.get("lfp", {}).get("bands") or {}
            bands_ppc = {k: (float(v[0]), float(v[1])) for k, v in lfp_bands_cfg.items()} if isinstance(lfp_bands_cfg, dict) else None
            geom_df_all = read_table(geom_path) if geom_path.is_file() else pd.DataFrame()
            ppc_df = _lfp_compute_spike_field_ppc(
                lfp_tr,
                lfp_tr_sf,
                lfp_tr_chs,
                recording_id=rid,
                unit_spike_trains=trains_cur,
                curated_units_df=cur_units_df,
                regions_df=reg_df_all if not reg_df_all.empty else None,
                geometry_df=geom_df_all if not geom_df_all.empty else None,
                clean_spans_by_channel=clean_lfp_ch,
                unit_clean_spans_by_key=u_clean_cur or None,
                bands=bands_ppc,
                edge_trim_sec=float(pipe_resolved.get("lfp", {}).get("edge_trim_sec", 2.0)),
                stream_start_time_s=lfp_tr_t0,
                min_spikes=int(pipe_resolved.get("lfp", {}).get("spike_field_min_spikes", 10)),
                lfp_source_domain="LFP" if has_sep_lfp_cur else "WBC",
                tetrode_groups=(
                    hw_resolved.get("tetrode_groups")
                    if electrode_type == "tetrode" or sorting_mode == "tetrode" else None
                ),
            )
            if not ppc_df.empty:
                write_table_pair(lay.lfp, "spike_field_ppc", ppc_df)
            else:
                for ext_p in (".parquet", ".csv"):
                    stale_ppc = lay.lfp / f"spike_field_ppc{ext_p}"
                    if stale_ppc.exists():
                        stale_ppc.unlink()
        else:
            for ext_p in (".parquet", ".csv"):
                stale_ppc = lay.lfp / f"spike_field_ppc{ext_p}"
                if stale_ppc.exists():
                    stale_ppc.unlink()

        mua_enabled_cur = bool((pipe_resolved.get("sorting") or {}).get("enable_channel_mua", True))
        if not mua_enabled_cur:
            for stale_mua_stem in ("channel_mua_spikes", "channel_mua_summary"):
                for ext_m in (".parquet", ".csv"):
                    stale_mua_p = lay.sorting / f"{stale_mua_stem}{ext_m}"
                    if stale_mua_p.exists():
                        stale_mua_p.unlink()

        for key, path in (
            ("waveform_templates", lay.sorting / "waveform_templates.parquet"),
            ("drift_summary", lay.drift_audit / "drift_audit_summary.json"),
            ("lfp_band_power", bp_p),
            ("lfp_notch_sensitivity", lay.lfp / "lfp_notch_sensitivity.parquet"),
            ("lfp_aperiodic", lay.lfp / "lfp_aperiodic.parquet"),
            ("lfp_coupling", lay.lfp / "lfp_coupling.parquet"),
            ("event_pre_onset_phases", ph_p),
            ("lfp_trace_1khz", lfp_trace_p),
            ("lfp_epoch_band_power", lay.lfp / "lfp_epoch_band_power.parquet"),
            ("lfp_state_windows", lay.lfp / "lfp_state_windows.parquet"),
            ("spike_field_ppc", ppc_p),
            ("channel_mua_spikes", lay.sorting / "channel_mua_spikes.parquet"),
            ("channel_mua_summary", lay.sorting / "channel_mua_summary.parquet"),
        ):
            if path.is_file():
                arts[key] = _record_file(root, path)

        rec_row_s = rec_val.loc[rec_val["recording_id"].astype(str) == rid]
        has_sep_lfp = (lay.artifacts / "lfp_channel_qc_effective.parquet").is_file()
        if not has_sep_lfp and not rec_row_s.empty:
            r0 = rec_row_s.iloc[0]
            for col in ("lfp_file_path", "lfp_stream_id", "lfp_stream_name"):
                if col in rec_row_s.columns:
                    v = r0[col]
                    if v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v).strip():
                        has_sep_lfp = True
                        break

        lfp_cov_map = pre_extra.get("lfp_stream_coverage_s") if isinstance(pre_extra.get("lfp_stream_coverage_s"), dict) else {}
        lfp_cov_entry = lfp_cov_map.get(rid) if isinstance(lfp_cov_map.get(rid), dict) else {}
        lfp_qc_sum_p = lay.qc / "lfp_qc_summary.json"
        lfp_qc_sum = json.loads(lfp_qc_sum_p.read_text(encoding="utf-8")) if lfp_qc_sum_p.is_file() else {}
        lfp_start_s = float(
            lfp_cov_entry.get("start_s", lfp_qc_sum.get("lfp_start_time_s", 0.0))
        )
        lfp_stop_s = float(
            lfp_cov_entry.get("stop_s", lfp_qc_sum.get("lfp_stop_time_s", dur_s))
        )
        if not np.isfinite(lfp_start_s):
            lfp_start_s = 0.0
        if not np.isfinite(lfp_stop_s):
            lfp_stop_s = dur_s

        qc_df = read_table(qc_p)
        rec_entries[rid] = {
            "recording_id": rid,
            "duration_s": dur_s,
            "lfp_source_domain": "LFP" if has_sep_lfp else "WBC",
            "lfp_start_time_s": lfp_start_s,
            "lfp_stop_time_s": lfp_stop_s,
            "n_usable_channels": int(qc_df["is_usable"].sum()) if "is_usable" in qc_df.columns else len(qc_df),
            "n_curated_sua_units": int(len(cur_units_df)),
            "quality_policy": recorded_policy,
            **split_info,
            **({pair_pin: pair_extra[pair_pin]} if pair_state else {}),
            "unit_scope": review_status.get("unit_scope","legacy"),
            "retained_by_grade": review_status.get("retained_by_grade",{}),
            "n_review_retained": int(review_status.get("n_review_retained",len(cur_units_df))),
            "manual_review_complete": True,
            "reviewers": review_status.get("reviewers", []),
            "artifacts": arts,
        }

    metadata_lock: dict[str, Any] = {"recordings": _record_file(root, rec_path)}
    hw_topo_path = meta_dir / "hardware_topology.json"
    geom_path = meta_dir / "geometry.csv"
    if hw_topo_path.is_file():
        metadata_lock["hardware_topology"] = _record_file(root, hw_topo_path)
    if ev_path.is_file():
        metadata_lock["events"] = _record_file(root, ev_path)
    if ep_path.is_file():
        metadata_lock["epochs"] = _record_file(root, ep_path)
    if reg_path.is_file():
        metadata_lock["regions"] = _record_file(root, reg_path)
    if geom_path.is_file():
        metadata_lock["geometry"] = _record_file(root, geom_path)

    # Inherit the LFP band-integration algorithm version recorded when `ephys precheck`
    # actually generated `lfp_band_power.parquet` — NEVER relabel legacy band tables as v2.1 on resume!
    pre_lfp_ver = str(pre_extra.get("lfp_band_algorithm_version") or "").strip()
    pre_lfp_alg = str(pre_extra.get("lfp_band_integration_algorithm") or "").strip()
    if pre_lfp_ver and (not has_any_lfp_bp or all_lfp_bp_have_v21_schema or pre_lfp_ver != LFP_BAND_ALGORITHM_VERSION):
        locked_lfp_ver = pre_lfp_ver
        locked_lfp_alg = pre_lfp_alg or LFP_BAND_INTEGRATION_ALGORITHM
    else:
        locked_lfp_ver = "2.0.0-legacy"
        locked_lfp_alg = "legacy_half_open_trapezoid"

    payload = {
        "schema_version": 2,
        "locked_at": datetime.now(timezone.utc).isoformat(),
        "pipeline_version": __version__,
        "precheck_schema": pre_extra.get("precheck_schema"),
        "lfp_band_algorithm_version": locked_lfp_ver,
        "lfp_band_integration_algorithm": locked_lfp_alg,
        "lfp_rereference_mode": str(pre_extra.get("lfp_rereference_mode", "none")),
        "allow_cross_region_reference": bool(pre_extra.get("allow_cross_region_reference", False)),
        "qc_mask_padding_sec": float((pipe_resolved.get("qc") or {}).get("mask_padding_sec", 0.5)),
        "git_commit": pipeline_git_commit(),
        "experimental_design": str(experimental_design),
        "electrode_type": str(electrode_type),
        "sorting_mode": str(sorting_mode),
        "sorter": str(sorter),
        "curation_policy_sha256": policy_sha,
        "metadata": metadata_lock,
        "recordings": rec_entries,
    }
    lock_file = bundle_lock_path(root).resolve()
    lock_bytes = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp_lock = lock_file.with_suffix(".json.tmp")
    tmp_lock.write_bytes(lock_bytes)
    tmp_lock.replace(lock_file)
    lock_fp = {"kind": "file", "size": len(lock_bytes), "sha256": hashlib.sha256(lock_bytes).hexdigest()}
    return CanonicalEphysBundle(root, payload, lock_fingerprint=lock_fp)


def load_canonical_bundle(derivatives: str | Path, *, verify_hashes: bool = True) -> CanonicalEphysBundle:
    """Load and SHA-256-verify a frozen `CanonicalEphysBundle` (pinning load-time lock SHA-256)."""
    root = Path(derivatives).expanduser().resolve()
    lock_file = bundle_lock_path(root).resolve()
    if not lock_file.is_file():
        raise FileNotFoundError(
            f"Canonical bundle lock not found at {lock_file}. Complete manual review and run `ephys resume` first."
        )
    lock_bytes = lock_file.read_bytes()
    lock_fp = {"kind": "file", "size": len(lock_bytes), "sha256": hashlib.sha256(lock_bytes).hexdigest()}
    payload = json.loads(lock_bytes.decode("utf-8"))
    if int(payload.get("schema_version", -1)) != 2:
        raise ValueError(f"Unsupported bundle_lock.json schema_version: {payload.get('schema_version')!r}")

    if verify_hashes:
        locked_meta = payload.get("metadata") or {}
        for meta_key, entry in locked_meta.items():
            _verify_file(root, entry, f"metadata/{meta_key}")
        for opt_key, opt_fname in (
            ("events", "events.csv"),
            ("epochs", "epochs.csv"),
            ("regions", "regions.csv"),
            ("geometry", "geometry.csv"),
        ):
            if (root / "metadata" / opt_fname).is_file() and opt_key not in locked_meta:
                raise RuntimeError(
                    f"Unfrozen metadata file 'metadata/{opt_fname}' was added after bundle_lock.json was locked; "
                    "run `ephys resume` to re-lock the bundle."
                )
        for rid, rec_info in (payload.get("recordings") or {}).items():
            if not bool(rec_info.get("manual_review_complete")):
                raise RuntimeError(f"Bundle recording {rid!r} lacks completed manual review.")
            for art_key, entry in (rec_info.get("artifacts") or {}).items():
                _verify_file(root, entry, f"{rid}/{art_key}")
    bundle = CanonicalEphysBundle(root, payload, lock_fingerprint=lock_fp)
    if payload.get("precheck_schema") != PRECHECK_SCHEMA and any(
        bundle.recordings[col].astype(str).str.strip().str.lower().str.endswith(".plx").any()
        for col in ("file_path", "wbc_file_path", "lfp_file_path") if col in bundle.recordings
    ):
        raise RuntimeError(
            "Obsolete PLX timing and sample reader. Re-run precheck, upstream, manual review and resume."
        )
    if verify_hashes:
        # Cross-verify clean_interval_map, spike integrity, AND exact phase<->event parity on every load
        for rid in bundle.recording_ids:
            rec_arts = (payload.get("recordings") or {}).get(rid, {}).get("artifacts") or {}
            if "clean_interval_map" not in rec_arts:
                raise RuntimeError(f"Bundle recording {rid!r} lacks mandatory 'clean_interval_map' artifact.")
            cim_p = bundle._artifact_path(rid, "clean_interval_map")
            cim_df = read_table(cim_p) if (cim_p is not None and cim_p.is_file()) else None
            cur_u = bundle.curated_units(rid)
            from ..pair_review import PIN as pair_pin, check_roster, check_trains, check_summary
            pair_path = bundle._artifact_path(rid, "pair_review")
            pair_digest = bundle.entry(rid).get(pair_pin)
            if pair_path is not None and rec_arts["pair_review"]["sha256"] != pair_digest:
                raise RuntimeError(f"Wrong pair evidence hash for {rid!r}")
            pair_state = bundle.pair_review(rid)
            check_roster(cur_u, pair_state, pair_digest, rid)
            check_summary(bundle.entry(rid), pair_state)
            if "quality_grade" in cur_u.columns:
                scope = bundle.entry(rid).get("unit_scope")
                allowed = {"primary": ["A"], "extended": ["A", "B"]}.get(scope)
                if allowed is None or not cur_u.quality_grade.isin(allowed).all():
                    raise RuntimeError(f"Invalid quality grades for locked scope in {rid!r}.")
                status_path = bundle._artifact_path(rid, "curation_status")
                if status_path is None or json.loads(status_path.read_text())["unit_scope"] != scope:
                    raise RuntimeError(f"Review and bundle analysis scopes disagree for {rid!r}.")
            _validate_clean_interval_map_integrity(rid, cur_u, cim_df)

            sp_p = bundle._artifact_path(rid, "sorted_unit_spikes")
            sp_df = read_table(sp_p) if (sp_p is not None and sp_p.is_file()) else pd.DataFrame()
            _validate_unit_spikes_integrity(
                rid,
                cur_u,
                sp_df,
                duration_s=bundle.recording_duration_s(rid),
                clean_interval_map=cim_df,
            )
            if pair_state:
                check_trains({k: g.time_s for k, g in sp_df.groupby("unit_key")} if len(sp_df) else {}, pair_state)
            has_lfp_bp = bundle._artifact_path(rid, "lfp_band_power") is not None
            _validate_phase_table_matches_events(
                rid,
                bundle.event_pre_onset_phases(rid),
                bundle.events,
                require_when_events_exist=has_lfp_bp,
            )
    return bundle


def verify_bundle_lock_status(
    derivatives: str | Path,
    *,
    allow_archived_raw_sources: bool = True,
) -> tuple[bool, str, str, CanonicalEphysBundle | None]:
    """Return `(is_valid_locked, state_label, reason, bundle_or_none)`.

    `state_label` is one of:
    - `'locked'`: `bundle_lock.json` exists and passes full SHA-256 + parity verification.
      When `allow_archived_raw_sources=True` (default), raw recording files that were archived
      off local disk AFTER locking are tolerated while any on-disk change (`'changed'`) or
      missing/modified metadata file or `experiment_sheet.xlsx` still flags `'pending_relock'`.
    - `'pending_relock'`: `bundle_lock.json` exists on disk, OR `precheck` was re-run/interrupted,
      so current metadata/LFP/QC artifacts no longer match `bundle_lock.json` (`ephys resume` required).
    - `'unlocked'`: `bundle_lock.json` has not been created yet.
    """
    root = Path(derivatives).expanduser().resolve()
    lock_p = bundle_lock_path(root)
    if not lock_p.is_file():
        return False, "unlocked", "bundle_lock.json not created yet", None
    pre_mf_p = root / "qc_precheck_manifest.json"
    if not pre_mf_p.is_file():
        return (
            False,
            "pending_relock",
            "qc_precheck_manifest.json missing (last precheck incomplete; run `ephys precheck` then `ephys resume`)",
            None,
        )
    pre_mf = read_run_manifest(pre_mf_p)
    if pre_mf is None:
        return (
            False,
            "pending_relock",
            "qc_precheck_manifest.json is unreadable or corrupted (run `ephys precheck` then `ephys resume`)",
            None,
        )
    if True:
        stale_items = stale_manifest_inputs(pre_mf_p)
        if stale_items and allow_archived_raw_sources:
            raw_src_paths: set[str] = set()
            rec_binds = (pre_mf.get("extra") or {}).get("recording_source_bindings")
            if isinstance(rec_binds, dict):
                for rec_b in rec_binds.values():
                    if not isinstance(rec_b, dict):
                        continue
                    for k_src in ("wbc_source_path", "lfp_source_path"):
                        raw_s = str(rec_b.get(k_src) or "").strip()
                        if raw_s:
                            raw_src_paths.add(raw_s)
                            try:
                                raw_src_paths.add(str(Path(raw_s).expanduser().resolve()))
                            except OSError:
                                pass
            root_prefix = str(root)
            sheet_resolved = str((root.parent / "experiment_sheet.xlsx").resolve())
            filtered_stale: list[dict[str, str]] = []
            for item in stale_items:
                p_str = str(item.get("path") or "")
                is_archived_raw = (
                    item.get("status") == "missing"
                    and p_str in raw_src_paths
                    and not p_str.startswith(root_prefix)
                    and p_str != sheet_resolved
                )
                if not is_archived_raw:
                    filtered_stale.append(item)
            stale_items = filtered_stale
        if stale_items:
            return (
                False,
                "pending_relock",
                "metadata or raw inputs changed since `ephys precheck` (run `ephys precheck` then `ephys resume`)",
                None,
            )
        rec_sh_sha = (pre_mf.get("extra") or {}).get("experiment_sheet_sha256")
        sheet_p = root.parent / "experiment_sheet.xlsx"
        if rec_sh_sha and sheet_p.is_file() and full_sha256(sheet_p) != str(rec_sh_sha):
            return (
                False,
                "pending_relock",
                "experiment_sheet.xlsx modified after `ephys precheck` (run `ephys precheck` then `ephys resume`)",
                None,
            )
    try:
        bundle = load_canonical_bundle(root, verify_hashes=True)
        return True, "locked", "", bundle
    except Exception as exc:
        return False, "pending_relock", str(exc), None
