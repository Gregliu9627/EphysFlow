"""Chunked two-stage closed-loop Channel QC, Band-Aware Artifact Scan & Line-Noise Audit.

Scientific fixes over v1:
1. **DC-offset-removed RMS**: channel RMS is always computed on centered traces
   (`x - median`), so a raw DC offset never masquerades as AC amplitude or hides
   a dead channel.
2. **Band-aware & spike-safe WBC artifact detection**:
   - Wideband WBC is high-pass filtered (>300 Hz) inside each chunk before
     measuring spike-band noise/excursions, preventing slow LFP waves from
     inflating MAD or triggering false WBC masks.
   - Isolated high-SNR single-unit action potentials (0.5–1.5 ms) do NOT trigger
     contact-local artifact masks: finite amplitude excursions require either
     sustained duration (`>= wbc_artifact_min_duration_ms`, default 3.0 ms),
     cross-channel synchrony, ADC rail clipping, or non-finite values.
3. **Chunked streaming + closed-loop channel demotion**:
   - Processes multi-hour recordings chunk-by-chunk without full-array RAM copy.
   - Any channel whose full-recording local bad fraction exceeds
     `closed_loop_max_local_bad_fraction` is automatically demoted in
     `channel_qc_effective.parquet` and removed from the shared artifact voting
     population so one chronically unstable contact cannot erase common time.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy import signal

from .contracts import write_table_pair
from .intervals import (
    intersect_intervals,
    merge_intervals,
    pad_and_clip_intervals,
    subtract_intervals,
    total_interval_duration,
)
from . import neuropixels_qc
from .io import get_traces_in_uV, iter_recording_chunks


def _boolean_runs_to_intervals(
    bad: np.ndarray,
    nonfinite_or_rail: np.ndarray,
    sf: float,
    *,
    min_duration_ms: float,
    merge_gap_ms: float,
    offset_sec: float = 0.0,
) -> list[tuple[float, float]]:
    bad = np.asarray(bad, dtype=bool)
    hard = np.asarray(nonfinite_or_rail, dtype=bool)
    if not bad.any():
        return []
    diff = np.diff(bad.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(diff == 1)
    stops = np.flatnonzero(diff == -1)
    min_frames = max(1, int(round(float(min_duration_ms) / 1000.0 * sf)))
    merge_frames = int(round(float(merge_gap_ms) / 1000.0 * sf))
    intervals: list[tuple[int, int]] = []
    for s, e in zip(starts, stops):
        # Non-finite drops and hard ADC rail clips are always invalid regardless of duration.
        if (e - s) < min_frames and not hard[s:e].any():
            continue
        if intervals and (s - intervals[-1][1]) <= merge_frames:
            intervals[-1] = (intervals[-1][0], int(e))
        else:
            intervals.append((int(s), int(e)))
    return [(offset_sec + s / sf, offset_sec + e / sf) for s, e in intervals]


def _highpass_chunk(sig_2d: np.ndarray, sf: float, cutoff_hz: float = 300.0) -> np.ndarray:
    if sf <= 2.2 * cutoff_hz or sig_2d.shape[0] < 32:
        return sig_2d - np.nanmedian(sig_2d, axis=0, keepdims=True)
    work = np.asarray(sig_2d, dtype=np.float64)
    finite = np.isfinite(work)
    if not finite.all():
        med = np.nanmedian(work, axis=0, keepdims=True)
        med = np.where(np.isfinite(med), med, 0.0)
        work = np.where(finite, work, med)
    sos = signal.butter(2, cutoff_hz / (0.5 * sf), btype="highpass", output="sos")
    out = signal.sosfiltfilt(sos, work, axis=0)
    return np.where(finite, out, np.nan).astype(np.float32)


def compute_channel_qc(
    recording: Any,
    *,
    recording_id: str,
    stream_domain: str = "WBC",
    qc_cfg: dict[str, Any] | None = None,
    contact_geometry: dict | None = None,
    n_sample_windows: int = 8,
    sample_window_sec: float = 2.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 1a: Sampled, DC-removed channel health QC (dead, low_resolution, noisy, usable)."""
    cfg = dict(qc_cfg or {})
    dom = stream_domain.upper()
    sf = float(recording.get_sampling_frequency())
    n_frames = int(recording.get_num_frames(segment_index=0))
    ch_ids = [str(c) for c in recording.get_channel_ids()]
    n_ch = len(ch_ids)
    duration_s = n_frames / sf if sf > 0 else 0.0

    win_frames = min(n_frames, max(16, int(round(sample_window_sec * sf))))
    if n_frames <= win_frames:
        starts = [0]
    else:
        starts = np.linspace(0, n_frames - win_frames, num=max(1, int(n_sample_windows)), dtype=int).tolist()
        starts = sorted(set(starts))

    spike_low_raw = cfg.get("spike_low_hz")
    spike_low_hz = float(300.0 if spike_low_raw is None else spike_low_raw)
    finite_fraction = np.zeros(n_ch, dtype=float)
    stuck_frac = np.ones(n_ch, dtype=float)
    median = np.full(n_ch, np.nan, dtype=float)
    ac_rms = np.full(n_ch, np.nan, dtype=float)
    robust_sd = np.full(n_ch, np.nan, dtype=float)
    hp_sd = np.full(n_ch, np.nan, dtype=float)

    # Process in 64-channel batches so 384-ch x 30 kHz recordings stay <300 MiB RAM with bit-identical stats
    np_mode = cfg.get("neuropixels_adc_mode") if dom == "WBC" else None
    adc_rows = []
    ch_batch = 16 if np_mode else 64
    for c0 in range(0, n_ch, ch_batch):
        c1 = min(n_ch, c0 + ch_batch)
        batch_ids = ch_ids[c0:c1]
        b_len = len(batch_ids)
        chunks: list[np.ndarray] = []
        raw_windows = []
        centered_chunks: list[np.ndarray] = []
        hp_chunks: list[np.ndarray] = []
        for st in starts:
            tr = np.asarray(
                get_traces_in_uV(
                    recording,
                    segment_index=0,
                    start_frame=st,
                    end_frame=st + win_frames,
                    channel_ids=batch_ids,
                ),
                dtype=np.float64,
            )
            if tr.ndim == 1:
                tr = tr[:, None]
            chunks.append(tr)
            if np_mode:
                raw = np.asarray(recording.get_traces(
                    segment_index=0, start_frame=st, end_frame=st+win_frames,
                    channel_ids=recording.get_channel_ids()[c0:c1],
                ))
                raw_windows.append(raw.reshape(tr.shape))
            tr_fin = np.where(np.isfinite(tr), tr, np.nan)
            w_med = np.nanmedian(tr_fin, axis=0, keepdims=True)
            w_med = np.where(np.isfinite(w_med), w_med, 0.0)
            centered_chunks.append(tr_fin - w_med)
            if dom == "WBC" and sf > 2.2 * spike_low_hz and tr.shape[0] >= 64:
                hp_chunks.append(_highpass_chunk(tr, sf, cutoff_hz=spike_low_hz).astype(np.float64))
        if np_mode:
            adc_rows.extend(neuropixels_qc.sample_contacts(raw_windows, chunks, sf))
            del raw_windows
        sample_2d = np.vstack(chunks) if chunks else np.empty((0, b_len), dtype=np.float64)
        del chunks

        finite = np.isfinite(sample_2d)
        finite_fraction[c0:c1] = np.mean(finite, axis=0) if sample_2d.shape[0] else np.zeros(b_len)
        if sample_2d.shape[0] >= 2:
            finite_pairs = finite[1:, :] & finite[:-1, :]
            if np_mode:
                finite_pairs[win_frames-1::win_frames, :] = False
            pair_counts = np.sum(finite_pairs, axis=0)
            rep_counts = np.sum((sample_2d[1:, :] == sample_2d[:-1, :]) & finite_pairs, axis=0)
            stuck_frac[c0:c1] = np.divide(rep_counts, pair_counts, out=np.ones(b_len, dtype=float), where=pair_counts > 0)
        else:
            stuck_frac[c0:c1] = np.ones(b_len, dtype=float)

        sig_stats = np.where(finite, sample_2d, np.nan)
        median[c0:c1] = np.nanmedian(sig_stats, axis=0)
        del sample_2d, finite, sig_stats

        # Center each sampled window individually before pooling so slow multi-hour DC drift
        # does not inflate AC RMS or create artificial jump seams across disjoint windows.
        centered = np.vstack(centered_chunks) if centered_chunks else np.empty((0, b_len), dtype=np.float64)
        del centered_chunks
        ac_rms[c0:c1] = np.sqrt(np.nanmean(centered ** 2, axis=0)) if centered.shape[0] else np.full(b_len, np.nan)
        mad_b = np.nanmedian(np.abs(centered), axis=0) if centered.shape[0] else np.full(b_len, np.nan)
        del centered
        robust_sd[c0:c1] = mad_b / 0.6744897501960817

        # Also measure per-window spike-band MAD for WBC so LFP slow waves do not distort WBC noise floor
        if hp_chunks:
            hp = np.vstack(hp_chunks)
            del hp_chunks
            hp_med = np.nanmedian(hp, axis=0)
            hp_sd[c0:c1] = np.nanmedian(np.abs(hp - hp_med[None, :]), axis=0) / 0.6744897501960817
            del hp
        else:
            hp_sd[c0:c1] = robust_sd[c0:c1].copy()

    dead_abs = cfg.get("dead_rms_absolute")
    min_plausible_raw = cfg.get("min_plausible_median_rms_uv", 0.35)
    min_plausible_uv = (
        float(min_plausible_raw)
        if (min_plausible_raw is not None and str(min_plausible_raw).strip() != "")
        else 0.0
    )
    max_stuck = float(
        cfg.get("wbc_max_stuck_sample_fraction", 0.10)
        if dom == "WBC"
        else cfg.get("lfp_max_stuck_sample_fraction", 0.35)
    )
    wbc_rel_stuck_min = float(cfg.get("wbc_relative_stuck_min_fraction", 0.05))
    wbc_rel_stuck_mult = float(cfg.get("wbc_relative_stuck_multiplier", 10.0))
    profile = str(cfg.get("profile", "standard")).lower()
    min_rms_ratio = float(cfg.get("min_rms_ratio", 0.2))
    max_rms_ratio = float(cfg.get("max_rms_ratio", 5.0))
    std_min_mad_ratio = float(cfg.get("standard_min_robust_rms_ratio", 0.10))
    std_max_mad_ratio = float(cfg.get("standard_max_robust_rms_ratio", 12.0))

    valid_rms = ac_rms[np.isfinite(ac_rms) & (ac_rms > 0)]
    median_rms = float(np.median(valid_rms)) if valid_rms.size else float("nan")
    scale_suspect = bool(
        min_plausible_uv > 0.0 and math.isfinite(median_rms) and 0.0 < median_rms < min_plausible_uv
    )
    scale_warning_msg = ""
    if scale_suspect:
        scale_warning_msg = (
            f"{recording_id} ({dom}): median channel AC RMS is {median_rms:.4g} uV "
            f"(< {min_plausible_uv:g} uV); traces appear scaled in mV or V instead of uV. "
            "Verify recording gain_to_uV (or set qc.min_plausible_median_rms_uv=null for dimensionless arrays)."
        )
        warnings.warn(scale_warning_msg, UserWarning, stacklevel=2)
    valid_rsd = robust_sd[np.isfinite(robust_sd) & (robust_sd > 0)]
    median_rsd = float(np.median(valid_rsd)) if valid_rsd.size else float("nan")
    valid_hpsd = hp_sd[np.isfinite(hp_sd) & (hp_sd > 0)]
    median_hpsd = float(np.median(valid_hpsd)) if valid_hpsd.size else float("nan")

    # Breakdown-resistant live-channel reference for low-RMS dead-wire detection:
    # exclude open-circuit high-hum wires first, then take the 75th percentile so up to
    # ~50%+ dead headstage banks cannot depress the reference median into the ~2 uV floor.
    if valid_rsd.size and math.isfinite(median_rsd) and median_rsd > 0.0:
        non_hum_rsd = valid_rsd[valid_rsd <= std_max_mad_ratio * median_rsd]
        if non_hum_rsd.size == 0:
            non_hum_rsd = valid_rsd
        ref_low_rsd = float(np.percentile(non_hum_rsd, 75.0))
    else:
        ref_low_rsd = median_rsd

    if valid_hpsd.size and math.isfinite(median_hpsd) and median_hpsd > 0.0:
        non_hum_hpsd = valid_hpsd[valid_hpsd <= std_max_mad_ratio * median_hpsd]
        if non_hum_hpsd.size == 0:
            non_hum_hpsd = valid_hpsd
        ref_low_hpsd = float(np.percentile(non_hum_hpsd, 75.0))
    else:
        ref_low_hpsd = median_hpsd

    if np_mode:
        neuropixels_qc.annotate(adc_rows, ch_ids, contact_geometry or {}, np_mode, sf)
    wbc_stuck_p25 = float("nan")
    if dom == "WBC" and n_ch >= 4:
        fin_st = stuck_frac[np.isfinite(stuck_frac) & (finite_fraction >= 0.999)]
        if fin_st.size >= 4:
            wbc_stuck_p25 = float(np.percentile(fin_st, 25.0))

    rows: list[dict[str, Any]] = []
    for i, cid in enumerate(ch_ids):
        rms_val = float(ac_rms[i])
        sd_val = float(robust_sd[i])
        hp_sd_val = float(hp_sd[i])
        fin_val = float(finite_fraction[i])
        st_val = float(stuck_frac[i])
        ratio = (rms_val / median_rms) if (math.isfinite(median_rms) and median_rms > 0 and math.isfinite(rms_val)) else float("nan")
        mad_ratio = (sd_val / median_rsd) if (math.isfinite(median_rsd) and median_rsd > 0 and math.isfinite(sd_val)) else float("nan")
        hp_mad_ratio = (hp_sd_val / median_hpsd) if (math.isfinite(median_hpsd) and median_hpsd > 0 and math.isfinite(hp_sd_val)) else mad_ratio

        reasons: list[str] = []
        if not math.isfinite(rms_val) or not math.isfinite(sd_val) or sd_val <= np.finfo(float).eps:
            reasons.append("flat_or_zero_mad")
        if dead_abs is not None and math.isfinite(rms_val) and rms_val < float(dead_abs):
            reasons.append("dead_below_absolute_rms")
        if scale_suspect and math.isfinite(rms_val) and rms_val < min_plausible_uv:
            reasons.append("sub_microvolt_scale_suspect")
        is_rel_stuck_outlier = (
            dom == "WBC"
            and n_ch >= 4
            and wbc_rel_stuck_min > 0.0
            and wbc_rel_stuck_mult > 1.0
            and math.isfinite(wbc_stuck_p25)
            and wbc_stuck_p25 < 0.01
            and st_val >= max(wbc_rel_stuck_min, wbc_rel_stuck_mult * wbc_stuck_p25)
        )
        adc = adc_rows[i] if np_mode else {}
        exception = np_mode and neuropixels_qc.decide(adc, st_val, wbc_stuck_p25, is_rel_stuck_outlier, max_stuck)
        if (st_val >= max_stuck and not exception) or is_rel_stuck_outlier:
            reasons.append("excess_stuck_samples")
        if fin_val < 0.999:
            reasons.append("nonfinite_samples")
        if profile == "conservative":
            if math.isfinite(ratio) and ratio < min_rms_ratio:
                reasons.append("low_rms_outlier")
            if math.isfinite(ratio) and ratio > max_rms_ratio:
                reasons.append("high_rms_outlier")
        elif n_ch >= 4 and math.isfinite(mad_ratio):
            # In standard profile, reject chronically broken open-circuit hum wires or shorted/unplugged dead wires
            # via stationary baseline MAD ratio (using both broadband and spike-band MAD against the non-hum
            # upper-quartile live reference so low-LFP brain regions with normal spike-band noise are not dropped,
            # while whole dead headstage banks cannot pull down the reference threshold).
            low_mad_ratio = (
                (sd_val / ref_low_rsd)
                if (math.isfinite(ref_low_rsd) and ref_low_rsd > 0 and math.isfinite(sd_val))
                else mad_ratio
            )
            low_hp_mad_ratio = (
                (hp_sd_val / ref_low_hpsd)
                if (math.isfinite(ref_low_hpsd) and ref_low_hpsd > 0 and math.isfinite(hp_sd_val))
                else low_mad_ratio
            )
            low_both = low_mad_ratio < std_min_mad_ratio and (not math.isfinite(low_hp_mad_ratio) or low_hp_mad_ratio < std_min_mad_ratio)
            high_any = mad_ratio > std_max_mad_ratio or (math.isfinite(hp_mad_ratio) and hp_mad_ratio > std_max_mad_ratio)
            if low_both:
                reasons.append("low_rms_outlier")
            elif high_any:
                reasons.append("high_rms_outlier")

        if np_mode and any(r != "excess_stuck_samples" for r in reasons):
            adc.update(adc_exception_candidate=False, adc_exception_applied=False)
        if any(r in {"flat_or_zero_mad", "dead_below_absolute_rms"} for r in reasons):
            label = "dead"
        elif "sub_microvolt_scale_suspect" in reasons:
            label = "scale_suspect"
        elif "excess_stuck_samples" in reasons:
            label = "low_resolution"
        elif any(r in {"high_rms_outlier", "nonfinite_samples"} for r in reasons):
            label = "noisy"
        elif "low_rms_outlier" in reasons:
            label = "low_rms"
        else:
            label = "usable"

        rows.append(
            {
                "recording_id": str(recording_id),
                "stream_id": dom,
                "channel_id": cid,
                "dc_median": float(median[i]) if math.isfinite(float(median[i])) else np.nan,
                "ac_rms": rms_val,
                "robust_sd": sd_val,
                "band_robust_sd": hp_sd_val,
                "rms_ratio_to_median": ratio,
                "finite_fraction": fin_val,
                "stuck_sample_fraction": st_val,
                **adc,
                "qc_label": label,
                "is_usable": bool(label == "usable"),
                "qc_reason": ";".join(reasons) if reasons else "pass",
            }
        )

    qc_df = pd.DataFrame(rows)
    n_usable = int(qc_df["is_usable"].sum()) if not qc_df.empty else 0
    summary: dict[str, Any] = {
        "recording_id": str(recording_id),
        "stream_id": dom,
        "sampling_rate_hz": sf,
        "duration_s": duration_s,
        "n_channels": n_ch,
        "n_usable_initial": n_usable,
        "qc_profile": profile,
        "unit_scale_suspect": scale_suspect,
    }
    if np_mode:
        summary.update(neuropixels_adc_mode=np_mode,
                       n_adc_candidates=sum(int(d["adc_exception_candidate"]) for d in adc_rows),
                       n_adc_exceptions=sum(int(d["adc_exception_applied"]) for d in adc_rows),
                       n_channel_warnings=sum(bool(d["channel_warning"]) for d in adc_rows))
    if scale_warning_msg:
        summary["unit_scale_warning"] = scale_warning_msg
    return qc_df, summary


def scan_artifacts_closed_loop(
    recording: Any,
    channel_qc: pd.DataFrame,
    *,
    recording_id: str,
    stream_domain: str = "WBC",
    qc_cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Stage 1b: Chunked full-recording band-aware artifact scan with closed-loop bad-channel demotion."""
    cfg = dict(qc_cfg or {})
    dom = stream_domain.upper()
    sf = float(recording.get_sampling_frequency())
    n_frames = int(recording.get_num_frames(segment_index=0))
    duration_s = n_frames / sf if sf > 0 else 0.0
    chunk_sec = float(cfg.get("chunk_duration_sec", 10.0))

    def _coerce_usable_bool_series(raw_s: pd.Series) -> pd.Series:
        out_b: list[bool] = []
        for val in raw_s.tolist():
            if val is None or pd.isna(val):
                out_b.append(False)
            elif isinstance(val, (bool, np.bool_)):
                out_b.append(bool(val))
            elif isinstance(val, (int, np.integer, float, np.floating)):
                fv = float(val)
                out_b.append(bool(np.isfinite(fv) and fv != 0.0))
            else:
                out_b.append(str(val).strip().lower() in {"true", "1", "yes", "t", "y"})
        return pd.Series(out_b, index=raw_s.index, dtype=bool)

    qc_eff = channel_qc.copy()
    qc_eff["is_usable"] = _coerce_usable_bool_series(qc_eff["is_usable"])
    usable_df = qc_eff.loc[qc_eff["is_usable"]].copy()
    usable_df["channel_id"] = usable_df["channel_id"].astype(str)
    usable_ids = usable_df["channel_id"].tolist()
    if not usable_ids:
        raise RuntimeError(f"{recording_id} ({dom}): zero usable channels after Stage 1a QC; cannot estimate artifact masks.")

    def _safe_pos_sd(raw_val: Any) -> float:
        try:
            fv = float(raw_val)
            return max(fv, 1e-6) if np.isfinite(fv) else 1e-6
        except (TypeError, ValueError):
            return 1e-6

    baseline_sd = usable_df.set_index("channel_id")["band_robust_sd"].to_dict()
    sd_vec = np.asarray([_safe_pos_sd(baseline_sd.get(cid)) for cid in usable_ids], dtype=np.float32)
    bb_sd_map = usable_df.set_index("channel_id")["robust_sd"].to_dict()
    bb_sd_vec = np.asarray([_safe_pos_sd(bb_sd_map.get(cid)) for cid in usable_ids], dtype=np.float32)
    bb_med_map = usable_df.set_index("channel_id")["dc_median"].to_dict()
    bb_med_vec = np.asarray(
        [
            float(bb_med_map[cid]) if (cid in bb_med_map and pd.notna(bb_med_map[cid]) and np.isfinite(float(bb_med_map[cid]))) else 0.0
            for cid in usable_ids
        ],
        dtype=np.float32,
    )
    if "stuck_sample_fraction" in usable_df.columns:
        stuck_map = usable_df.set_index("channel_id")["stuck_sample_fraction"].to_dict()
        quantized_ch_vec = np.asarray(
            [
                bool(pd.notna(stuck_map.get(cid, 0.0)) and np.isfinite(float(stuck_map.get(cid, 0.0))) and float(stuck_map.get(cid, 0.0)) >= 0.01)
                for cid in usable_ids
            ],
            dtype=bool,
        )
    else:
        quantized_ch_vec = np.zeros(len(usable_ids), dtype=bool)

    if dom == "WBC":
        z_thresh = float(cfg.get("wbc_artifact_z", 10.0))
        min_dur_ms = float(cfg.get("wbc_artifact_min_duration_ms", 3.0))
        merge_gap_ms = float(cfg.get("wbc_artifact_merge_gap_ms", 50.0))
        min_ch = int(cfg.get("wbc_shared_min_channels", 2))
        min_frac = float(cfg.get("wbc_shared_min_fraction", 0.25))
    else:
        z_thresh = float(cfg.get("lfp_artifact_z", 7.0))
        min_dur_ms = float(cfg.get("lfp_artifact_min_duration_ms", 5.0))
        merge_gap_ms = float(cfg.get("lfp_artifact_merge_gap_ms", 100.0))
        min_ch = int(cfg.get("lfp_shared_min_channels", 2))
        min_frac = float(cfg.get("lfp_shared_min_fraction", 0.25))

    pad_s = float(cfg.get("mask_padding_sec", 0.5))
    demote_bad_frac = float(cfg.get("closed_loop_max_local_bad_fraction", 0.05))
    demote_drift_frac = float(cfg.get("closed_loop_max_noise_drift_fraction", 0.25))

    # Pass 1: Collect per-channel raw artifact intervals & chunk-level noise drift lazily.
    # Boundary-touching runs (touching frame 0 or frame end of a chunk) are preserved before
    # `min_duration_ms` filtering so short artifacts straddling a chunk boundary (e.g., 4 ms + 4 ms
    # across a 10 s boundary when min_duration_ms=5 ms) are merged BEFORE duration gating!
    per_ch_raw_intervals: dict[str, list[tuple[float, float]]] = {cid: [] for cid in usable_ids}
    per_ch_boundary_runs: dict[str, list[tuple[float, float, bool]]] = {cid: [] for cid in usable_ids}
    per_ch_hard_intervals: dict[str, list[tuple[float, float]]] = {cid: [] for cid in usable_ids}
    per_ch_hard_boundary_runs: dict[str, list[tuple[float, float, bool]]] = {cid: [] for cid in usable_ids}
    per_ch_bb_boundary_runs: dict[str, list[tuple[float, float]]] = {cid: [] for cid in usable_ids}
    per_ch_drift_frames: dict[str, int] = {cid: 0 for cid in usable_ids}
    drift_chunk_records: list[tuple[int, frozenset[str]]] = []
    total_drift_frames = 0
    n_chunks = 0
    min_drift_chunk_frames = max(64, int(round(0.5 * sf)))
    spike_low_raw = cfg.get("spike_low_hz")
    spike_low_hz = float(300.0 if spike_low_raw is None else spike_low_raw)
    min_frozen_rail_samples = max(32, int(round(0.025 * sf)))

    # To keep memory bounded even on 384ch x 2h, store intervals per channel rather than full boolean matrices
    raw_shared_intervals: list[tuple[float, float]] = []
    shared_boundary_runs: list[tuple[float, float, bool]] = []
    n_usable = len(usable_ids)
    min_shared = 1 if n_usable == 1 else min(n_usable, max(min_ch, int(math.ceil(min_frac * n_usable)), 2))
    min_samples_dur = max(1, int(round((float(min_dur_ms) / 1000.0) * sf)))
    min_bb_frames = max(1, int(round(0.010 * sf)))

    def _split_chunk_runs(
        mask_1d: np.ndarray,
        hard_1d: np.ndarray,
        offset_sec: float,
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float, bool]]]:
        m = np.asarray(mask_1d, dtype=bool)
        h = np.asarray(hard_1d, dtype=bool)
        n_c = int(m.size)
        if n_c == 0 or not m.any():
            return [], []
        d_m = np.diff(m.astype(np.int8), prepend=0, append=0)
        starts_m = np.flatnonzero(d_m == 1)
        stops_m = np.flatnonzero(d_m == -1)
        interior_kept: list[tuple[float, float]] = []
        boundary_kept: list[tuple[float, float, bool]] = []
        for s_i, e_i in zip(starts_m, stops_m):
            is_hard = bool(h[s_i:e_i].any())
            s_t = offset_sec + s_i / sf
            e_t = offset_sec + e_i / sf
            if s_i == 0 or e_i == n_c:
                boundary_kept.append((s_t, e_t, is_hard))
            elif (e_i - s_i) >= min_samples_dur or is_hard:
                interior_kept.append((s_t, e_t))
        return interior_kept, boundary_kept

    def _finalize_boundary_runs(
        runs: list[tuple[float, float, bool]],
        min_dur_s: float,
    ) -> list[tuple[float, float]]:
        if not runs:
            return []
        ordered = sorted(runs, key=lambda x: (x[0], x[1]))
        adj_tol = 1.5 / sf
        merged_b: list[list[Any]] = [[ordered[0][0], ordered[0][1], ordered[0][2]]]
        for s_t, e_t, is_h in ordered[1:]:
            if s_t <= merged_b[-1][1] + adj_tol:
                merged_b[-1][1] = max(merged_b[-1][1], e_t)
                merged_b[-1][2] = bool(merged_b[-1][2] or is_h)
            else:
                merged_b.append([s_t, e_t, is_h])
        return [
            (float(s_t), float(e_t))
            for s_t, e_t, is_h in merged_b
            if is_h or (float(e_t) - float(s_t)) >= min_dur_s - 0.5 / sf
        ]

    # Track cross-chunk flat-top rail saturation state per channel: (value, run_len_samples, start_s)
    rail_tail_state: list[tuple[float, int, float] | None] = [None] * n_usable
    longest_run = np.zeros(n_usable, dtype=int)

    def _sweep_shared_intervals(
        intervals_by_ch: dict[str, list[tuple[float, float]]],
        cids: list[str],
        min_k: int,
        *,
        min_duration_s: float = 0.0,
    ) -> list[tuple[float, float]]:
        pts: list[tuple[float, int]] = []
        for c_id in cids:
            # Ensure per-channel intervals are disjoint before sweep-line counting
            for s_v, e_v in merge_intervals(intervals_by_ch.get(c_id, ()), min_gap_s=1.5 / sf):
                pts.append((s_v, 1))
                pts.append((e_v, -1))
        if not pts:
            return []
        # Process -1 (close) before +1 (open) at identical timestamps so abutting intervals don't double-count
        pts.sort(key=lambda item: (item[0], item[1]))
        active_cnt = 0
        seg_s: float | None = None
        out_ivs: list[tuple[float, float]] = []
        dur_gate = max(0.0, float(min_duration_s) - 0.5 / sf)
        for t_v, delta_v in pts:
            prev_cnt = active_cnt
            active_cnt += delta_v
            if prev_cnt < min_k <= active_cnt:
                seg_s = t_v
            elif prev_cnt >= min_k > active_cnt and seg_s is not None:
                if (t_v - seg_s) >= dur_gate and t_v > seg_s:
                    out_ivs.append((seg_s, t_v))
                seg_s = None
        return out_ivs

    for start_f, end_f, chunk in iter_recording_chunks(
        recording, chunk_duration_sec=chunk_sec, channel_ids=usable_ids, return_scaled=True
    ):
        n_chunks += 1
        offset_s = start_f / sf
        n_c_len = int(chunk.shape[0])
        finite = np.isfinite(chunk)

        # Per-chunk local median (supports DC-coupled Neuropixels 2.0 polarization drift without false blanking!)
        chunk_bb_med = np.nanmedian(np.where(finite, chunk, np.nan), axis=0)
        chunk_bb_med = np.where(np.isfinite(chunk_bb_med), chunk_bb_med, bb_med_vec).astype(np.float32)

        # Detect flat-top rail saturation (>= 8 consecutive identical finite samples at extreme excursion >=3.5 SD,
        # OR frozen digital packet >= max(32 samples, 25 ms)), preventing 10-bit quantized theta crests from tripping rail!
        rail = np.zeros_like(finite, dtype=bool)
        if n_c_len >= 1:
            same = (chunk[1:, :] == chunk[:-1, :]) & finite[1:, :] & finite[:-1, :] if n_c_len >= 2 else np.zeros((0, n_usable), dtype=bool)
            for ci, cid in enumerate(usable_ids):
                sd_ref_ci = max(float(bb_sd_vec[ci]), 1e-6)
                med_ci = float(chunk_bb_med[ci])
                is_q_ci = bool(quantized_ch_vec[ci])
                if n_c_len >= 2 and same[:, ci].any():
                    d = np.diff(same[:, ci].astype(np.int8), prepend=0, append=0)
                    rs = np.flatnonzero(d == 1)
                    re_ = np.flatnonzero(d == -1)
                    lengths = re_ - rs + 1
                    longest_run[ci] = max(longest_run[ci], int(lengths.max()))
                    # Iterate only over possible rails, not millions of ordinary ADC repeats.
                    for r0, r1 in zip(rs[lengths >= 8], re_[lengths >= 8]):
                        run_len = int(r1 - r0) + 1
                        if run_len >= 8:
                            val_r = float(chunk[r0, ci])
                            if (not is_q_ci) or run_len >= min_frozen_rail_samples or abs(val_r - med_ci) >= 3.5 * sd_ref_ci:
                                rail[r0 : min(n_c_len, r1 + 1), ci] = True

                # Cross-chunk flat-top carry-over
                col_c = chunk[:, ci]
                fin_c = finite[:, ci]
                prev_st = rail_tail_state[ci]
                head_len = 0
                if prev_st is not None and bool(fin_c[0]) and float(col_c[0]) == prev_st[0]:
                    eq_mask = fin_c & (col_c == prev_st[0])
                    mismatch_idx = np.flatnonzero(~eq_mask)
                    head_len = int(mismatch_idx[0]) if mismatch_idx.size else n_c_len
                    total_flat = prev_st[1] + head_len
                    longest_run[ci] = max(longest_run[ci], total_flat)
                    if total_flat >= 8 and (
                        (not is_q_ci)
                        or total_flat >= min_frozen_rail_samples
                        or abs(float(prev_st[0]) - med_ci) >= 3.5 * sd_ref_ci
                    ):
                        rail[:head_len, ci] = True
                        span_r = (prev_st[2], offset_s + head_len / sf)
                        per_ch_raw_intervals[cid].append(span_r)
                        per_ch_hard_intervals[cid].append(span_r)

                # Update tail constant run for the next chunk
                if bool(fin_c[-1]):
                    tail_val = float(col_c[-1])
                    eq_tail = fin_c & (col_c == tail_val)
                    non_eq_tail = np.flatnonzero(~eq_tail)
                    tail_start_idx = int(non_eq_tail[-1] + 1) if non_eq_tail.size else 0
                    tail_len = n_c_len - tail_start_idx
                    if tail_start_idx == 0 and prev_st is not None and prev_st[0] == tail_val:
                        rail_tail_state[ci] = (tail_val, prev_st[1] + tail_len, prev_st[2])
                    else:
                        rail_tail_state[ci] = (tail_val, tail_len, offset_s + tail_start_idx / sf)
                else:
                    rail_tail_state[ci] = None

        # Band-aware excursion detection
        use_hp = bool(dom == "WBC" and sf > 2.2 * spike_low_hz and chunk.shape[0] >= 64)
        if use_hp:
            det_sig = _highpass_chunk(chunk, sf, cutoff_hz=spike_low_hz)
        else:
            det_sig = chunk - chunk_bb_med[None, :]
        det_sd_vec = sd_vec if (use_hp or dom != "WBC") else bb_sd_vec

        if n_c_len >= min_drift_chunk_frames:
            total_drift_frames += n_c_len
            chunk_mad = np.nanmedian(np.abs(np.where(finite, det_sig, np.nan)), axis=0) / 0.6744897501960817
            chunk_drifted: list[str] = []
            for ci, cid in enumerate(usable_ids):
                if np.isfinite(chunk_mad[ci]) and det_sd_vec[ci] > 0:
                    if abs(float(chunk_mad[ci]) - float(det_sd_vec[ci])) / float(det_sd_vec[ci]) > 0.50:
                        per_ch_drift_frames[cid] += n_c_len
                        chunk_drifted.append(cid)
            if chunk_drifted:
                drift_chunk_records.append((n_c_len, frozenset(chunk_drifted)))

        abs_z = np.abs(det_sig) / det_sd_vec[None, :]
        hard_bad = (~finite) | rail
        per_ch_bad = hard_bad | (abs_z >= z_thresh)
        # For wideband WBC, also catch sustained broadband step/motion/perfusion excursions
        # (>= 10 ms at >= max(z_thresh, 12) robust SD relative to per-chunk local median so slow DC drift
        # on DC-coupled Neuropixels 2.0 never blanks clean recordings!).
        bb_bad_sustained = np.zeros_like(per_ch_bad, dtype=bool)
        if dom == "WBC":
            bb_z = np.abs(chunk - chunk_bb_med[None, :]) / bb_sd_vec[None, :]
            bb_raw_bad = bb_z >= max(z_thresh, 12.0)
            n_ch_len = int(chunk.shape[0])
            for ci, cid in enumerate(usable_ids):
                if bb_raw_bad[:, ci].any():
                    d_bb = np.diff(bb_raw_bad[:, ci].astype(np.int8), prepend=0, append=0)
                    for r0, r1 in zip(np.flatnonzero(d_bb == 1), np.flatnonzero(d_bb == -1)):
                        if (r1 - r0) >= min_bb_frames:
                            bb_bad_sustained[r0:r1, ci] = True
                        if r0 == 0 or r1 == n_ch_len:
                            per_ch_bb_boundary_runs[cid].append((offset_s + r0 / sf, offset_s + r1 / sf))
            per_ch_bad = per_ch_bad | bb_bad_sustained

        # Track per-channel sustained artifact runs & sub-threshold hard_bad (NaN/rail) runs
        for ci, cid in enumerate(usable_ids):
            if per_ch_bad[:, ci].any():
                int_ivs, bnd_ivs = _split_chunk_runs(per_ch_bad[:, ci], hard_bad[:, ci], offset_s)
                if int_ivs:
                    per_ch_raw_intervals[cid].extend(int_ivs)
                if bnd_ivs:
                    per_ch_boundary_runs[cid].extend(bnd_ivs)
            if hard_bad[:, ci].any():
                h_int, h_bnd = _split_chunk_runs(hard_bad[:, ci], hard_bad[:, ci], offset_s)
                if h_int:
                    per_ch_hard_intervals[cid].extend(h_int)
                if h_bnd:
                    per_ch_hard_boundary_runs[cid].extend(h_bnd)

        # Shared voting across currently usable channels
        shared_bad = np.sum(per_ch_bad, axis=1) >= min_shared
        shared_hard = np.sum(hard_bad, axis=1) >= min_shared if n_usable > 1 else hard_bad[:, 0]
        if shared_bad.any():
            s_int, s_bnd = _split_chunk_runs(shared_bad, shared_hard, offset_s)
            if s_int:
                raw_shared_intervals.extend(s_int)
            if s_bnd:
                shared_boundary_runs.extend(s_bnd)

    # Finalize chunk-boundary candidate runs across chunk edges BEFORE applying min_duration_ms
    min_dur_s_eff = float(min_dur_ms) / 1000.0
    for cid in usable_ids:
        if per_ch_boundary_runs[cid]:
            per_ch_raw_intervals[cid].extend(_finalize_boundary_runs(per_ch_boundary_runs[cid], min_dur_s_eff))
        if per_ch_hard_boundary_runs[cid]:
            per_ch_hard_intervals[cid].extend(_finalize_boundary_runs(per_ch_hard_boundary_runs[cid], 0.0))
        if per_ch_bb_boundary_runs[cid]:
            bb_merged = merge_intervals(per_ch_bb_boundary_runs[cid], min_gap_s=1.5 / sf)
            per_ch_raw_intervals[cid].extend(
                [(s_t, e_t) for s_t, e_t in bb_merged if (e_t - s_t) >= 0.010 - 0.5 / sf]
            )
    if shared_boundary_runs:
        raw_shared_intervals.extend(_finalize_boundary_runs(shared_boundary_runs, min_dur_s_eff))

    # Preserve pre-merge_gap finalized per-channel intervals for exact chunk-size-invariant shared voting!
    per_ch_unmerged: dict[str, list[tuple[float, float]]] = {
        cid: merge_intervals(per_ch_raw_intervals[cid], min_gap_s=1.5 / sf) for cid in usable_ids
    }
    per_ch_hard_unmerged: dict[str, list[tuple[float, float]]] = {
        cid: merge_intervals(per_ch_hard_intervals[cid], min_gap_s=1.5 / sf) for cid in usable_ids
    }
    raw_shared_intervals.extend(
        _sweep_shared_intervals(per_ch_unmerged, usable_ids, min_shared, min_duration_s=min_dur_s_eff)
    )
    raw_shared_intervals.extend(
        _sweep_shared_intervals(per_ch_hard_unmerged, usable_ids, min_shared, min_duration_s=0.0)
    )
    shared_merged = merge_intervals(raw_shared_intervals, min_gap_s=merge_gap_ms / 1000.0)

    # Closed-loop channel demotion: iteratively evaluate CONTACT-UNIQUE local bad fraction
    # against a strict MAJORITY-quorum shared-event exemption mask (`maj_k = max(2, n_active // 2 + 1)`)
    # using O(|M| + |S|) interval intersection so paired/overlapping broken contacts cannot immunize
    # each other while genuine stream-wide movement artifacts (>50% of contacts) never mass-demote!
    demoted_ids: list[str] = []
    local_bad_frac_map: dict[str, float] = {}
    unique_bad_frac_map: dict[str, float] = {}
    noise_drift_frac_map: dict[str, float] = {}
    merged_ch_map: dict[str, list[tuple[float, float]]] = {}
    for cid in usable_ids:
        merged_ch = merge_intervals(per_ch_unmerged[cid], min_gap_s=merge_gap_ms / 1000.0)
        per_ch_raw_intervals[cid] = merged_ch
        merged_ch_map[cid] = merged_ch
        local_bad_frac_map[cid] = total_interval_duration(merged_ch) / duration_s if duration_s > 0 else 0.0
        noise_drift_frac_map[cid] = (per_ch_drift_frames[cid] / float(total_drift_frames)) if total_drift_frames > 0 else 0.0

    def _compute_exempt_majority(ch_pool: Sequence[str]) -> list[tuple[float, float]]:
        n_pool = len(ch_pool)
        if n_pool < 2:
            return []
        maj_k = min(n_pool, max(2, (n_pool // 2) + 1))
        raw_maj = _sweep_shared_intervals(per_ch_unmerged, ch_pool, maj_k, min_duration_s=min_dur_s_eff)
        raw_maj.extend(_sweep_shared_intervals(per_ch_hard_unmerged, ch_pool, maj_k, min_duration_s=0.0))
        return merge_intervals(raw_maj, min_gap_s=merge_gap_ms / 1000.0)

    def _unique_frac_fast(merged_ch: list[tuple[float, float]], exempt_iv: list[tuple[float, float]]) -> float:
        if duration_s <= 0.0 or not merged_ch:
            return 0.0
        tot_c = total_interval_duration(merged_ch)
        if not exempt_iv:
            return tot_c / duration_s
        ov = total_interval_duration(intersect_intervals(merged_ch, exempt_iv))
        return max(0.0, tot_c - ov) / duration_s

    def _unique_drift_fracs(ch_pool: Sequence[str]) -> dict[str, float]:
        if total_drift_frames <= 0 or not ch_pool:
            return {c: 0.0 for c in ch_pool}
        n_pool = len(ch_pool)
        pool_set = frozenset(ch_pool)
        maj_k = min(n_pool, max(2, (n_pool // 2) + 1)) if n_pool >= 2 else 2
        u_frames: dict[str, int] = {c: 0 for c in ch_pool}
        for c_len, d_set in drift_chunk_records:
            active_d = d_set & pool_set
            if active_d and len(active_d) < maj_k:
                for cid_d in active_d:
                    u_frames[cid_d] += c_len
        denom_df = float(total_drift_frames)
        return {c: u_frames[c] / denom_df for c in ch_pool}

    unique_drift_frac_map: dict[str, float] = {}
    if dom == "WBC" and "adc_exception_applied" in qc_eff:
        hold = dict(zip(usable_ids, np.maximum(1, longest_run) * 1000.0 / sf))
        qc_eff["full_scan_max_hold_ms"] = qc_eff.channel_id.astype(str).map(hold)
        frozen = qc_eff.full_scan_max_hold_ms.ge(.5)
        warnings = qc_eff.channel_warning.fillna("").astype(str)
        qc_eff.loc[frozen, "channel_warning"] = (warnings[frozen] + ";full_scan_hold").str.strip(";")
        revoke = frozen & qc_eff.adc_exception_applied
        demoted_ids.extend(qc_eff.loc[revoke, "channel_id"].astype(str))
    active_ids = [cid for cid in usable_ids if cid not in demoted_ids]
    if not active_ids:
        raise ValueError("No usable contacts after full-scan digital hold checks")
    while len(active_ids) > 1:
        exempt_cur = _compute_exempt_majority(active_ids)
        u_drift_cur = _unique_drift_fracs(active_ids)
        round_cands: list[tuple[float, float, float, str]] = []
        for cid in active_ids:
            u_frac = _unique_frac_fast(merged_ch_map[cid], exempt_cur)
            d_frac = u_drift_cur[cid]
            if u_frac > demote_bad_frac or d_frac > demote_drift_frac:
                sev_score = max(
                    u_frac / max(demote_bad_frac, 1e-6),
                    d_frac / max(demote_drift_frac, 1e-6),
                )
                round_cands.append((sev_score, u_frac, d_frac, cid))
        if not round_cands:
            break
        # Demote the worst contact each pass and re-evaluate majority exemption on remaining contacts
        round_cands.sort(key=lambda tup: (-tup[0], tup[3]))
        _, worst_u_frac, worst_d_frac, worst_cid = round_cands[0]
        demoted_ids.append(worst_cid)
        unique_bad_frac_map[worst_cid] = worst_u_frac
        unique_drift_frac_map[worst_cid] = worst_d_frac
        active_ids.remove(worst_cid)

    final_exempt = _compute_exempt_majority(active_ids)
    final_u_drift = _unique_drift_fracs(active_ids)
    for cid in active_ids:
        unique_bad_frac_map[cid] = _unique_frac_fast(merged_ch_map[cid], final_exempt)
        unique_drift_frac_map[cid] = final_u_drift[cid]

    qc_eff["full_scan_local_bad_fraction"] = qc_eff["channel_id"].astype(str).map(local_bad_frac_map).fillna(np.nan)
    qc_eff["full_scan_unique_bad_fraction"] = qc_eff["channel_id"].astype(str).map(unique_bad_frac_map).fillna(np.nan)
    qc_eff["full_scan_noise_drift_fraction"] = qc_eff["channel_id"].astype(str).map(noise_drift_frac_map).fillna(np.nan)
    qc_eff["full_scan_unique_noise_drift_fraction"] = qc_eff["channel_id"].astype(str).map(unique_drift_frac_map).fillna(np.nan)
    qc_eff["demoted_by_artifact_scan"] = qc_eff["channel_id"].astype(str).isin(set(demoted_ids))
    if demoted_ids:
        dem_mask = qc_eff["demoted_by_artifact_scan"]
        qc_eff.loc[dem_mask, "is_usable"] = False
        if "qc_label" in qc_eff.columns:
            qc_eff["qc_label"] = qc_eff["qc_label"].astype(object).where(qc_eff["qc_label"].notna(), "").astype(str)
        qc_eff.loc[dem_mask, "qc_label"] = "demoted_artifact_scan"
        if "qc_reason" in qc_eff.columns:
            qc_eff["qc_reason"] = qc_eff["qc_reason"].astype(object).where(qc_eff["qc_reason"].notna(), "").astype(str)
        else:
            qc_eff["qc_reason"] = ""
        prev_r = qc_eff.loc[dem_mask, "qc_reason"].astype(str).str.strip()
        qc_eff.loc[dem_mask, "qc_reason"] = np.where(
            prev_r.eq(""),
            "closed_loop_demoted",
            prev_r + ";closed_loop_demoted",
        )

    retained_ids = qc_eff.loc[qc_eff["is_usable"], "channel_id"].astype(str).tolist()

    # Recompute shared intervals cleanly if channels were demoted (preserving < min_dur_ms hard_bad dropouts!)
    if demoted_ids and retained_ids:
        n_ret = len(retained_ids)
        min_sh_after = 1 if n_ret == 1 else min(n_ret, max(min_ch, int(math.ceil(min_frac * n_ret)), 2))
        shared_rebuilt = _sweep_shared_intervals(
            per_ch_unmerged, retained_ids, min_sh_after, min_duration_s=min_dur_s_eff
        )
        shared_rebuilt.extend(
            _sweep_shared_intervals(per_ch_hard_unmerged, retained_ids, min_sh_after, min_duration_s=0.0)
        )
        shared_after = merge_intervals(shared_rebuilt, min_gap_s=merge_gap_ms / 1000.0)
    else:
        shared_after = shared_merged

    saved_frac = (
        max(0.0, total_interval_duration(shared_merged) - total_interval_duration(shared_after)) / duration_s
        if duration_s > 0
        else 0.0
    )

    bad_rows: list[dict[str, Any]] = []
    for s, e in shared_after:
        bad_rows.append(
            {
                "recording_id": str(recording_id),
                "stream_id": dom,
                "channel_id": "",
                "start_s": float(s),
                "stop_s": float(e),
                "mask_scope": "stream",
                "detector": "band_aware_robust_z_shared",
            }
        )
    for cid in retained_ids:
        for s, e in per_ch_raw_intervals[cid]:
            bad_rows.append(
                {
                    "recording_id": str(recording_id),
                    "stream_id": dom,
                    "channel_id": cid,
                    "start_s": float(s),
                    "stop_s": float(e),
                    "mask_scope": "channel",
                    "detector": "band_aware_robust_z_local",
                }
            )

    bad_df = pd.DataFrame(
        bad_rows,
        columns=["recording_id", "stream_id", "channel_id", "start_s", "stop_s", "mask_scope", "detector"],
    )
    padded_shared = pad_and_clip_intervals(shared_after, pad_s=pad_s, clip_start_s=0.0, clip_stop_s=duration_s)
    summary = {
        "recording_id": str(recording_id),
        "stream_id": dom,
        "scan_duration_s": duration_s,
        "n_usable_before_demotion": len(usable_ids),
        "n_demoted_channels": len(demoted_ids),
        "demoted_channels": demoted_ids,
        "n_usable_after_demotion": len(retained_ids),
        "saved_common_recording_fraction": round(saved_frac, 6),
        "shared_bad_fraction": round(total_interval_duration(padded_shared) / duration_s, 6) if duration_s > 0 else 0.0,
        "n_shared_intervals": len(shared_after),
        "n_local_intervals": int((bad_df["mask_scope"] == "channel").sum()) if not bad_df.empty else 0,
    }
    return qc_eff, bad_df, summary


def audit_line_noise(
    recording: Any,
    usable_channel_ids: Sequence[str],
    *,
    recording_id: str,
    candidate_freqs_hz: Sequence[float] = (50.0, 60.0),
    sample_sec: float = 20.0,
    max_channels: int = 32,
) -> dict[str, Any]:
    """Quick spectral line-noise prominence diagnostic (50 Hz vs 60 Hz + harmonics)."""
    sf = float(recording.get_sampling_frequency())
    n_frames = int(recording.get_num_frames(segment_index=0))
    use_frames = min(n_frames, max(256, int(round(sample_sec * sf))))
    usable_list = [str(c) for c in usable_channel_ids]
    if len(usable_list) <= max(1, int(max_channels)):
        ch_subset = usable_list
    else:
        pick = np.linspace(0, len(usable_list) - 1, num=max(1, int(max_channels)), dtype=int)
        ch_subset = [usable_list[i] for i in dict.fromkeys(pick.tolist())]
    if not ch_subset or sf < 120.0:
        return {
            "recording_id": str(recording_id),
            "dominant_mains_hz": None,
            "max_prominence_db": 0.0,
            "severity": "not_applicable",
        }
    tr = np.asarray(
        get_traces_in_uV(recording, segment_index=0, start_frame=0, end_frame=use_frames, channel_ids=ch_subset),
        dtype=np.float64,
    )
    finite_rows = np.all(np.isfinite(tr), axis=1)
    tr = tr[finite_rows]
    if tr.shape[0] < 256:
        return {"recording_id": str(recording_id), "dominant_mains_hz": None, "max_prominence_db": 0.0, "severity": "insufficient_clean"}

    nperseg = min(tr.shape[0], max(256, int(round(2.0 * sf))))
    freqs, psd = signal.welch(tr, fs=sf, nperseg=nperseg, axis=0)
    psd_db = 10.0 * np.log10(np.clip(np.median(psd, axis=1), 1e-30, None))

    scores: dict[float, float] = {}
    for f0 in candidate_freqs_hz:
        if f0 >= 0.48 * sf:
            continue
        peak_mask = (freqs >= f0 - 1.5) & (freqs <= f0 + 1.5)
        flank_mask = ((freqs >= f0 - 6.0) & (freqs < f0 - 2.0)) | ((freqs > f0 + 2.0) & (freqs <= f0 + 6.0))
        if peak_mask.any() and flank_mask.any():
            scores[float(f0)] = float(np.max(psd_db[peak_mask]) - np.median(psd_db[flank_mask]))
    if not scores:
        return {"recording_id": str(recording_id), "dominant_mains_hz": None, "max_prominence_db": 0.0, "severity": "clean"}
    best_f = max(scores, key=lambda k: scores[k])
    prom = scores[best_f]
    severity = "high" if prom >= 12.0 else ("moderate" if prom >= 6.0 else "clean")
    return {
        "recording_id": str(recording_id),
        "dominant_mains_hz": best_f if prom >= 6.0 else None,
        "max_prominence_db": round(prom, 2),
        "prominence_by_freq_db": {str(k): round(v, 2) for k, v in scores.items()},
        "severity": severity,
    }


def save_qc_outputs(
    qc_dir: Path,
    artifacts_dir: Path,
    qc_initial: pd.DataFrame,
    qc_effective: pd.DataFrame,
    bad_intervals: pd.DataFrame,
    qc_summary: dict[str, Any],
    art_summary: dict[str, Any],
    line_noise_summary: dict[str, Any],
) -> None:
    write_table_pair(qc_dir, "channel_qc", qc_initial)
    (qc_dir / "qc_summary.json").write_text(json.dumps(qc_summary, indent=2) + "\n", encoding="utf-8")
    (qc_dir / "line_noise_summary.json").write_text(json.dumps(line_noise_summary, indent=2) + "\n", encoding="utf-8")
    write_table_pair(artifacts_dir, "channel_qc_effective", qc_effective)
    write_table_pair(artifacts_dir, "bad_intervals", bad_intervals)
    (artifacts_dir / "artifact_scan_summary.json").write_text(json.dumps(art_summary, indent=2) + "\n", encoding="utf-8")
