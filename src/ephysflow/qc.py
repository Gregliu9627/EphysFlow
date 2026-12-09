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

import numpy as np
import pandas as pd
from scipy import signal

from .contracts import write_table_pair
from .intervals import merge_intervals, pad_and_clip_intervals, total_interval_duration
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

    chunks: list[np.ndarray] = []
    for st in starts:
        tr = get_traces_in_uV(recording, segment_index=0, start_frame=st, end_frame=st + win_frames)
        chunks.append(np.asarray(tr, dtype=np.float64))
    sample_2d = np.vstack(chunks) if chunks else np.empty((0, n_ch), dtype=np.float64)

    finite = np.isfinite(sample_2d)
    finite_fraction = np.mean(finite, axis=0) if sample_2d.shape[0] else np.zeros(n_ch)
    if sample_2d.shape[0] >= 2:
        finite_pairs = finite[1:, :] & finite[:-1, :]
        pair_counts = np.sum(finite_pairs, axis=0)
        rep_counts = np.sum((sample_2d[1:, :] == sample_2d[:-1, :]) & finite_pairs, axis=0)
        stuck_frac = np.divide(rep_counts, pair_counts, out=np.ones(n_ch, dtype=float), where=pair_counts > 0)
    else:
        stuck_frac = np.ones(n_ch, dtype=float)

    sig_stats = np.where(finite, sample_2d, np.nan)
    median = np.nanmedian(sig_stats, axis=0)
    centered = sig_stats - median[None, :]
    # FIX (P1): Always compute AC RMS on DC-removed (median-centered) signal!
    ac_rms = np.sqrt(np.nanmean(centered ** 2, axis=0))
    mad = np.nanmedian(np.abs(centered), axis=0)
    robust_sd = mad / 0.6744897501960817

    # Also measure spike-band MAD for WBC so LFP slow waves do not distort WBC noise floor
    if dom == "WBC" and sf > 700.0 and sample_2d.shape[0] >= 64:
        hp = _highpass_chunk(sample_2d, sf, cutoff_hz=300.0).astype(np.float64)
        hp_med = np.nanmedian(hp, axis=0)
        hp_sd = np.nanmedian(np.abs(hp - hp_med[None, :]), axis=0) / 0.6744897501960817
    else:
        hp_sd = robust_sd.copy()

    dead_abs = cfg.get("dead_rms_absolute")
    max_stuck = float(
        cfg.get("wbc_max_stuck_sample_fraction", 0.10)
        if dom == "WBC"
        else cfg.get("lfp_max_stuck_sample_fraction", 0.10)
    )
    profile = str(cfg.get("profile", "standard")).lower()
    min_rms_ratio = float(cfg.get("min_rms_ratio", 0.2))
    max_rms_ratio = float(cfg.get("max_rms_ratio", 5.0))
    std_min_mad_ratio = float(cfg.get("standard_min_robust_rms_ratio", 0.05))
    std_max_mad_ratio = float(cfg.get("standard_max_robust_rms_ratio", 12.0))

    valid_rms = ac_rms[np.isfinite(ac_rms) & (ac_rms > 0)]
    median_rms = float(np.median(valid_rms)) if valid_rms.size else float("nan")
    valid_rsd = robust_sd[np.isfinite(robust_sd) & (robust_sd > 0)]
    median_rsd = float(np.median(valid_rsd)) if valid_rsd.size else float("nan")

    rows: list[dict[str, Any]] = []
    for i, cid in enumerate(ch_ids):
        rms_val = float(ac_rms[i])
        sd_val = float(robust_sd[i])
        hp_sd_val = float(hp_sd[i])
        fin_val = float(finite_fraction[i])
        st_val = float(stuck_frac[i])
        ratio = (rms_val / median_rms) if (math.isfinite(median_rms) and median_rms > 0 and math.isfinite(rms_val)) else float("nan")
        mad_ratio = (sd_val / median_rsd) if (math.isfinite(median_rsd) and median_rsd > 0 and math.isfinite(sd_val)) else float("nan")

        reasons: list[str] = []
        if not math.isfinite(rms_val) or not math.isfinite(sd_val) or sd_val <= np.finfo(float).eps:
            reasons.append("flat_or_zero_mad")
        if dead_abs is not None and math.isfinite(rms_val) and rms_val < float(dead_abs):
            reasons.append("dead_below_absolute_rms")
        if st_val >= max_stuck:
            reasons.append("excess_stuck_samples")
        if fin_val < 0.999:
            reasons.append("nonfinite_samples")
        if profile == "conservative":
            if math.isfinite(ratio) and ratio < min_rms_ratio:
                reasons.append("low_rms_outlier")
            if math.isfinite(ratio) and ratio > max_rms_ratio:
                reasons.append("high_rms_outlier")
        elif n_ch >= 4 and math.isfinite(mad_ratio):
            # In standard profile, reject chronically broken open-circuit hum wires or shorted dead wires
            # via stationary baseline MAD ratio (preserving transiently bursty contacts for Stage 1b demotion).
            if mad_ratio < std_min_mad_ratio:
                reasons.append("low_rms_outlier")
            elif mad_ratio > std_max_mad_ratio:
                reasons.append("high_rms_outlier")

        if any(r in {"flat_or_zero_mad", "dead_below_absolute_rms"} for r in reasons):
            label = "dead"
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
                "qc_label": label,
                "is_usable": bool(label == "usable"),
                "qc_reason": ";".join(reasons) if reasons else "pass",
            }
        )

    qc_df = pd.DataFrame(rows)
    n_usable = int(qc_df["is_usable"].sum()) if not qc_df.empty else 0
    summary = {
        "recording_id": str(recording_id),
        "stream_id": dom,
        "sampling_rate_hz": sf,
        "duration_s": duration_s,
        "n_channels": n_ch,
        "n_usable_initial": n_usable,
        "qc_profile": profile,
    }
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

    qc_eff = channel_qc.copy()
    usable_df = qc_eff.loc[qc_eff["is_usable"].astype(bool)].copy()
    usable_ids = usable_df["channel_id"].astype(str).tolist()
    if not usable_ids:
        raise RuntimeError(f"{recording_id} ({dom}): zero usable channels after Stage 1a QC; cannot estimate artifact masks.")

    baseline_sd = usable_df.set_index("channel_id")["band_robust_sd"].to_dict()
    sd_vec = np.asarray([max(float(baseline_sd[cid]), 1e-6) for cid in usable_ids], dtype=np.float32)
    bb_sd_map = usable_df.set_index("channel_id")["robust_sd"].to_dict()
    bb_sd_vec = np.asarray([max(float(bb_sd_map[cid]), 1e-6) for cid in usable_ids], dtype=np.float32)
    bb_med_map = usable_df.set_index("channel_id")["dc_median"].to_dict()
    bb_med_vec = np.asarray([float(bb_med_map[cid]) if np.isfinite(float(bb_med_map[cid])) else 0.0 for cid in usable_ids], dtype=np.float32)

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
    per_ch_bb_boundary_runs: dict[str, list[tuple[float, float]]] = {cid: [] for cid in usable_ids}
    per_ch_drift_chunks: dict[str, int] = {cid: 0 for cid in usable_ids}
    n_chunks = 0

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

    def _sweep_shared_intervals(
        intervals_by_ch: dict[str, list[tuple[float, float]]],
        cids: list[str],
        min_k: int,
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
        for t_v, delta_v in pts:
            prev_cnt = active_cnt
            active_cnt += delta_v
            if prev_cnt < min_k <= active_cnt:
                seg_s = t_v
            elif prev_cnt >= min_k > active_cnt and seg_s is not None:
                if t_v > seg_s:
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

        # Detect flat-top rail saturation (>= 8 consecutive identical finite samples),
        # carrying constant runs seamlessly across chunk boundaries!
        rail = np.zeros_like(finite, dtype=bool)
        if n_c_len >= 1:
            same = (chunk[1:, :] == chunk[:-1, :]) & finite[1:, :] & finite[:-1, :] if n_c_len >= 2 else np.zeros((0, n_usable), dtype=bool)
            for ci, cid in enumerate(usable_ids):
                if n_c_len >= 8 and same[:, ci].any():
                    d = np.diff(same[:, ci].astype(np.int8), prepend=0, append=0)
                    rs = np.flatnonzero(d == 1)
                    re_ = np.flatnonzero(d == -1)
                    for r0, r1 in zip(rs, re_):
                        if (r1 - r0) >= 7:
                            rail[r0 : min(n_c_len, r1 + 1), ci] = True

                # Cross-chunk flat-top carry-over
                col_c = chunk[:, ci]
                fin_c = finite[:, ci]
                prev_st = rail_tail_state[ci]
                head_len = 0
                if prev_st is not None and bool(fin_c[0]) and float(col_c[0]) == prev_st[0]:
                    # Count leading samples matching prev_st[0]
                    eq_mask = fin_c & (col_c == prev_st[0])
                    mismatch_idx = np.flatnonzero(~eq_mask)
                    head_len = int(mismatch_idx[0]) if mismatch_idx.size else n_c_len
                    total_flat = prev_st[1] + head_len
                    if total_flat >= 8:
                        rail[:head_len, ci] = True
                        per_ch_raw_intervals[cid].append((prev_st[2], offset_s + head_len / sf))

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
        if dom == "WBC" and sf > 700.0 and chunk.shape[0] >= 64:
            det_sig = _highpass_chunk(chunk, sf, cutoff_hz=300.0)
        else:
            med_c = np.nanmedian(np.where(finite, chunk, np.nan), axis=0, keepdims=True)
            med_c = np.where(np.isfinite(med_c), med_c, 0.0)
            det_sig = chunk - med_c

        chunk_mad = np.nanmedian(np.abs(np.where(finite, det_sig, np.nan)), axis=0) / 0.6744897501960817
        for ci, cid in enumerate(usable_ids):
            if np.isfinite(chunk_mad[ci]) and sd_vec[ci] > 0:
                if abs(float(chunk_mad[ci]) - float(sd_vec[ci])) / float(sd_vec[ci]) > 0.50:
                    per_ch_drift_chunks[cid] += 1

        abs_z = np.abs(det_sig) / sd_vec[None, :]
        hard_bad = (~finite) | rail
        per_ch_bad = hard_bad | (abs_z >= z_thresh)
        # For wideband WBC, also catch sustained broadband step/motion/perfusion excursions
        # (>= 10 ms at >= max(z_thresh, 12) robust SD), which high-pass filtering differentiates
        # into brief edges while still never catching 0.5-1.5 ms isolated action potentials.
        bb_bad_sustained = np.zeros_like(per_ch_bad, dtype=bool)
        if dom == "WBC":
            bb_z = np.abs(chunk - bb_med_vec[None, :]) / bb_sd_vec[None, :]
            bb_raw_bad = bb_z >= max(z_thresh, 12.0)
            n_ch_len = int(chunk.shape[0])
            for ci, cid in enumerate(usable_ids):
                if bb_raw_bad[:, ci].any():
                    d_bb = np.diff(bb_raw_bad[:, ci].astype(np.int8), prepend=0, append=0)
                    for r0, r1 in zip(np.flatnonzero(d_bb == 1), np.flatnonzero(d_bb == -1)):
                        if (r1 - r0) >= min_bb_frames:
                            bb_bad_sustained[r0:r1, ci] = True
                        elif r0 == 0 or r1 == n_ch_len:
                            per_ch_bb_boundary_runs[cid].append((offset_s + r0 / sf, offset_s + r1 / sf))
            per_ch_bad = per_ch_bad | bb_bad_sustained

        # Track per-channel sustained artifact runs (preserving chunk-boundary runs for cross-chunk merge!)
        for ci, cid in enumerate(usable_ids):
            if per_ch_bad[:, ci].any():
                int_ivs, bnd_ivs = _split_chunk_runs(per_ch_bad[:, ci], hard_bad[:, ci], offset_s)
                if int_ivs:
                    per_ch_raw_intervals[cid].extend(int_ivs)
                if bnd_ivs:
                    per_ch_boundary_runs[cid].extend(bnd_ivs)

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
    raw_shared_intervals.extend(_sweep_shared_intervals(per_ch_unmerged, usable_ids, min_shared))

    # Closed-loop channel demotion: demote chronically artifacted/drifting channels
    demoted_ids: list[str] = []
    local_bad_frac_map: dict[str, float] = {}
    noise_drift_frac_map: dict[str, float] = {}
    for cid in usable_ids:
        merged_ch = merge_intervals(per_ch_unmerged[cid], min_gap_s=merge_gap_ms / 1000.0)
        per_ch_raw_intervals[cid] = merged_ch
        bad_frac = total_interval_duration(merged_ch) / duration_s if duration_s > 0 else 0.0
        drift_frac = per_ch_drift_chunks[cid] / max(1, n_chunks)
        local_bad_frac_map[cid] = bad_frac
        noise_drift_frac_map[cid] = drift_frac
        if (bad_frac > demote_bad_frac or drift_frac > demote_drift_frac) and (len(usable_ids) - len(demoted_ids) > 1):
            demoted_ids.append(cid)

    qc_eff["full_scan_local_bad_fraction"] = qc_eff["channel_id"].astype(str).map(local_bad_frac_map).fillna(np.nan)
    qc_eff["full_scan_noise_drift_fraction"] = qc_eff["channel_id"].astype(str).map(noise_drift_frac_map).fillna(np.nan)
    qc_eff["demoted_by_artifact_scan"] = qc_eff["channel_id"].astype(str).isin(set(demoted_ids))
    if demoted_ids:
        dem_mask = qc_eff["demoted_by_artifact_scan"]
        qc_eff.loc[dem_mask, "is_usable"] = False
        qc_eff.loc[dem_mask, "qc_label"] = "demoted_artifact_scan"
        qc_eff.loc[dem_mask, "qc_reason"] = (
            qc_eff.loc[dem_mask, "qc_reason"].astype(str) + ";closed_loop_demoted"
        )

    retained_ids = qc_eff.loc[qc_eff["is_usable"].astype(bool), "channel_id"].astype(str).tolist()
    shared_merged = merge_intervals(raw_shared_intervals, min_gap_s=merge_gap_ms / 1000.0)

    # Recompute shared intervals cleanly if channels were demoted (by interval overlap voting on retained channels)
    if demoted_ids and retained_ids:
        n_ret = len(retained_ids)
        min_sh_after = 1 if n_ret == 1 else min(n_ret, max(min_ch, int(math.ceil(min_frac * n_ret)), 2))
        shared_rebuilt = _sweep_shared_intervals(per_ch_unmerged, retained_ids, min_sh_after)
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
