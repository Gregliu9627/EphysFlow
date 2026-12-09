"""Chunk-lazy tapered masking, masked spike sorting, waveform extraction & automatic screening.

Scientific fixes over v1:
1. **Continuous-axis half-cosine tapered blanking (`TaperedMaskRecording`)**:
   Instead of hard-stitching disjoint clean segments (which creates abrupt DC
   step transients inside Kilosort4's internal high-pass filter and breaks
   continuous-time drift estimation), masked spans are zeroed in place on the
   true acquisition clock with `silence_taper_ms` (default 3 ms) half-cosine
   edges! Spikes falling inside masked spans or within `boundary_exclusion_ms`
   (default 20 ms) of any mask edge are discarded, and exact `analysis_*` bounds
   are recorded in `clean_interval_map.parquet`.
2. **No full-array RAM materialization**: Uses lazy SpikeInterface preprocessors
   (centered + tapered mask + bandpass + explicit `ExactLocalReferenceRecording`)
   written to chunked binary cache (`prepared_wbc/`), which `ephys clean --apply`
   safely reclaims once `bundle_lock.json` is locked.
3. **Explicit hardware topology**: Never guesses tetrodes or silently falls back
   to `auto`; disables Kilosort4's internal `do_CAR`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import signal

try:
    from spikeinterface.preprocessing.basepreprocessor import (
        BasePreprocessor,
        BasePreprocessorSegment,
    )
except ImportError:  # pragma: no cover - allows lightweight downstream-only imports
    BasePreprocessor = object  # type: ignore[misc,assignment]
    BasePreprocessorSegment = object  # type: ignore[misc,assignment]

from .contracts import (
    validate_hardware_sorting_contract,
    validate_input_reference_status,
    write_table_pair,
)
from .intervals import (
    domain_masks_for_recording,
    mask_times_to_intervals,
    merge_intervals,
    pad_and_clip_intervals,
    subtract_intervals,
    total_interval_duration,
)
from .io import get_traces_in_uV, iter_recording_chunks
from .paths import safe_slug
from .provenance import canonical_json_sha256, input_fingerprint, write_run_manifest
from .reference import apply_explicit_reference, audit_cross_region_reference


class TaperedMaskRecording(BasePreprocessor):
    """Lazily replace masked intervals with 0 using smooth half-cosine outer tapers.

    Preserves the exact original sample axis so drift correction (e.g. Kilosort4)
    sees real elapsed time while preventing step-discontinuity ringing inside filters.
    """

    name = "tapered_mask"

    def __init__(
        self,
        recording: Any,
        *,
        masked_intervals_s: Sequence[tuple[float, float]],
        taper_ms: float = 3.0,
        dtype: str | np.dtype = "float32",
    ) -> None:
        sf = float(recording.get_sampling_frequency())
        n_frames = int(recording.get_num_frames(segment_index=0))
        merged = merge_intervals(masked_intervals_s)
        frame_spans = [
            (max(0, int(math.floor(s * sf))), min(n_frames, int(math.ceil(e * sf))))
            for s, e in merged
        ]
        frame_spans = [(s, e) for s, e in frame_spans if e > s]
        taper_frames = max(0, int(round(float(taper_ms) / 1000.0 * sf)))

        BasePreprocessor.__init__(self, recording, dtype=np.dtype(dtype))
        gains_uV: np.ndarray | None = None
        offsets_uV: np.ndarray | None = None
        if bool(getattr(recording, "has_scaleable_traces", lambda: False)()):
            g_raw = recording.get_channel_gains()
            o_raw = recording.get_channel_offsets()
            if g_raw is not None:
                gains_uV = np.asarray(g_raw, dtype=np.float32)
            if o_raw is not None:
                offsets_uV = np.asarray(o_raw, dtype=np.float32)
            self.set_channel_gains(np.ones(recording.get_num_channels(), dtype=np.float32))
            self.set_channel_offsets(np.zeros(recording.get_num_channels(), dtype=np.float32))
        for seg in recording._recording_segments:
            self.add_recording_segment(
                TaperedMaskSegment(
                    seg,
                    masked_frame_spans=frame_spans,
                    taper_frames=taper_frames,
                    dtype=np.dtype(dtype),
                    n_channels=recording.get_num_channels(),
                    gains_uV=gains_uV,
                    offsets_uV=offsets_uV,
                )
            )
        self._kwargs = {
            "recording": recording,
            "masked_intervals_s": [(float(s), float(e)) for s, e in merged],
            "taper_ms": float(taper_ms),
            "dtype": np.dtype(dtype).str,
        }


class TaperedMaskSegment(BasePreprocessorSegment):
    def __init__(
        self,
        parent_segment: Any,
        *,
        masked_frame_spans: Sequence[tuple[int, int]],
        taper_frames: int,
        dtype: np.dtype,
        n_channels: int = 0,
        gains_uV: np.ndarray | None = None,
        offsets_uV: np.ndarray | None = None,
    ) -> None:
        super().__init__(parent_segment)
        self.masked_frame_spans = list(masked_frame_spans)
        self.taper_frames = int(taper_frames)
        self.dtype = np.dtype(dtype)
        self.n_channels = int(n_channels)
        self.gains_uV = gains_uV
        self.offsets_uV = offsets_uV

    def get_traces(self, start_frame: int, end_frame: int, channel_indices: Any) -> np.ndarray:
        raw = self.parent_recording_segment.get_traces(start_frame, end_frame, channel_indices)
        out = np.array(raw, dtype=np.float32, copy=True)
        if self.gains_uV is not None or self.offsets_uV is not None:
            ch_idx = (
                np.arange(self.n_channels, dtype=np.int64)
                if channel_indices is None
                else np.asarray(np.arange(self.n_channels, dtype=np.int64)[channel_indices], dtype=np.int64).reshape(-1)
            )
            if self.gains_uV is not None:
                out *= self.gains_uV[ch_idx][None, :]
            if self.offsets_uV is not None:
                out += self.offsets_uV[ch_idx][None, :]
        # Replace non-finite values with 0 before tapering
        if not np.isfinite(out).all():
            out = np.where(np.isfinite(out), out, 0.0)
        if not self.masked_frame_spans:
            return out.astype(self.dtype, copy=False)

        n = out.shape[0]
        tf = self.taper_frames
        for ms, me in self.masked_frame_spans:
            if me + tf <= start_frame or ms - tf >= end_frame:
                continue
            # Interior zeroing
            z0 = max(0, ms - start_frame)
            z1 = min(n, me - start_frame)
            if z1 > z0:
                out[z0:z1, :] = 0.0
            # Leading fade-out taper [ms - tf, ms)
            if tf > 0:
                l_start = ms - tf
                l0 = max(0, l_start - start_frame)
                l1 = min(n, ms - start_frame)
                if l1 > l0:
                    pos = (np.arange(l0, l1) + start_frame - l_start) / float(tf)
                    weights = 0.5 * (1.0 + np.cos(np.pi * np.clip(pos, 0.0, 1.0)))
                    out[l0:l1, :] *= weights[:, None].astype(np.float32)
                # Trailing fade-in taper [me, me + tf)
                r0 = max(0, me - start_frame)
                r1 = min(n, me + tf - start_frame)
                if r1 > r0:
                    pos = (np.arange(r0, r1) + start_frame - me) / float(tf)
                    weights = 0.5 * (1.0 - np.cos(np.pi * np.clip(pos, 0.0, 1.0)))
                    out[r0:r1, :] *= weights[:, None].astype(np.float32)
        return out.astype(self.dtype, copy=False)


def build_clean_interval_map(
    *,
    recording_id: str,
    mask_key: str,
    mask_channels: Sequence[str],
    masked_intervals_s: Sequence[tuple[float, float]],
    total_duration_s: float,
    boundary_exclusion_ms: float = 20.0,
    silence_taper_ms: float | None = None,
) -> pd.DataFrame:
    """Compute exact `original_*` and seam-guarded `analysis_*` clean spans for exposure accounting."""
    if silence_taper_ms is not None and float(boundary_exclusion_ms) < float(silence_taper_ms):
        raise ValueError(
            f"boundary_exclusion_ms ({boundary_exclusion_ms}) must be >= silence_taper_ms ({silence_taper_ms}) "
            "so tapered mask edges never leak into clean spike-analysis intervals."
        )
    clean_spans = subtract_intervals(0.0, total_duration_s, masked_intervals_s)
    guard_s = float(boundary_exclusion_ms) / 1000.0
    rows: list[dict[str, Any]] = []
    for idx, (s, e) in enumerate(clean_spans):
        a_s = s + guard_s
        a_e = e - guard_s
        if a_e <= a_s:
            continue
        rows.append(
            {
                "recording_id": str(recording_id),
                "mask_key": str(mask_key),
                "mask_channels": ";".join(str(c) for c in mask_channels),
                "segment_index": int(idx),
                "original_start_s": float(s),
                "original_stop_s": float(e),
                "analysis_start_s": float(a_s),
                "analysis_stop_s": float(a_e),
                "analysis_duration_s": float(a_e - a_s),
                "boundary_exclusion_ms": float(boundary_exclusion_ms),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "recording_id", "mask_key", "mask_channels", "segment_index",
            "original_start_s", "original_stop_s", "analysis_start_s",
            "analysis_stop_s", "analysis_duration_s", "boundary_exclusion_ms",
        ],
    )


def _compute_amplitude_cutoff(amps: np.ndarray) -> float:
    """Estimate fraction of spikes missing below detection threshold (Hill / Allen histogram tail)."""
    a = np.asarray(amps, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size < 3:
        return float("nan")
    if float(np.ptp(a)) <= 1e-12:
        return 0.0
    from scipy.ndimage import gaussian_filter1d

    n_bins = max(8, min(50, int(round(a.size / 4))))
    h, _ = np.histogram(a, bins=n_bins)
    tot = float(np.sum(h))
    if tot <= 0.0:
        return float("nan")
    pdf = gaussian_filter1d(h.astype(np.float64), sigma=1.0)
    pdf_sum = float(np.sum(pdf))
    if pdf_sum <= 0.0:
        return float("nan")
    peak_idx = int(np.argmax(pdf))
    upper = pdf[peak_idx:]
    if upper.size <= 1:
        return 0.5
    low_val = float(pdf[0])
    # Scan monotonically outward from the mode to the first crossing <= low_val (avoids jumping to secondary bumps)
    below = np.flatnonzero(upper <= low_val)
    if below.size > 0:
        g_idx = peak_idx + int(below[0])
    else:
        g_idx = peak_idx + int(np.argmin(np.abs(upper - low_val)))
    tail_sum = float(np.sum(pdf[g_idx + 1 :])) + 0.5 * float(pdf[g_idx]) if g_idx < pdf.size else 0.0
    return float(min(0.5, max(0.0, tail_sum / pdf_sum)))


def _compute_isolation_metrics_by_unit(
    unit_waveforms: Mapping[str, np.ndarray],
    background_waveforms: np.ndarray | None,
) -> dict[str, tuple[float, float]]:
    """Compute Schmitzer-Torbert et al. (2005) Isolation Distance and L-ratio in waveform PCA space.

    Uses all other units in the sorting job as the competing population when sufficient
    competing spikes exist, augmenting with clean background snippets from the same
    channel(s) when fewer than `n_cluster` competing unit spikes exist (including single-unit
    `per_channel` sorting jobs).
    """
    from scipy import stats

    out: dict[str, tuple[float, float]] = {uid: (float("nan"), float("nan")) for uid in unit_waveforms}
    valid_uids = [uid for uid, w in unit_waveforms.items() if w is not None and w.ndim == 2 and w.shape[0] >= 3]
    if not valid_uids:
        return out

    blocks: list[np.ndarray] = [unit_waveforms[uid] for uid in valid_uids]
    has_bg = background_waveforms is not None and background_waveforms.ndim == 2 and background_waveforms.shape[0] >= 3
    if has_bg:
        blocks.append(background_waveforms)  # type: ignore[arg-type]

    pooled = np.vstack(blocks).astype(np.float64, copy=False)
    n_tot, feat_dim = pooled.shape
    if n_tot < 4 or feat_dim < 1:
        return out

    centered = pooled - np.mean(pooled, axis=0, keepdims=True)
    # Deterministic SVD projection onto top PCs (up to 12 dims)
    n_pcs = max(1, min(12, feat_dim, n_tot - 1))
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[:n_pcs].T

    # Slice projected features back per unit + background
    feats_by_uid: dict[str, np.ndarray] = {}
    cursor = 0
    for uid in valid_uids:
        n_u = int(unit_waveforms[uid].shape[0])
        feats_by_uid[uid] = proj[cursor : cursor + n_u]
        cursor += n_u
    bg_feats = proj[cursor:] if has_bg else np.empty((0, n_pcs), dtype=np.float64)

    for uid in valid_uids:
        fu = feats_by_uid[uid]
        n_c = int(fu.shape[0])
        other_unit_parts = [feats_by_uid[o] for o in valid_uids if o != uid]
        other_units = np.vstack(other_unit_parts) if other_unit_parts else np.empty((0, n_pcs), dtype=np.float64)
        if other_units.shape[0] >= n_c:
            comp = other_units
        elif bg_feats.shape[0] > 0:
            comp = np.vstack([other_units, bg_feats]) if other_units.shape[0] > 0 else bg_feats
        else:
            comp = other_units
        if comp.shape[0] < 1:
            continue

        d = min(n_pcs, max(1, n_c - 1))
        fu_d = fu[:, :d]
        comp_d = comp[:, :d]
        mu = np.mean(fu_d, axis=0)
        if d == 1:
            var = float(np.var(fu_d[:, 0], ddof=1)) if n_c >= 2 else 0.0
            reg = max(1e-6, 1e-4 * var)
            cov = np.array([[var + reg]], dtype=np.float64)
        else:
            cov = np.cov(fu_d, rowvar=False)
            tr = float(np.trace(cov))
            reg = max(1e-6, 1e-4 * (tr / d) if np.isfinite(tr) and tr > 0.0 else 1e-6)
            cov = cov + reg * np.eye(d, dtype=np.float64)
        try:
            inv_cov = np.linalg.pinv(cov)
        except np.linalg.LinAlgError:
            continue
        diff = comp_d - mu[None, :]
        d2 = np.sum((diff @ inv_cov) * diff, axis=1)
        d2 = np.maximum(d2, 0.0)
        d2 = d2[np.isfinite(d2)]
        if d2.size == 0:
            continue

        # By definition (Schmitzer-Torbert et al. 2005), Isolation Distance is the n_c-th smallest
        # squared Mahalanobis distance among non-cluster events; it is UNDEFINED (NaN) when fewer
        # than n_c competing/background events exist (NEVER substitute np.max(d2)!).
        if d2.size >= n_c:
            iso_dist = float(np.partition(d2, n_c - 1)[n_c - 1])
        else:
            iso_dist = float("nan")
        l_val = float(np.sum(stats.chi2.sf(d2, df=d)))
        l_ratio = float(l_val / n_c)
        out[uid] = (iso_dist, l_ratio)
    return out


def _extract_snippets_batched_f32(
    wave_recording: Any,
    frame_centers: np.ndarray,
    pre_f: int,
    post_f: int,
    *,
    channel_ids: Sequence[str] | None = None,
    batch_span_frames: int = 300_000,
) -> np.ndarray:
    """Read `(n_snips, snip_len, n_ch)` waveform snippets in `float32` via sorted batched chunk reads."""
    centers = np.asarray(frame_centers, dtype=np.int64)
    snip_len = int(pre_f) + int(post_f) + 1
    sub_ch = [str(c) for c in channel_ids] if channel_ids is not None else None
    n_ch_out = len(sub_ch) if sub_ch is not None else int(wave_recording.get_num_channels())
    if centers.size == 0:
        return np.empty((0, snip_len, n_ch_out), dtype=np.float32)

    order = np.argsort(centers, kind="mergesort")
    sorted_c = centers[order]
    n_tot = int(sorted_c.size)
    out_sorted = np.empty((n_tot, snip_len, n_ch_out), dtype=np.float32)
    offsets = np.arange(snip_len, dtype=np.int64)[None, :]

    i = 0
    while i < n_tot:
        b_s0 = int(sorted_c[i] - pre_f)
        j = i + 1
        while j < n_tot and int(sorted_c[j] + post_f + 1) - b_s0 <= int(batch_span_frames):
            j += 1
        b_s1 = int(sorted_c[j - 1] + post_f + 1)
        chunk = np.asarray(
            get_traces_in_uV(
                wave_recording,
                segment_index=0,
                start_frame=b_s0,
                end_frame=b_s1,
                channel_ids=sub_ch,
            ),
            dtype=np.float32,
        )
        if chunk.ndim == 1:
            chunk = chunk[:, None]
        rel = (sorted_c[i:j] - pre_f) - b_s0
        out_sorted[i:j] = chunk[rel[:, None] + offsets, :]
        i = j

    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    return out


def _select_local_channel_indices(
    wave_recording: Any,
    n_ch: int,
    peak_ch_idx: int,
    k_loc: int,
) -> np.ndarray:
    """Return sorted indices of the `k_loc` spatially nearest contacts around `peak_ch_idx`."""
    if n_ch <= k_loc:
        return np.arange(n_ch, dtype=int)
    try:
        locs = np.asarray(wave_recording.get_channel_locations(), dtype=float)
        if locs.ndim == 2 and locs.shape[0] == n_ch and np.all(np.isfinite(locs)):
            d2 = np.sum((locs - locs[peak_ch_idx : peak_ch_idx + 1]) ** 2, axis=1)
            order = sorted(range(n_ch), key=lambda idx: (float(d2[idx]), idx))
            return np.sort(np.asarray(order[:k_loc], dtype=int))
    except Exception:
        pass
    lo = max(0, min(n_ch - k_loc, int(peak_ch_idx) - k_loc // 2))
    return np.arange(lo, lo + k_loc, dtype=int)


def _compute_unit_metrics_and_templates(
    *,
    recording_id: str,
    sorting_mode: str,
    sorter_name: str,
    mask_key: str,
    channel_ids: Sequence[str],
    wave_recording: Any,
    unit_spikes_s: Mapping[str, np.ndarray],
    analysis_spans: Sequence[tuple[float, float]],
    curation_cfg: Mapping[str, Any],
    censored_period_ms: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract mean waveforms (with 10-90% envelope), SNR, ISI violations, presence ratio,
    amplitude cutoff, isolation distance, L-ratio & auto-tier."""
    sf = float(wave_recording.get_sampling_frequency())
    n_frames = int(wave_recording.get_num_frames(segment_index=0))
    clean_dur_s = total_interval_duration(analysis_spans)

    isi_thresh_s = float(curation_cfg.get("isi_threshold_ms", 2.0)) / 1000.0
    pres_bin_s = float(curation_cfg.get("presence_bin_sec", 60.0))
    min_spikes = int(curation_cfg.get("min_spikes", 50))
    strict_min_snr = float(curation_cfg.get("strict_min_snr", 3.0))
    strict_max_isi = float(curation_cfg.get("strict_max_isi_violation_ratio", 0.01))
    strict_min_pres = float(curation_cfg.get("strict_min_presence_ratio", 0.5))
    strict_max_amp_cutoff = float(curation_cfg.get("strict_max_amplitude_cutoff", 0.1))
    strict_min_iso_dist = float(curation_cfg.get("strict_min_isolation_distance", 20.0))
    strict_max_l_ratio = float(curation_cfg.get("strict_max_l_ratio", 0.2))
    usable_min_pres = float(curation_cfg.get("usable_min_presence_ratio", 0.5))
    usable_max_isi = float(curation_cfg.get("usable_max_isi_violation_fraction", 0.1))

    # Estimate per-channel noise MAD strictly from clean analysis_spans (NEVER from masked intervals!)
    target_noise_frames = min(n_frames, max(1, int(round(10.0 * sf))))
    noise_chunks: list[np.ndarray] = []
    collected_frames = 0
    for s_span, e_span in analysis_spans:
        if collected_frames >= target_noise_frames:
            break
        sf_idx = max(0, min(n_frames, int(math.ceil(float(s_span) * sf))))
        ef_idx = max(sf_idx, min(n_frames, int(math.floor(float(e_span) * sf))))
        if ef_idx <= sf_idx:
            continue
        take = min(ef_idx - sf_idx, target_noise_frames - collected_frames)
        if take <= 0:
            continue
        noise_chunks.append(
            np.asarray(
                get_traces_in_uV(wave_recording, segment_index=0, start_frame=sf_idx, end_frame=sf_idx + take),
                dtype=np.float64,
            )
        )
        collected_frames += take
    if noise_chunks:
        sample_tr = np.concatenate(noise_chunks, axis=0)
        ch_sd = (
            np.nanmedian(np.abs(sample_tr - np.nanmedian(sample_tr, axis=0, keepdims=True)), axis=0)
            / 0.6744897501960817
        )
        ch_sd = np.where(np.isfinite(ch_sd) & (ch_sd > 0.0), ch_sd, np.nan)
    else:
        ch_sd = np.full(len(channel_ids), np.nan, dtype=np.float64)

    pre_f = max(4, int(round(0.001 * sf)))   # 1.0 ms pre-trough
    post_f = max(8, int(round(0.002 * sf)))  # 2.0 ms post-trough
    snip_len = pre_f + post_f + 1
    time_ms = (np.arange(-pre_f, post_f + 1) / sf) * 1000.0
    n_base = max(2, int(round(0.0003 * sf)))

    # Pass 1: Extract clean spike trains, waveform snippets, amplitude cutoff & morphology per unit
    ch_list = [str(c) for c in channel_ids]
    n_ch = len(ch_list)
    max_iso_ch = max(1, min(n_ch, int(curation_cfg.get("max_isolation_channels", 8))))
    use_local_iso = n_ch > max_iso_ch

    unit_records: list[dict[str, Any]] = []
    unit_wf_flat: dict[str, np.ndarray] = {}
    unit_local_idx: dict[str, tuple[int, ...]] = {}
    unit_valid_frames: dict[str, np.ndarray] = {}
    unit_peak_ch: dict[str, int] = {}
    all_spike_frames_parts: list[np.ndarray] = []
    template_rows: list[dict[str, Any]] = []
    spike_df_parts: list[pd.DataFrame] = []

    for uid_raw, raw_times in unit_spikes_s.items():
        uid = str(uid_raw)
        unit_key = f"{recording_id}__{mask_key}__{uid}"
        t_all = np.sort(np.asarray(raw_times, dtype=float))
        keep = mask_times_to_intervals(t_all, analysis_spans)
        times = t_all[keep]
        n_sp = int(times.size)

        # Gap-safe ISI calculation (strictly within each contiguous analysis span)
        isis_parts: list[np.ndarray] = []
        for s, e in analysis_spans:
            seg_t = times[(times >= s) & (times < e)]
            if seg_t.size >= 2:
                isis_parts.append(np.diff(seg_t))
        isis = np.concatenate(isis_parts) if isis_parts else np.empty(0, dtype=float)
        n_isi_viol = int(np.sum(isis < isi_thresh_s)) if isis.size else 0
        isi_viol_frac = float(n_isi_viol / isis.size) if isis.size > 0 else 0.0
        # 0-25 ms ISI histogram (1 ms bins) for human refractory curation UI
        isi_ms = isis * 1000.0
        isi_hist_counts, _ = np.histogram(isi_ms[(isi_ms >= 0.0) & (isi_ms < 25.0)], bins=np.arange(0.0, 26.0, 1.0))
        isi_hist_json = json.dumps([int(c) for c in isi_hist_counts.tolist()])
        # Hill et al. 2011 ISI violations ratio subtracting sorter censored dead-time tau_c
        tau_c_s = max(0.0, float(censored_period_ms) / 1000.0)
        eff_refractory_s = max(isi_thresh_s - tau_c_s, 1e-4) if tau_c_s < isi_thresh_s else isi_thresh_s
        if clean_dur_s > 0 and n_sp >= 2:
            expected_rate = 2.0 * eff_refractory_s * (n_sp ** 2) / clean_dur_s
            isi_viol_ratio = float(n_isi_viol / expected_rate) if expected_rate > 0 else 0.0
        else:
            isi_viol_ratio = float("nan")

        # Presence ratio across cumulative observable clean time (never deflated by long masked gaps!)
        n_bins = max(1, int(math.ceil(clean_dur_s / max(1.0, pres_bin_s)))) if clean_dur_s > 0 else 1
        if n_sp > 0 and analysis_spans and clean_dur_s > 0.0:
            obs_parts: list[np.ndarray] = []
            cum_s = 0.0
            for s_sp, e_sp in analysis_spans:
                s_f, e_f = float(s_sp), float(e_sp)
                if e_f <= s_f:
                    continue
                seg_t = times[(times >= s_f) & (times < e_f)]
                if seg_t.size:
                    obs_parts.append(cum_s + (seg_t - s_f))
                cum_s += (e_f - s_f)
            obs_times = np.concatenate(obs_parts) if obs_parts else np.empty(0, dtype=float)
            edges = np.linspace(0.0, max(cum_s, 1e-6), n_bins + 1)
            counts_bin, _ = np.histogram(obs_times, bins=edges)
            presence_ratio = float(np.mean(counts_bin > 0))
        else:
            presence_ratio = 0.0

        # Waveform snippet extraction (up to 1500 evenly sampled spikes for unbiased PCA isolation)
        frames = np.round(times * sf).astype(int)
        if frames.size:
            all_spike_frames_parts.append(frames)
        valid_f = frames[(frames >= pre_f) & (frames < n_frames - post_f)]
        if valid_f.size > 1500:
            pick = np.linspace(0, valid_f.size - 1, 1500, dtype=int)
            valid_f = valid_f[pick]

        peak_ch_idx = 0
        snr = float("nan")
        amp_cutoff = float("nan")
        trough_to_peak_ms = float("nan")
        half_width_ms = float("nan")
        peak_to_trough_ratio = float("nan")
        waveform_asymmetry = float("nan")
        wf_valid = False
        wf_reason = "no_waveforms"

        if valid_f.size >= 3:
            if use_local_iso:
                probe_f = (
                    valid_f[np.linspace(0, valid_f.size - 1, 128, dtype=int)]
                    if valid_f.size > 128
                    else valid_f
                )
                probe_snips = _extract_snippets_batched_f32(wave_recording, probe_f, pre_f, post_f)
                mean_probe = np.mean(probe_snips, axis=0)
                peak_ch_idx = int(np.argmax(np.ptp(mean_probe, axis=0)))
                loc_idx = _select_local_channel_indices(wave_recording, n_ch, peak_ch_idx, max_iso_ch)
                loc_ch_ids = [ch_list[int(i)] for i in loc_idx]
                snips = _extract_snippets_batched_f32(
                    wave_recording, valid_f, pre_f, post_f, channel_ids=loc_ch_ids
                )  # (n_snips, snip_len, k_loc) float32
                local_peak_pos = int(np.searchsorted(loc_idx, peak_ch_idx))
                unit_local_idx[uid] = tuple(int(i) for i in loc_idx)
                unit_valid_frames[uid] = valid_f
                unit_peak_ch[uid] = peak_ch_idx
            else:
                snips = _extract_snippets_batched_f32(
                    wave_recording, valid_f, pre_f, post_f
                )  # (n_snips, snip_len, n_ch) float32
                mean_all = np.mean(snips, axis=0)
                peak_ch_idx = int(np.argmax(np.ptp(mean_all, axis=0)))
                local_peak_pos = peak_ch_idx
                unit_peak_ch[uid] = peak_ch_idx

            # Baseline-center every snippet per channel for PCA isolation features (float32 memory-safe!)
            snips_bc = snips - np.mean(snips[:, :n_base, :], axis=1, keepdims=True)
            unit_wf_flat[uid] = snips_bc.reshape(snips_bc.shape[0], -1)

            ch_snips = snips[:, :, local_peak_pos].astype(np.float64, copy=False)
            mean_wf = np.mean(ch_snips, axis=0)
            p10_wf = np.percentile(ch_snips, 10, axis=0)
            p90_wf = np.percentile(ch_snips, 90, axis=0)

            base = float(np.mean(mean_wf[:n_base]))
            wf_c = mean_wf - base
            trough_idx = int(np.argmin(wf_c))
            trough_amp = float(abs(wf_c[trough_idx]))
            snr = (
                float(trough_amp / ch_sd[peak_ch_idx])
                if (np.isfinite(ch_sd[peak_ch_idx]) and ch_sd[peak_ch_idx] > 0.0)
                else float("nan")
            )
            # Jitter-robust per-spike local trough alignment (±2 samples around template trough)
            t_lo = max(0, trough_idx - 2)
            t_hi = min(snip_len, trough_idx + 3)
            snip_base = np.mean(ch_snips[:, :n_base], axis=1)
            per_spike_troughs = np.min(ch_snips[:, t_lo:t_hi] - snip_base[:, None], axis=1)
            per_spike_amps = np.abs(per_spike_troughs)
            amp_cutoff = _compute_amplitude_cutoff(per_spike_amps)

            # 10x cubic-spline upsampled morphology metrics
            if 1 <= trough_idx <= snip_len - 3:
                up_t = np.linspace(time_ms[0], time_ms[-1], snip_len * 10)
                from scipy.interpolate import CubicSpline

                cs = CubicSpline(time_ms, wf_c)
                up_wf = cs(up_t)
                up_trough = int(np.argmin(up_wf))
                post_seg = up_wf[up_trough:]
                pre_seg = up_wf[: up_trough + 1]
                if post_seg.size >= 3:
                    up_peak_rel = int(np.argmax(post_seg))
                    up_peak = up_trough + up_peak_rel
                    if up_peak > up_trough and up_peak < up_wf.size - 1:
                        trough_to_peak_ms = float(up_t[up_peak] - up_t[up_trough])
                        peak_amp = float(up_wf[up_peak])
                        pre_peak_amp = float(np.max(pre_seg)) if pre_seg.size >= 2 else 0.0
                        denom_asym = abs(peak_amp) + abs(pre_peak_amp)
                        waveform_asymmetry = float((peak_amp - pre_peak_amp) / denom_asym) if denom_asym > 1e-12 else 0.0
                        peak_to_trough_ratio = float(peak_amp / abs(up_wf[up_trough])) if abs(up_wf[up_trough]) > 0 else np.nan
                        half_level = 0.5 * float(up_wf[up_trough])
                        left_cross = np.flatnonzero(up_wf[:up_trough] >= half_level)
                        right_cross = np.flatnonzero(up_wf[up_trough:] >= half_level)
                        if left_cross.size and right_cross.size:
                            half_width_ms = float(up_t[up_trough + int(right_cross[0])] - up_t[int(left_cross[-1])])
                            wf_valid = True
                            wf_reason = "ok"
                        else:
                            wf_reason = "incomplete_half_width_crossing"
                    else:
                        wf_reason = "edge_peak_or_no_repolarization"
                else:
                    wf_reason = "edge_trough"
            else:
                wf_reason = "edge_trough"

            for ti in range(snip_len):
                template_rows.append(
                    {
                        "recording_id": str(recording_id),
                        "unit_key": unit_key,
                        "unit_id": uid,
                        "channel_id": str(channel_ids[peak_ch_idx]),
                        "sample_index": int(ti),
                        "time_ms": float(time_ms[ti]),
                        "mean_uV": float(mean_wf[ti]),
                        "p10_uV": float(p10_wf[ti]),
                        "p90_uV": float(p90_wf[ti]),
                    }
                )

        unit_records.append(
            {
                "uid": uid,
                "unit_key": unit_key,
                "peak_ch_idx": peak_ch_idx,
                "num_spikes": n_sp,
                "snr": snr,
                "isi_viol_frac": isi_viol_frac,
                "isi_viol_ratio": isi_viol_ratio,
                "presence_ratio": presence_ratio,
                "amplitude_cutoff": amp_cutoff,
                "wf_valid": wf_valid,
                "wf_reason": wf_reason,
                "trough_to_peak_ms": trough_to_peak_ms,
                "half_width_ms": half_width_ms,
                "peak_to_trough_ratio": peak_to_trough_ratio,
                "waveform_asymmetry": waveform_asymmetry,
                "isi_hist_0_25ms_json": isi_hist_json,
            }
        )

        if times.size:
            spike_df_parts.append(
                pd.DataFrame(
                    {
                        "recording_id": str(recording_id),
                        "unit_key": unit_key,
                        "unit_id": uid,
                        "mask_key": str(mask_key),
                        "time_s": times.astype(np.float64, copy=False),
                    }
                )
            )

    # Sample deterministic clean spike-free background snippets for single-unit / small-cohort PCA isolation
    cand_bg_arr = np.empty(0, dtype=np.int64)
    if unit_wf_flat and analysis_spans:
        all_sp_sorted = (
            np.sort(np.concatenate(all_spike_frames_parts))
            if all_spike_frames_parts
            else np.empty(0, dtype=int)
        )
        cand_bg: list[int] = []
        guard_f = snip_len + 2
        max_unit_snips = max((int(w.shape[0]) for w in unit_wf_flat.values()), default=0)
        target_bg = max(300, min(1500, max_unit_snips))
        valid_span_bounds: list[tuple[int, int]] = []
        for s_span, e_span in analysis_spans:
            sf_i = max(pre_f, int(math.ceil(float(s_span) * sf)) + pre_f)
            ef_i = min(n_frames - post_f - 1, int(math.floor(float(e_span) * sf)) - post_f - 1)
            if ef_i > sf_i:
                valid_span_bounds.append((sf_i, ef_i))
        total_bg_frames = sum(ef_i - sf_i for sf_i, ef_i in valid_span_bounds)
        step_f = max(snip_len, int(total_bg_frames // max(1, target_bg * 2))) if total_bg_frames > 0 else snip_len
        for sf_i, ef_i in valid_span_bounds:
            pts = np.arange(sf_i, ef_i, step_f, dtype=int)
            for pt in pts:
                if all_sp_sorted.size:
                    pos = int(np.searchsorted(all_sp_sorted, pt))
                    near_left = pos > 0 and abs(int(all_sp_sorted[pos - 1]) - int(pt)) < guard_f
                    near_right = pos < all_sp_sorted.size and abs(int(all_sp_sorted[pos]) - int(pt)) < guard_f
                    if near_left or near_right:
                        continue
                cand_bg.append(int(pt))
                if len(cand_bg) >= target_bg:
                    break
            if len(cand_bg) >= target_bg:
                break
        if len(cand_bg) >= 3:
            cand_bg_arr = np.asarray(cand_bg, dtype=np.int64)

    if use_local_iso:
        # High-channel silicon probes (> max_iso_ch): compute PCA isolation strictly in each unit's
        # local spatial neighborhood so 370+ distant noise channels never cause OOM or dilute Mahalanobis distance!
        iso_by_uid: dict[str, tuple[float, float]] = {uid: (float("nan"), float("nan")) for uid in unit_wf_flat}
        hood_to_uids: dict[tuple[int, ...], list[str]] = {}
        for uid, hood in unit_local_idx.items():
            hood_to_uids.setdefault(hood, []).append(uid)
        for hood, target_uids in hood_to_uids.items():
            hood_set = set(hood)
            loc_ch_ids = [ch_list[i] for i in hood]
            local_wf_map: dict[str, np.ndarray] = {u: unit_wf_flat[u] for u in target_uids if u in unit_wf_flat}
            # Include competing units whose peak channel falls inside this local neighborhood
            for other_u, other_pk in unit_peak_ch.items():
                if other_u in local_wf_map or other_pk not in hood_set:
                    continue
                other_f = unit_valid_frames.get(other_u)
                if other_f is not None and other_f.size >= 3:
                    o_snips = _extract_snippets_batched_f32(
                        wave_recording, other_f, pre_f, post_f, channel_ids=loc_ch_ids
                    )
                    o_bc = o_snips - np.mean(o_snips[:, :n_base, :], axis=1, keepdims=True)
                    local_wf_map[other_u] = o_bc.reshape(o_bc.shape[0], -1)
            bg_loc: np.ndarray | None = None
            if cand_bg_arr.size >= 3:
                bg_snips = _extract_snippets_batched_f32(
                    wave_recording, cand_bg_arr, pre_f, post_f, channel_ids=loc_ch_ids
                )
                bg_bc = bg_snips - np.mean(bg_snips[:, :n_base, :], axis=1, keepdims=True)
                bg_loc = bg_bc.reshape(bg_bc.shape[0], -1)
            local_iso = _compute_isolation_metrics_by_unit(local_wf_map, bg_loc)
            for u in target_uids:
                if u in local_iso:
                    iso_by_uid[u] = local_iso[u]
    else:
        bg_flat: np.ndarray | None = None
        if cand_bg_arr.size >= 3:
            bg_snips = _extract_snippets_batched_f32(wave_recording, cand_bg_arr, pre_f, post_f)
            bg_bc = bg_snips - np.mean(bg_snips[:, :n_base, :], axis=1, keepdims=True)
            bg_flat = bg_bc.reshape(bg_bc.shape[0], -1)
        iso_by_uid = _compute_isolation_metrics_by_unit(unit_wf_flat, bg_flat)

    # Pass 2: Evaluate automatic two-tier screening enforcing ALL configured strict_sua thresholds
    metric_rows: list[dict[str, Any]] = []
    for rec_u in unit_records:
        uid = rec_u["uid"]
        n_sp = int(rec_u["num_spikes"])
        snr = float(rec_u["snr"])
        isi_viol_frac = float(rec_u["isi_viol_frac"])
        isi_viol_ratio = float(rec_u["isi_viol_ratio"])
        presence_ratio = float(rec_u["presence_ratio"])
        amp_cutoff = float(rec_u["amplitude_cutoff"])
        iso_dist, l_ratio = iso_by_uid.get(uid, (float("nan"), float("nan")))

        passes_strict = (
            n_sp >= min_spikes
            and math.isfinite(snr) and snr >= strict_min_snr
            and math.isfinite(isi_viol_ratio) and isi_viol_ratio <= strict_max_isi
            and presence_ratio >= strict_min_pres
            and math.isfinite(amp_cutoff) and amp_cutoff <= strict_max_amp_cutoff
            and math.isfinite(iso_dist) and iso_dist >= strict_min_iso_dist
            and math.isfinite(l_ratio) and l_ratio <= strict_max_l_ratio
        )
        passes_usable = (
            n_sp >= min_spikes
            and math.isfinite(snr) and snr >= max(2.0, strict_min_snr * 0.75)
            and isi_viol_frac <= usable_max_isi
            and presence_ratio >= usable_min_pres
        )
        if passes_strict:
            auto_tier = "strict_sua"
        elif passes_usable:
            auto_tier = "usable_responsive"
        else:
            auto_tier = "excluded"

        metric_rows.append(
            {
                "recording_id": str(recording_id),
                "unit_key": rec_u["unit_key"],
                "unit_id": uid,
                "sorting_mode": str(sorting_mode),
                "sorter_name": str(sorter_name),
                "mask_key": str(mask_key),
                "peak_channel_id": str(channel_ids[int(rec_u["peak_ch_idx"])]),
                "num_spikes": n_sp,
                "clean_duration_s": float(clean_dur_s),
                "firing_rate_hz": float(n_sp / clean_dur_s) if clean_dur_s > 0 else np.nan,
                "snr": snr,
                "isi_violation_fraction": isi_viol_frac,
                "isi_violations_ratio": isi_viol_ratio,
                "presence_ratio": presence_ratio,
                "amplitude_cutoff": amp_cutoff,
                "isolation_distance": iso_dist,
                "l_ratio": l_ratio,
                "waveform_metric_valid": bool(rec_u["wf_valid"]),
                "waveform_metric_qc_reason": str(rec_u["wf_reason"]),
                "trough_to_peak_ms_upsampled": float(rec_u["trough_to_peak_ms"]),
                "negative_half_width_ms_upsampled": float(rec_u["half_width_ms"]),
                "peak_to_trough_ratio_upsampled": float(rec_u["peak_to_trough_ratio"]),
                "waveform_asymmetry": float(rec_u["waveform_asymmetry"]),
                "isi_hist_0_25ms_json": str(rec_u["isi_hist_0_25ms_json"]),
                "auto_tier": auto_tier,
                "single_unit_candidate": bool(auto_tier in {"strict_sua", "usable_responsive"}),
            }
        )

    metrics_df = pd.DataFrame(metric_rows)
    templates_df = pd.DataFrame(template_rows)
    spikes_df = (
        pd.concat(spike_df_parts, ignore_index=True)
        if spike_df_parts
        else pd.DataFrame(columns=["recording_id", "unit_key", "unit_id", "mask_key", "time_s"])
    )
    return metrics_df, templates_df, spikes_df


def _run_threshold_detector_mock(recording: Any, detect_threshold: float = 5.0) -> dict[str, np.ndarray]:
    """Deterministic lightweight detector for synthetic/CI smoke sorting (opt-in `mock_threshold` only)."""
    sf = float(recording.get_sampling_frequency())
    tr = np.asarray(get_traces_in_uV(recording, segment_index=0), dtype=np.float64)
    ch_ids = [str(c) for c in recording.get_channel_ids()]
    refrac = max(1, int(round(0.002 * sf)))
    out: dict[str, np.ndarray] = {}
    uid = 1
    for ci, _ in enumerate(ch_ids):
        v = tr[:, ci]
        sd = float(np.nanmedian(np.abs(v - np.nanmedian(v)))) / 0.6744897501960817
        if not np.isfinite(sd) or sd <= 0:
            continue
        neg = -v
        cross = np.flatnonzero((neg[1:] >= detect_threshold * sd) & (neg[:-1] < detect_threshold * sd)) + 1
        if cross.size == 0:
            continue
        kept = [int(cross[0])]
        for idx in cross[1:]:
            if int(idx) - kept[-1] >= refrac:
                kept.append(int(idx))
        # Align each spike to local trough within +0.5 ms
        half = max(1, int(round(0.0005 * sf)))
        aligned = []
        for k in kept:
            s0, s1 = max(0, k - 1), min(len(v), k + half + 1)
            aligned.append(s0 + int(np.argmin(v[s0:s1])))
        out[f"U{uid:03d}"] = np.asarray(aligned, dtype=float) / sf
        uid += 1
    return out


def _resolve_sorting_jobs(
    mode: str,
    usable_list: Sequence[str],
    tt_groups: Mapping[str, Sequence[str]],
    sort_groups_cfg: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    u_set = set(usable_list)
    if mode == "per_channel":
        return {str(c): [str(c)] for c in usable_list}
    if mode == "tetrode":
        jobs = {str(gid): [str(c) for c in members if str(c) in u_set] for gid, members in tt_groups.items()}
        return {gid: m for gid, m in jobs.items() if m}
    if sort_groups_cfg:
        jobs = {str(gid): [str(c) for c in members if str(c) in u_set] for gid, members in sort_groups_cfg.items()}
        return {gid: m for gid, m in jobs.items() if m}
    return {"grouped": [str(c) for c in usable_list]}


def _resolve_effective_job_geometry(
    mode: str,
    job_channels: Sequence[str],
    geometry_xy: Mapping[str, tuple[float, float]] | None,
) -> tuple[np.ndarray, str, bool]:
    """Return `(coords_2d, geometry_source, is_physical)` actually attached to `job_sort_rec`."""
    is_physical = bool(geometry_xy) and all(c in (geometry_xy or {}) for c in job_channels)
    if is_physical and geometry_xy is not None:
        coords = np.asarray([geometry_xy[c] for c in job_channels], dtype=float)
        return coords, "physical_channel_geometry", True
    if mode == "per_channel":
        return np.asarray([[0.0, 0.0]], dtype=float), "single_contact_origin", False
    angles = np.linspace(0, 2 * np.pi, len(job_channels), endpoint=False)
    coords = np.column_stack([10.0 * np.cos(angles), 10.0 * np.sin(angles)])
    return coords, "computational_nonphysical_tetrode_layout", False


def extract_channel_mua_products(
    recording: Any,
    *,
    recording_id: str,
    usable_channel_ids: Sequence[str],
    bad_intervals: pd.DataFrame | None = None,
    filtering_cfg: Mapping[str, Any] | None = None,
    pad_s: float = 0.5,
    chunk_sec: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract clean-interval channel-level MUA threshold crossings for zero-SUA fallback analyses."""
    fcfg = dict(filtering_cfg or {})
    sf = float(recording.get_sampling_frequency())
    n_frames = int(recording.get_num_frames(segment_index=0))
    duration_s = n_frames / sf if sf > 0 else 0.0
    usable = [str(c) for c in usable_channel_ids]

    sp_cols = ["recording_id", "channel_id", "mua_key", "time_s", "amplitude_uV"]
    sum_cols = [
        "recording_id", "channel_id", "mua_key", "mask_key",
        "n_mua_spikes", "clean_duration_s", "mean_mua_rate_hz", "threshold_uV",
    ]
    if not usable or duration_s <= 0.0 or sf <= 0.0:
        return pd.DataFrame(columns=sp_cols), pd.DataFrame(columns=sum_cols)

    lo_hz = float(fcfg.get("mua_low_hz", 300.0))
    hi_hz = min(float(fcfg.get("mua_high_hz", 6000.0)), 0.45 * sf)
    mad_k = float(fcfg.get("mua_threshold_mad_k", 4.5))
    guard_s = max(0.0, float(fcfg.get("mua_edge_guard_ms", 10.0)) / 1000.0)
    refrac = max(1, int(round(0.0008 * sf)))
    use_bp = sf > 2.2 * lo_hz and hi_hz > lo_hz + 10.0
    sos = signal.butter(2, [lo_hz / (0.5 * sf), hi_hz / (0.5 * sf)], btype="bandpass", output="sos") if use_bp else None

    # Compute per-channel clean analysis spans (subtracting domain masks + edge guard)
    clean_spans_by_ch: dict[str, list[tuple[float, float]]] = {}
    for cid in usable:
        ex = domain_masks_for_recording(
            bad_intervals, recording_id, domain="WBC", channel_ids=[cid], pad_s=pad_s, total_duration_s=duration_s
        )
        raw_clean = subtract_intervals(0.0, duration_s, ex)
        guarded = [(s + guard_s, e - guard_s) for s, e in raw_clean if (e - guard_s) > (s + guard_s)]
        clean_spans_by_ch[cid] = guarded

    # Pass 1: Estimate robust MAD threshold strictly from clean spans per channel (never raw startup artifacts!)
    target_est_frames = min(n_frames, max(256, int(round(15.0 * sf))))
    ch_sd = np.full(len(usable), np.nan, dtype=np.float64)
    for ci, cid in enumerate(usable):
        spans = clean_spans_by_ch[cid]
        clean_bp_parts: list[np.ndarray] = []
        collected = 0
        for s_sp, e_sp in spans:
            if collected >= target_est_frames:
                break
            sf_i = max(0, min(n_frames, int(math.ceil(float(s_sp) * sf))))
            ef_i = max(sf_i, min(n_frames, int(math.floor(float(e_sp) * sf))))
            if ef_i - sf_i < 32:
                continue
            take = min(ef_i - sf_i, target_est_frames - collected)
            seg = np.asarray(
                get_traces_in_uV(recording, segment_index=0, start_frame=sf_i, end_frame=sf_i + take, channel_ids=[cid]),
                dtype=np.float64,
            ).reshape(-1)
            fin_s = np.isfinite(seg)
            if not fin_s.all():
                med_s = float(np.nanmedian(seg)) if fin_s.any() else 0.0
                seg = np.where(fin_s, seg, med_s)
            seg_bp = signal.sosfiltfilt(sos, seg) if (sos is not None and seg.size >= 32) else (seg - float(np.median(seg)))
            clean_bp_parts.append(seg_bp)
            collected += int(seg.size)
        if not clean_bp_parts and n_frames >= 32:
            seg = np.asarray(
                get_traces_in_uV(recording, segment_index=0, start_frame=0, end_frame=target_est_frames, channel_ids=[cid]),
                dtype=np.float64,
            ).reshape(-1)
            seg = np.where(np.isfinite(seg), seg, 0.0)
            clean_bp_parts.append(signal.sosfiltfilt(sos, seg) if (sos is not None and seg.size >= 32) else (seg - float(np.median(seg))))
        if clean_bp_parts:
            pooled_bp = np.concatenate(clean_bp_parts)
            sd_v = float(np.median(np.abs(pooled_bp - float(np.median(pooled_bp)))) / 0.6744897501960817)
            if np.isfinite(sd_v) and sd_v > 1e-9:
                ch_sd[ci] = sd_v
    ch_thresh = np.where(np.isfinite(ch_sd) & (ch_sd > 1e-9), mad_k * ch_sd, np.nan)

    # Pass 2: Overlap-padded chunked streaming peak detection strictly inside clean guarded spans
    chunk_f = max(256, int(round(float(chunk_sec) * sf)))
    pad_f = min(int(round(0.10 * sf)), max(0, n_frames // 4)) if sos is not None else 0
    spike_rows: list[dict[str, Any]] = []
    counts_by_ch = {cid: 0 for cid in usable}
    for f0 in range(0, n_frames, chunk_f):
        f1 = min(n_frames, f0 + chunk_f)
        read_s = max(0, f0 - pad_f)
        read_e = min(n_frames, f1 + pad_f)
        arr = np.asarray(
            get_traces_in_uV(recording, segment_index=0, start_frame=read_s, end_frame=read_e, channel_ids=usable),
            dtype=np.float64,
        )
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[0] < 32:
            continue
        fin = np.isfinite(arr)
        if not fin.all():
            arr = np.where(fin, arr, 0.0)
        bp_pad = signal.sosfiltfilt(sos, arr, axis=0) if sos is not None else (arr - np.median(arr, axis=0, keepdims=True))
        inner_l = f0 - read_s
        bp = bp_pad[inner_l : inner_l + (f1 - f0), :]
        for ci, cid in enumerate(usable):
            thr = float(ch_thresh[ci])
            spans = clean_spans_by_ch[cid]
            if not (np.isfinite(thr) and thr > 0.0) or not spans:
                continue
            neg = -bp[:, ci]
            peaks, _ = signal.find_peaks(neg, height=thr, distance=refrac)
            if not peaks.size:
                continue
            t_p = (f0 + peaks) / sf
            keep = mask_times_to_intervals(t_p, spans)
            if not np.any(keep):
                continue
            kept_t = t_p[keep]
            kept_amp = neg[peaks[keep]]
            mua_key = f"{recording_id}__mua__{cid}"
            counts_by_ch[cid] += int(kept_t.size)
            for tv, av in zip(kept_t.tolist(), kept_amp.tolist()):
                spike_rows.append(
                    {
                        "recording_id": str(recording_id),
                        "channel_id": cid,
                        "mua_key": mua_key,
                        "time_s": float(tv),
                        "amplitude_uV": float(av),
                    }
                )

    sum_rows: list[dict[str, Any]] = []
    for ci, cid in enumerate(usable):
        cdur = total_interval_duration(clean_spans_by_ch[cid])
        cnt = int(counts_by_ch[cid])
        sum_rows.append(
            {
                "recording_id": str(recording_id),
                "channel_id": cid,
                "mua_key": f"{recording_id}__mua__{cid}",
                "mask_key": f"mua__{cid}",
                "n_mua_spikes": cnt,
                "clean_duration_s": float(cdur),
                "mean_mua_rate_hz": float(cnt / cdur) if cdur > 0.0 else np.nan,
                "threshold_uV": float(ch_thresh[ci]) if np.isfinite(ch_thresh[ci]) else np.nan,
            }
        )
    return (
        pd.DataFrame(spike_rows, columns=sp_cols) if spike_rows else pd.DataFrame(columns=sp_cols),
        pd.DataFrame(sum_rows, columns=sum_cols) if sum_rows else pd.DataFrame(columns=sum_cols),
    )


def compute_sorting_provenance_binding(
    *,
    recording_id: str,
    recording_row: Mapping[str, Any] | None,
    usable_channel_ids: Sequence[str],
    bad_intervals: pd.DataFrame | None,
    hardware_cfg: Mapping[str, Any],
    pipeline_cfg: Mapping[str, Any],
    input_reference_status: str = "unknown",
    region_by_channel: Mapping[str, str] | None = None,
    geometry_xy: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Compute deterministic provenance hashes binding spike sorting to raw WBC source, config, reference & QC masks."""
    row = dict(recording_row or {})

    def _pick(pref_k: str, base_k: str) -> str:
        for k in (pref_k, base_k):
            v = row.get(k)
            if v is not None and not (isinstance(v, float) and np.isnan(v)) and not pd.isna(v):
                s = str(v).strip()
                if s:
                    return s
        return ""

    def _norm_num_str(s: str) -> str:
        if not s:
            return ""
        try:
            f = float(s)
            if np.isfinite(f):
                return f"{f:.6f}"
        except ValueError:
            pass
        return s

    def _norm_stream_id(s: str) -> str:
        if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
            return s[:-2]
        return s

    raw_fpath = _pick("wbc_file_path", "file_path")
    resolved_fpath = str(Path(raw_fpath).expanduser().resolve()) if raw_fpath else ""
    source_fp = input_fingerprint(resolved_fpath) if resolved_fpath else {"kind": "unspecified"}

    stream_spec = {
        "file_format": _pick("wbc_file_format", "file_format").lower(),
        "sampling_rate_hz": _norm_num_str(_pick("wbc_sampling_rate_hz", "sampling_rate_hz")),
        "dtype": _pick("wbc_dtype", "dtype"),
        "num_channels": _norm_num_str(_pick("wbc_num_channels", "num_channels")),
        "channel_ids": _pick("wbc_channel_ids", "channel_ids"),
        "stream_id": _norm_stream_id(_pick("wbc_stream_id", "stream_id")),
        "stream_name": _pick("wbc_stream_name", "stream_name"),
        "gain_to_uV": _norm_num_str(_pick("wbc_gain_to_uV", "gain_to_uV")),
        "wb_input_reference": str(input_reference_status or _pick("wb_input_reference", "wb_input_reference") or "unknown").strip().lower(),
    }

    elec = str(hardware_cfg.get("electrode_type", "")).strip().lower()
    mode = str(hardware_cfg.get("sorting_mode", "")).strip().lower()
    sort_cfg = dict(pipeline_cfg.get("sorting") or {})
    filt_cfg = dict(pipeline_cfg.get("filtering") or {})
    qc_cfg = dict(pipeline_cfg.get("qc") or {})
    sorter_name = str(hardware_cfg.get("sorter_name") or sort_cfg.get("primary_sorter", "mountainsort5")).strip().lower()
    spike_ref = str(hardware_cfg.get("spike_reference", "none")).strip().lower()
    ref_scope = str(hardware_cfg.get("spike_reference_scope", "sorting_group")).strip().lower()

    usable_str = [str(c) for c in usable_channel_ids]
    tt_groups_cfg = hardware_cfg.get("tetrode_groups") or {}
    sort_groups_cfg = hardware_cfg.get("sorting_groups") or {}
    jobs_map = _resolve_sorting_jobs(mode, usable_str, tt_groups_cfg, sort_groups_cfg)

    # Hash the EXACT effective coordinates & geometry source attached to every sorting job
    # (captures switching from default computational tetrode/origin layout to physical coordinates!)
    effective_job_geom: dict[str, dict[str, Any]] = {}
    for jid, jchs in sorted(jobs_map.items()):
        coords_j, gsrc_j, is_phys_j = _resolve_effective_job_geometry(mode, jchs, geometry_xy)
        effective_job_geom[str(jid)] = {
            "channels": list(jchs),
            "geometry_source": gsrc_j,
            "is_physical": bool(is_phys_j),
            "coords_um": [[round(float(xy[0]), 4), round(float(xy[1]), 4)] for xy in coords_j],
        }
    ref_geom_bound = (
        {str(k): [round(float(v[0]), 4), round(float(v[1]), 4)] for k, v in sorted((geometry_xy or {}).items())}
        if (spike_ref != "none" and ref_scope == "local_geometry" and geometry_xy)
        else {}
    )
    reg_bound = (
        {str(k): str(v) for k, v in sorted((region_by_channel or {}).items())}
        if spike_ref != "none" and region_by_channel
        else {}
    )

    topology_and_params = {
        "electrode_type": elec,
        "sorting_mode": mode,
        "sorter_name": sorter_name,
        "spike_reference": spike_ref,
        "spike_reference_scope": ref_scope,
        "tetrode_groups": tt_groups_cfg,
        "sorting_groups": sort_groups_cfg,
        "reference_groups": hardware_cfg.get("reference_groups") or {},
        "sorting_reference_map": hardware_cfg.get("sorting_reference_map") or {},
        "allow_irregular_tetrode_groups": bool(hardware_cfg.get("allow_irregular_tetrode_groups", False)),
        "allow_overlapping_reference_groups": bool(hardware_cfg.get("allow_overlapping_reference_groups", False)),
        "allow_rereference_nonnative_input": bool(hardware_cfg.get("allow_rereference_nonnative_input", False)),
        "allow_cross_region_reference": bool(hardware_cfg.get("allow_cross_region_reference", False)),
        "spike_reference_local_radius_um": list(hardware_cfg.get("spike_reference_local_radius_um", (30.0, 100.0))),
        "spike_reference_insufficient_neighbor_policy": str(hardware_cfg.get("spike_reference_insufficient_neighbor_policy", "error")),
        "sorting_cfg": sort_cfg,
        "filtering_cfg": filt_cfg,
        "mask_padding_sec": round(float(qc_cfg.get("mask_padding_sec", 0.5)), 6),
        "random_seed": int((pipeline_cfg.get("project") or {}).get("random_seed", 1729)),
        "region_by_channel_for_reference": reg_bound,
        "effective_job_geometry": effective_job_geom,
        "reference_local_geometry": ref_geom_bound,
    }

    wbc_masks_canonical: list[tuple[str, str, float, float]] = []
    if bad_intervals is not None and not bad_intervals.empty:
        sub = bad_intervals.copy()
        if "recording_id" in sub.columns:
            sub = sub.loc[sub["recording_id"].astype(str) == str(recording_id)]
        if "stream_id" in sub.columns:
            st_col = sub["stream_id"].fillna("").astype(str).str.strip().str.upper()
            st_col = st_col.replace({"": "GLOBAL", "NAN": "GLOBAL", "NONE": "GLOBAL"})
            sub = sub.loc[st_col.isin({"WBC", "SPIKE", "GLOBAL"})]
        for r in sub.itertuples(index=False):
            st_v = str(getattr(r, "stream_id", "") or "").strip().upper()
            if st_v in {"", "NAN", "NONE"}:
                st_v = "GLOBAL"
            ch_v = str(getattr(r, "channel_id", "") or "").strip()
            if ch_v.lower() == "nan":
                ch_v = ""
            s_v = round(float(getattr(r, "start_s", 0.0)), 6)
            e_v = round(float(getattr(r, "stop_s", 0.0)), 6)
            if np.isfinite(s_v) and np.isfinite(e_v) and e_v > s_v:
                wbc_masks_canonical.append((st_v, ch_v, s_v, e_v))
    wbc_masks_canonical.sort()

    qc_and_masks = {
        "usable_channel_ids": [str(c) for c in usable_channel_ids],
        "wbc_bad_intervals": wbc_masks_canonical,
    }

    return {
        "wbc_source_path": resolved_fpath,
        "wbc_source_fingerprint": source_fp,
        "wbc_stream_spec_sha256": canonical_json_sha256(stream_spec),
        "sorting_topology_and_params_sha256": canonical_json_sha256(topology_and_params),
        "wbc_qc_and_masks_sha256": canonical_json_sha256(qc_and_masks),
    }


def sort_recording(
    recording: Any,
    *,
    recording_id: str,
    usable_channel_ids: Sequence[str],
    bad_intervals: pd.DataFrame,
    hardware_cfg: Mapping[str, Any],
    pipeline_cfg: Mapping[str, Any],
    sorting_dir: Path,
    prepared_wbc_dir: Path,
    input_reference_status: str = "unknown",
    region_by_channel: Mapping[str, str] | None = None,
    geometry_xy: Mapping[str, tuple[float, float]] | None = None,
    recording_row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run fail-closed masked spike sorting with continuous-axis tapered blanking & explicit referencing."""
    import spikeinterface.preprocessing as spre
    import spikeinterface.sorters as ss

    elec = str(hardware_cfg.get("electrode_type", "")).strip().lower()
    mode = str(hardware_cfg.get("sorting_mode", "")).strip().lower()
    sorter_name = str(hardware_cfg.get("sorter_name") or pipeline_cfg.get("sorting", {}).get("primary_sorter", "mountainsort5")).strip().lower()
    spike_ref = str(hardware_cfg.get("spike_reference", "none")).strip().lower()
    ref_scope = str(hardware_cfg.get("spike_reference_scope", "sorting_group")).strip().lower()
    tt_groups = hardware_cfg.get("tetrode_groups") or {}
    sort_groups_cfg = hardware_cfg.get("sorting_groups") or {}
    ref_groups_cfg = hardware_cfg.get("reference_groups") or {}
    sort_ref_map = hardware_cfg.get("sorting_reference_map") or {}
    allow_irreg = bool(hardware_cfg.get("allow_irregular_tetrode_groups", False))
    allow_overlap_ref = bool(hardware_cfg.get("allow_overlapping_reference_groups", False))
    allow_reref = bool(hardware_cfg.get("allow_rereference_nonnative_input", False))
    allow_cross_reg = bool(hardware_cfg.get("allow_cross_region_reference", False))
    local_radius = tuple(hardware_cfg.get("spike_reference_local_radius_um", (30.0, 100.0)))
    insuff_policy = str(hardware_cfg.get("spike_reference_insufficient_neighbor_policy", "error"))

    usable_list = [str(c) for c in usable_channel_ids]
    has_real_geom = bool(geometry_xy) and all(c in (geometry_xy or {}) for c in usable_list)

    hw_errors = validate_hardware_sorting_contract(
        electrode_type=elec,
        sorting_mode=mode,
        sorter_name=sorter_name,
        tetrode_groups=tt_groups,
        allow_irregular_tetrode_groups=allow_irreg,
        sorting_groups=sort_groups_cfg,
        spike_reference=spike_ref,
        spike_reference_scope=ref_scope,
        reference_groups=ref_groups_cfg,
        sorting_reference_map=sort_ref_map,
        allow_overlapping_reference_groups=allow_overlap_ref,
        has_real_geometry=has_real_geom,
    )
    if hw_errors:
        raise ValueError("Hardware/sorting contract violation: " + "; ".join(e["message"] for e in hw_errors))

    ref_input_audit = validate_input_reference_status(
        input_reference_status,
        spike_ref,
        allow_rereference_nonnative_input=allow_reref,
        context=f"{recording_id} WBC",
    )

    sf = float(recording.get_sampling_frequency())
    n_frames = int(recording.get_num_frames(segment_index=0))
    duration_s = n_frames / sf if sf > 0 else 0.0

    filt_cfg = pipeline_cfg.get("filtering", {})
    sort_cfg = pipeline_cfg.get("sorting", {})
    qc_cfg = pipeline_cfg.get("qc", {})
    cur_cfg = pipeline_cfg.get("curation", {})
    seed = int(pipeline_cfg.get("project", {}).get("random_seed", 1729))

    pad_s = float(qc_cfg.get("mask_padding_sec", 0.5))
    taper_ms = float(sort_cfg.get("silence_taper_ms", 3.0))
    boundary_ms = float(sort_cfg.get("boundary_exclusion_ms", 20.0))
    censored_ms = float(sort_cfg.get("censored_period_ms", 0.5))
    if boundary_ms < taper_ms:
        raise ValueError(
            f"sorting.boundary_exclusion_ms ({boundary_ms}) must be >= sorting.silence_taper_ms ({taper_ms})."
        )
    sp_lo = float(filt_cfg.get("spike_low_hz", 300.0))
    sp_hi = min(float(filt_cfg.get("spike_high_hz", 6000.0)), 0.45 * sf)
    sp_ftype = str(filt_cfg.get("spike_filter_type", "butter")).strip().lower()
    sp_order = int(filt_cfg.get("spike_filter_order", 4))
    wf_lo = float(filt_cfg.get("waveform_low_hz", sp_lo))
    wf_hi = min(float(filt_cfg.get("waveform_high_hz", sp_hi)), 0.45 * sf)
    wf_ftype = str(filt_cfg.get("waveform_filter_type", sp_ftype)).strip().lower()
    wf_order = int(filt_cfg.get("waveform_filter_order", sp_order))

    import inspect

    _bp_sig_params = set(inspect.signature(spre.bandpass_filter).parameters.keys())

    def _bandpass(rec_in: Any, lo_hz: float, hi_hz: float, ftype: str, order: int) -> Any:
        kw: dict[str, Any] = {"freq_min": lo_hz, "freq_max": hi_hz, "dtype": "float32"}
        if "ftype" in _bp_sig_params:
            kw["ftype"] = ftype
        if "filter_order" in _bp_sig_params:
            kw["filter_order"] = int(order)
        return spre.bandpass_filter(rec_in, **kw)

    sub_rec = recording.select_channels(usable_list)

    # Resolve sorting jobs
    sorting_jobs = _resolve_sorting_jobs(mode, usable_list, tt_groups, sort_groups_cfg)

    # Resolve independent reference groups BEFORE splitting into sorting jobs
    if spike_ref != "none":
        if ref_scope == "hardware_group":
            resolved_ref_groups = {
                gid: [c for c in members if c in set(usable_list)]
                for gid, members in ref_groups_cfg.items()
            }
        elif ref_scope == "region":
            if not region_by_channel:
                raise ValueError("spike_reference_scope='region' requires complete authoritative region_by_channel")
            resolved_ref_groups = {}
            for c in usable_list:
                reg = region_by_channel.get(c)
                if not reg:
                    raise ValueError(f"Channel {c!r} missing region mapping for region-scoped reference")
                resolved_ref_groups.setdefault(str(reg), []).append(c)
        elif ref_scope == "local_geometry":
            resolved_ref_groups = {"local_geometry": usable_list}
        else:
            resolved_ref_groups = dict(sorting_jobs)
        region_audit = audit_cross_region_reference(
            resolved_ref_groups, region_by_channel, allow_cross_region_reference=allow_cross_reg
        )
    else:
        resolved_ref_groups = {}
        region_audit = {"status": "no_offline_reference", "cross_region_groups": [], "override_used": False}

    sorting_dir.mkdir(parents=True, exist_ok=True)
    prepared_wbc_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: list[pd.DataFrame] = []
    all_templates: list[pd.DataFrame] = []
    all_spikes: list[pd.DataFrame] = []
    all_intervals: list[pd.DataFrame] = []
    ref_prov_rows: list[dict[str, Any]] = []
    geom_prov_rows: list[dict[str, Any]] = []
    # Cache shared population-wide centered+tapered+referenced graphs so multi-job sorting
    # (e.g. per_channel / tetrode under hardware_group or local_geometry) builds 384-ch graphs ONCE.
    prep_graph_cache: dict[tuple[tuple[str, ...], str], tuple[Any, Any, dict[str, list[str]]]] = {}

    for job_id, job_channels in sorting_jobs.items():
        # Determine reference population channels for this job
        if spike_ref == "none":
            prep_channels = list(job_channels)
            job_ref_groups: dict[str, list[str]] = {}
            mask_key = str(job_id)
            pop_key = (tuple(prep_channels), "none")
        elif ref_scope == "local_geometry":
            prep_channels = list(usable_list)
            job_ref_groups = resolved_ref_groups
            mask_key = f"localgeom__{job_id}"
            pop_key = (tuple(prep_channels), "local_geometry")
        else:
            if sort_ref_map and job_id in sort_ref_map:
                rg_id = sort_ref_map[job_id]
                prep_channels = list(resolved_ref_groups[rg_id])
                job_ref_groups = {rg_id: prep_channels}
            else:
                # Find reference group covering job_channels
                matching = [
                    (rg_id, members)
                    for rg_id, members in resolved_ref_groups.items()
                    if set(job_channels).issubset(set(members))
                ]
                if not matching:
                    raise ValueError(f"No reference group covers sorting job {job_id!r} ({job_channels})")
                rg_id, prep_channels = matching[0]
                job_ref_groups = {rg_id: list(prep_channels)}
            mask_key = f"ref_{rg_id}__{job_id}"
            pop_key = (tuple(prep_channels), f"ref_{rg_id}")

        # Union masks across full reference preparation population so no bad contact exports artifacts via CAR/CMR
        masked_s = domain_masks_for_recording(
            bad_intervals,
            recording_id,
            domain="WBC",
            channel_ids=prep_channels,
            pad_s=pad_s,
            total_duration_s=duration_s,
        )
        iv_df = build_clean_interval_map(
            recording_id=recording_id,
            mask_key=mask_key,
            mask_channels=prep_channels,
            masked_intervals_s=masked_s,
            total_duration_s=duration_s,
            boundary_exclusion_ms=boundary_ms,
            silence_taper_ms=taper_ms,
        )
        all_intervals.append(iv_df)
        analysis_spans = list(zip(iv_df["analysis_start_s"].tolist(), iv_df["analysis_stop_s"].tolist()))

        if pop_key in prep_graph_cache:
            sort_ref_rec, wave_ref_rec, nb_map = prep_graph_cache[pop_key]
        else:
            prep_rec = sub_rec.select_channels(prep_channels)
            # Remove per-channel DC baseline BEFORE half-cosine blanking to prevent DC-step bandpass ringing!
            try:
                centered_rec = spre.center(prep_rec, mode="median", dtype="float32")
            except Exception:
                centered_rec = prep_rec
            # Apply continuous-axis half-cosine tapered blanking BEFORE filtering!
            tapered = TaperedMaskRecording(centered_rec, masked_intervals_s=masked_s, taper_ms=taper_ms)

            # Bandpass filter for waveform branch (and MS5 sorting branch) honoring configured filter type & order
            wave_filt = _bandpass(tapered, wf_lo, wf_hi, wf_ftype, wf_order)
            if sorter_name == "kilosort4":
                sort_base = tapered  # Kilosort4 owns its internal HPF on continuous tapered axis
            elif wf_lo == sp_lo and wf_hi == sp_hi and wf_ftype == sp_ftype and wf_order == sp_order:
                sort_base = wave_filt
            else:
                sort_base = _bandpass(tapered, sp_lo, sp_hi, sp_ftype, sp_order)

            # Apply explicit CAR/CMR lazily BEFORE splitting into sorting job
            sort_ref_rec, nb_map = apply_explicit_reference(
                sort_base,
                method=spike_ref,
                scope=ref_scope,
                reference_groups=job_ref_groups,
                geometry_xy=geometry_xy,
                local_radius_um=(float(local_radius[0]), float(local_radius[1])),
                insufficient_neighbor_policy=insuff_policy,
            )
            if sort_base is wave_filt:
                wave_ref_rec = sort_ref_rec
            else:
                wave_ref_rec, _ = apply_explicit_reference(
                    wave_filt,
                    method=spike_ref,
                    scope=ref_scope,
                    reference_groups=job_ref_groups,
                    geometry_xy=geometry_xy,
                    local_radius_um=(float(local_radius[0]), float(local_radius[1])),
                    insufficient_neighbor_policy=insuff_policy,
                )
            prep_graph_cache[pop_key] = (sort_ref_rec, wave_ref_rec, nb_map)

        # Slice to the sorting job's contacts
        job_sort_rec = sort_ref_rec.select_channels(job_channels)
        job_wave_rec = wave_ref_rec.select_channels(job_channels)

        # Attach physical or documented computational coordinates
        coords, geom_src, is_physical = _resolve_effective_job_geometry(mode, job_channels, geometry_xy)
        job_sort_rec.set_channel_locations(coords, channel_ids=job_channels)
        job_wave_rec.set_channel_locations(coords, channel_ids=job_channels)

        for idx_c, c in enumerate(job_channels):
            geom_prov_rows.append(
                {
                    "recording_id": recording_id,
                    "sorting_group": job_id,
                    "channel_id": c,
                    "x_um": float(coords[idx_c, 0]),
                    "y_um": float(coords[idx_c, 1]),
                    "geometry_source": geom_src,
                    "geometry_is_physical": bool(is_physical),
                }
            )
            ref_prov_rows.append(
                {
                    "recording_id": recording_id,
                    "sorting_group": job_id,
                    "channel_id": c,
                    "reference_method": spike_ref,
                    "reference_scope": ref_scope if spike_ref != "none" else "as_recorded",
                    "applied_neighbors": ";".join(nb_map.get(c, [])),
                    "input_reference_status": ref_input_audit["input_reference_status"],
                    "rereference_override_used": ref_input_audit["rereference_override_used"],
                    "region_safety_status": region_audit["status"],
                }
            )

        # Persist chunked binary cache for reproducible sorting & waveform extraction
        job_slug = safe_slug(job_id)
        job_bin_dir = prepared_wbc_dir / f"job_{job_slug}"
        if job_bin_dir.exists():
            shutil.rmtree(job_bin_dir)
        saved_wave = job_wave_rec.save(
            format="binary", folder=job_bin_dir / "wave", n_jobs=1, chunk_duration="1s", progress_bar=False
        )
        if sorter_name != "kilosort4" and wf_lo == sp_lo and wf_hi == sp_hi and wf_ftype == sp_ftype and wf_order == sp_order:
            saved_sort = saved_wave
        else:
            saved_sort = job_sort_rec.save(
                format="binary", folder=job_bin_dir / "sort", n_jobs=1, chunk_duration="1s", progress_bar=False
            )

        # Run sorter
        unit_spikes_s: dict[str, np.ndarray] = {}
        if sorter_name == "mock_threshold":
            unit_spikes_s = _run_threshold_detector_mock(
                saved_wave, detect_threshold=float(sort_cfg.get("detect_threshold", 5.0))
            )
        else:
            sorter_out = sorting_dir / f"sorter_work_{job_slug}"
            if sorter_out.exists():
                shutil.rmtree(sorter_out)
            np.random.seed(seed)
            if sorter_name == "mountainsort5":
                defaults_ms5 = ss.get_default_sorter_params("mountainsort5")
                ms_params: dict[str, Any] = {
                    "detect_sign": -1,
                    "detect_threshold": float(sort_cfg.get("detect_threshold", 5.5)),
                    "npca_per_channel": int(sort_cfg.get("npca_per_channel", 3)),
                    "filter": False,
                    "whiten": True,
                    "scheme2_training_duration_sec": min(300, max(10, int(duration_s))),
                    "n_jobs": 1,
                    "progress_bar": False,
                }
                if mode in {"per_channel", "tetrode"}:
                    for rad_key in (
                        "snippet_mask_radius",
                        "scheme1_detect_channel_radius",
                        "scheme2_phase1_detect_channel_radius",
                        "scheme2_detect_channel_radius",
                        "detect_channel_radius",
                    ):
                        if rad_key in defaults_ms5:
                            ms_params[rad_key] = None
                ms_params = {k: v for k, v in ms_params.items() if k in defaults_ms5}
                sorting_obj = ss.run_sorter(
                    "mountainsort5",
                    saved_sort,
                    folder=sorter_out,
                    remove_existing_folder=True,
                    verbose=False,
                    **ms_params,
                )
            elif sorter_name == "kilosort4":
                ks_params = {
                    "highpass_cutoff": float(sp_lo),
                    "do_CAR": False,  # ALWAYS disabled; explicit reference already applied
                    "do_correction": bool(sort_cfg.get("kilosort4_do_correction", True)),
                    "torch_device": str(sort_cfg.get("kilosort4_torch_device", "auto")),
                }
                sorting_obj = ss.run_sorter(
                    "kilosort4",
                    saved_sort,
                    folder=sorter_out,
                    remove_existing_folder=True,
                    verbose=False,
                    **ks_params,
                )
            else:
                sorting_obj = ss.run_sorter(
                    sorter_name,
                    saved_sort,
                    folder=sorter_out,
                    remove_existing_folder=True,
                    verbose=False,
                )
            for u in sorting_obj.get_unit_ids():
                frames = np.asarray(sorting_obj.get_unit_spike_train(unit_id=u, segment_index=0), dtype=float)
                unit_spikes_s[str(u)] = frames / sf

        m_df, t_df, sp_df = _compute_unit_metrics_and_templates(
            recording_id=recording_id,
            sorting_mode=mode,
            sorter_name=sorter_name,
            mask_key=mask_key,
            channel_ids=job_channels,
            wave_recording=saved_wave,
            unit_spikes_s=unit_spikes_s,
            analysis_spans=analysis_spans,
            curation_cfg=cur_cfg,
            censored_period_ms=censored_ms,
        )
        all_metrics.append(m_df)
        all_templates.append(t_df)
        all_spikes.append(sp_df)

    non_empty_metrics = [d for d in all_metrics if not d.empty]
    metrics_df = pd.concat(non_empty_metrics, ignore_index=True) if non_empty_metrics else pd.DataFrame()
    if metrics_df.empty:
        metrics_df = pd.DataFrame(
            columns=[
                "recording_id", "unit_key", "unit_id", "sorting_mode", "sorter_name",
                "mask_key", "peak_channel_id", "num_spikes", "clean_duration_s",
                "firing_rate_hz", "snr", "isi_violation_fraction", "isi_violations_ratio",
                "presence_ratio", "amplitude_cutoff", "isolation_distance", "l_ratio",
                "waveform_metric_valid", "waveform_metric_qc_reason",
                "trough_to_peak_ms_upsampled", "negative_half_width_ms_upsampled",
                "peak_to_trough_ratio_upsampled", "waveform_asymmetry", "isi_hist_0_25ms_json",
                "auto_tier", "single_unit_candidate",
            ]
        )
    non_empty_templates = [d for d in all_templates if not d.empty]
    templates_df = pd.concat(non_empty_templates, ignore_index=True) if non_empty_templates else pd.DataFrame(
        columns=["recording_id", "unit_key", "unit_id", "channel_id", "sample_index", "time_ms", "mean_uV", "p10_uV", "p90_uV"]
    )
    non_empty_spikes = [d for d in all_spikes if not d.empty]
    spikes_df = pd.concat(non_empty_spikes, ignore_index=True) if non_empty_spikes else pd.DataFrame(
        columns=["recording_id", "unit_key", "unit_id", "mask_key", "time_s"]
    )
    # Section B: Optional channel-level MUA fallback stream on usable contacts (respecting bad_intervals + edge guard)
    n_mua_channels = 0
    if bool(sort_cfg.get("enable_channel_mua", True)):
        mua_sp_df, mua_sum_df = extract_channel_mua_products(
            sub_rec,
            recording_id=recording_id,
            usable_channel_ids=usable_list,
            bad_intervals=bad_intervals,
            filtering_cfg=filt_cfg,
            pad_s=pad_s,
        )
        write_table_pair(sorting_dir, "channel_mua_spikes", mua_sp_df)
        write_table_pair(sorting_dir, "channel_mua_summary", mua_sum_df)
        n_mua_channels = int(len(mua_sum_df))
        mua_guard_ms = float(filt_cfg.get("mua_edge_guard_ms", 10.0))
        for cid in usable_list:
            mua_masked_s = domain_masks_for_recording(
                bad_intervals,
                recording_id,
                domain="WBC",
                channel_ids=[cid],
                pad_s=pad_s,
                total_duration_s=duration_s,
            )
            mua_iv_df = build_clean_interval_map(
                recording_id=recording_id,
                mask_key=f"mua__{cid}",
                mask_channels=[cid],
                masked_intervals_s=mua_masked_s,
                total_duration_s=duration_s,
                boundary_exclusion_ms=mua_guard_ms,
                silence_taper_ms=None,
            )
            all_intervals.append(mua_iv_df)

    non_empty_intervals = [d for d in all_intervals if not d.empty]
    intervals_df = pd.concat(non_empty_intervals, ignore_index=True) if non_empty_intervals else pd.DataFrame()

    write_table_pair(sorting_dir, "quality_metrics_automatic", metrics_df)
    write_table_pair(sorting_dir, "waveform_templates", templates_df)
    write_table_pair(sorting_dir, "sorted_spikes_raw", spikes_df)
    write_table_pair(sorting_dir, "clean_interval_map", intervals_df)
    pd.DataFrame(ref_prov_rows).to_csv(sorting_dir / "reference_provenance.csv", index=False)
    pd.DataFrame(geom_prov_rows).to_csv(sorting_dir / "geometry_provenance.csv", index=False)

    summary = {
        "recording_id": str(recording_id),
        "electrode_type": elec,
        "sorting_mode": mode,
        "sorter_name": sorter_name,
        "spike_reference": spike_ref,
        "spike_reference_scope": ref_scope if spike_ref != "none" else "as_recorded",
        "taper_ms": taper_ms,
        "boundary_exclusion_ms": boundary_ms,
        "n_units_total": int(len(metrics_df)),
        "n_auto_candidates": int(metrics_df["single_unit_candidate"].sum()) if not metrics_df.empty else 0,
        "n_mua_channels": int(n_mua_channels),
        "curation_policy_sha256": canonical_json_sha256(dict(cur_cfg)),
        "status": "DONE",
    }
    provenance_binding = compute_sorting_provenance_binding(
        recording_id=recording_id,
        recording_row=recording_row,
        usable_channel_ids=usable_list,
        bad_intervals=bad_intervals,
        hardware_cfg=hardware_cfg,
        pipeline_cfg=pipeline_cfg,
        input_reference_status=input_reference_status,
        region_by_channel=region_by_channel,
        geometry_xy=geometry_xy,
    )
    manifest_inputs: list[str | Path] = []
    if provenance_binding["wbc_source_path"] and Path(provenance_binding["wbc_source_path"]).exists():
        manifest_inputs.append(Path(provenance_binding["wbc_source_path"]))
    (sorting_dir / "sorting_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_run_manifest(
        sorting_dir / "run_manifest.json",
        command="sort",
        inputs=manifest_inputs,
        config={"hardware": dict(hardware_cfg), "sorting": dict(sort_cfg), "filtering": dict(filt_cfg)},
        extra={**summary, "sorting_provenance_binding": provenance_binding},
    )
    return summary
