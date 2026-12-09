"""LFP spectral, 1/f aperiodic, coupling (coherence/PAC/PPC), complexity (LZC) & causal phase primitives.

Scientific fixes over v1:
1. **Per-channel LFP notch** (`apply_per_channel_notch`): each channel notches its
   own contiguous clean segments independently so one noisy contact never fragments
   clean segments and blocks notch on healthy contacts.
2. **PAC empty-bin safety** (`modulation_index_from_profile`): empty (`NaN`) phase
   bins are NEVER filled with `0.0` (which artificially manufactured deep troughs
   and inflated Tort MI); incomplete phase coverage returns `NaN`.
3. **Full-segment filtering + edge trimming BEFORE windowing / coupling**:
   - `pairwise_coupling_by_band` trims `edge_trim_sec` from both ends after
     bandpass + Hilbert before computing PLV and amplitude-envelope correlation.
   - `window_lzc_pac_states` filters and Hilbert-transforms each contiguous clean
     segment FIRST and trims edges BEFORE slicing sliding windows, eliminating
     per-window edge ringing artifacts!
4. **Symmetric waveform-shape asymmetry** (`waveform_shape_asymmetry`): averages
   leading (`t0`) and trailing (`t1`) trough sharpness for each cycle.
5. **Improved forward-only causal phase** (`pre_onset_phase`): default
   `filter_cycles=3.0` gives proper FIR bandpass transition width and passband
   fidelity while strictly using ONLY pre-onset samples (zero post-onset leakage).
"""

from __future__ import annotations

from itertools import combinations
import math
from typing import Any, Iterable, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy import fft as sp_fft
from scipy import signal

from .qc import _boolean_runs_to_intervals

PHASE_CONVENTION = (
    "Hilbert angle of band-passed as-recorded LFP: 0 deg = peak, 180 deg = trough, "
    "increasing through the falling flank. Reported in [0, 360)."
)

LFP_BAND_INTEGRATION_ALGORITHM = "piecewise_linear_exact_edge_nyquist_gated"
LFP_BAND_ALGORITHM_VERSION = "2.1.0"


def wrap_deg(angle_rad: float | np.ndarray) -> float | np.ndarray:
    return np.mod(np.degrees(angle_rad), 360.0)


def bandpass(sig1d: np.ndarray, sf: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    nyq = sf / 2.0
    lo_c = max(float(lo), 1e-6)
    hi_c = min(float(hi), nyq * 0.99)
    if not (lo_c < hi_c):
        return np.zeros_like(sig1d, dtype=float)
    sos = signal.butter(order, [lo_c / nyq, hi_c / nyq], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, np.asarray(sig1d, dtype=float))


def apply_lfp_rereference(
    lfp_2d: np.ndarray,
    channel_ids: Sequence[str],
    *,
    mode: str = "none",
    geometry_df: pd.DataFrame | None = None,
    lfp_input_reference: str = "hardware_native",
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Explicit LFP spatial re-referencing (`none`, `car`, `cmr`, `bipolar_adjacent`, `local_laplacian_1d`)."""
    arr = np.asarray(lfp_2d, dtype=np.float32)
    ch_list = [str(c) for c in channel_ids]
    n_ch = len(ch_list)
    m = str(mode or "none").strip().lower()
    in_ref = str(lfp_input_reference or "hardware_native").strip().lower()
    valid_modes = {"none", "car", "cmr", "bipolar_adjacent", "local_laplacian_1d"}
    if m not in valid_modes:
        raise ValueError(f"Unsupported lfp.rereference_mode={mode!r}; expected one of {sorted(valid_modes)}")

    risk = "high" if (m == "none" and in_ref in {"hardware_native", "unknown", ""}) else "mitigated"
    if m == "none" or n_ch < 2 or arr.shape[0] == 0:
        return arr, ch_list, {
            "rereference_mode": m,
            "lfp_input_reference": in_ref,
            "volume_conduction_risk": risk,
            "n_channels_out": n_ch,
        }

    if m == "car":
        tot = np.nansum(arr.astype(np.float64), axis=1, keepdims=True)
        cnt = np.sum(np.isfinite(arr), axis=1, keepdims=True)
        ref = np.where(cnt > 1, (tot - np.where(np.isfinite(arr), arr, 0.0)) / np.maximum(cnt - 1, 1), 0.0)
        return (arr - ref.astype(np.float32)), ch_list, {
            "rereference_mode": m,
            "lfp_input_reference": in_ref,
            "volume_conduction_risk": "mitigated",
            "n_channels_out": n_ch,
        }

    if m == "cmr":
        from .reference import _leave_one_out_group_median

        if np.isfinite(arr).all():
            work = arr.astype(np.float32, copy=False)
        else:
            work = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)
        ref = _leave_one_out_group_median(work)
        out = np.where(np.isfinite(arr), arr - ref, np.nan).astype(np.float32)
        return out, ch_list, {
            "rereference_mode": m,
            "lfp_input_reference": in_ref,
            "volume_conduction_risk": "mitigated",
            "n_channels_out": n_ch,
        }

    # Order contacts by physical depth (y_um, x_um) when geometry is available for bipolar/Laplacian
    order = list(range(n_ch))
    if geometry_df is not None and not geometry_df.empty and {"channel_id", "y_um"} <= set(geometry_df.columns):
        g_map = {}
        for r in geometry_df.itertuples(index=False):
            cid = str(getattr(r, "channel_id", "")).strip()
            y_v = float(getattr(r, "y_um", 0.0))
            x_v = float(getattr(r, "x_um", 0.0)) if hasattr(r, "x_um") else 0.0
            if cid and np.isfinite(y_v):
                g_map[cid] = (x_v, y_v)
        if all(c in g_map for c in ch_list):
            order = sorted(range(n_ch), key=lambda idx: (g_map[ch_list[idx]][0], g_map[ch_list[idx]][1], idx))

    if m == "bipolar_adjacent":
        out_cols: list[np.ndarray] = []
        out_names: list[str] = []
        for k in range(len(order) - 1):
            i0, i1 = order[k], order[k + 1]
            out_cols.append((arr[:, i0] - arr[:, i1]).astype(np.float32))
            out_names.append(f"{ch_list[i0]}-{ch_list[i1]}")
        out_arr = np.column_stack(out_cols) if out_cols else np.empty((arr.shape[0], 0), dtype=np.float32)
        return out_arr, out_names, {
            "rereference_mode": m,
            "lfp_input_reference": in_ref,
            "volume_conduction_risk": "mitigated",
            "n_channels_out": len(out_names),
        }

    # local_laplacian_1d: x_i - 0.5*(x_{i-1} + x_{i+1}) (edge contacts use nearest neighbor difference)
    out = np.empty_like(arr, dtype=np.float32)
    for pos, idx in enumerate(order):
        if pos == 0:
            out[:, idx] = arr[:, idx] - arr[:, order[1]]
        elif pos == len(order) - 1:
            out[:, idx] = arr[:, idx] - arr[:, order[-2]]
        else:
            out[:, idx] = arr[:, idx] - 0.5 * (arr[:, order[pos - 1]] + arr[:, order[pos + 1]])
    return out, ch_list, {
        "rereference_mode": m,
        "lfp_input_reference": in_ref,
        "volume_conduction_risk": "mitigated",
        "n_channels_out": n_ch,
    }


def apply_per_channel_notch(
    lfp_2d: np.ndarray,
    sf: float,
    channel_names: Sequence[str],
    clean_spans_by_channel: Mapping[str, Sequence[tuple[float, float]]],
    *,
    notch_freqs_hz: Sequence[float],
    notch_q: float = 30.0,
    min_settle_factor: float = 3.0,
) -> tuple[np.ndarray, pd.DataFrame]:
    """FIX (P1): Notch each channel independently on its own contiguous clean spans (float32 memory-safe)."""
    out = np.array(lfp_2d, dtype=np.float32, copy=True)
    n_samples = out.shape[0]
    freqs = [float(f) for f in notch_freqs_hz if 0 < float(f) < 0.48 * sf]
    audit_rows: list[dict[str, Any]] = []
    if not freqs:
        for ch in channel_names:
            audit_rows.append({"channel_id": str(ch), "n_segments_notched": 0, "n_segments_too_short": 0, "notched_s": 0.0})
        return out, pd.DataFrame(audit_rows)

    min_f = min(freqs)
    settle_sec = float(notch_q) / (math.pi * min_f)
    min_seg_sec = float(min_settle_factor) * settle_sec
    b_a_list = [signal.iirnotch(f0 / (0.5 * sf), Q=float(notch_q)) for f0 in freqs]

    for ci, ch in enumerate(channel_names):
        spans = clean_spans_by_channel.get(str(ch), [])
        n_notched = 0
        n_short = 0
        notched_s = 0.0
        for s, e in spans:
            dur = float(e) - float(s)
            i0 = max(0, int(round(s * sf)))
            i1 = min(n_samples, int(round(e * sf)))
            if dur < min_seg_sec or (i1 - i0) < 32:
                n_short += 1
                continue
            seg = out[i0:i1, ci].astype(np.float64, copy=False)
            if not np.all(np.isfinite(seg)):
                n_short += 1
                continue
            for b, a in b_a_list:
                seg = signal.filtfilt(b, a, seg)
            out[i0:i1, ci] = seg.astype(np.float32)
            n_notched += 1
            notched_s += dur
        audit_rows.append(
            {
                "channel_id": str(ch),
                "n_segments_notched": n_notched,
                "n_segments_too_short": n_short,
                "notched_s": notched_s,
                "min_segment_sec": min_seg_sec,
            }
        )
    return out, pd.DataFrame(audit_rows)


def multitaper_psd_clean_spans(
    sig1d: np.ndarray,
    sf: float,
    clean_spans: Sequence[tuple[float, float]],
    *,
    window_sec: float = 6.0,
    step_sec: float = 1.0,
    nw: float = 3.0,
    ktap: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Duration-weighted DPSS multitaper PSD strictly inside contiguous clean spans."""
    nwin = max(64, int(round(float(window_sec) * sf)))
    nstep = max(1, int(round(float(step_sec) * sf)))
    n_samples = len(sig1d)
    tapers = signal.windows.dpss(nwin, NW=float(nw), Kmax=max(1, int(ktap)))
    freqs = np.fft.rfftfreq(nwin, d=1.0 / sf)
    psd_sum = np.zeros(freqs.size, dtype=np.float64)
    n_wins = 0
    for s, e in clean_spans:
        i0 = max(0, int(round(s * sf)))
        i1 = min(n_samples, int(round(e * sf)))
        if (i1 - i0) < nwin:
            continue
        seg = np.asarray(sig1d[i0:i1], dtype=np.float64)
        if not np.all(np.isfinite(seg)):
            continue
        for off in range(0, seg.size - nwin + 1, nstep):
            w = seg[off : off + nwin]
            w = w - float(np.mean(w))
            tapered = tapers * w[None, :]
            spec = np.fft.rfft(tapered, axis=1)
            pxx = np.mean(np.abs(spec) ** 2, axis=0) / sf
            if nwin % 2 == 0:
                pxx[1:-1] *= 2.0
            else:
                pxx[1:] *= 2.0
            psd_sum += pxx
            n_wins += 1
    if n_wins <= 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    return freqs, psd_sum / float(n_wins)


def _psd_clean_spans_with_method(
    sig1d: np.ndarray,
    sf: float,
    clean_spans: Sequence[tuple[float, float]],
    *,
    nperseg_sec: float = 2.0,
    psd_method: str = "welch",
    dpss_window_sec: float = 6.0,
    dpss_step_sec: float = 1.0,
    dpss_nw: float = 3.0,
    dpss_ktap: int = 5,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Duration-weighted Welch or DPSS multitaper PSD strictly inside contiguous clean spans, with estimator label."""
    req = str(psd_method or "welch").strip().lower()
    if req == "multitaper":
        f_mt, p_mt = multitaper_psd_clean_spans(
            sig1d,
            sf,
            clean_spans,
            window_sec=dpss_window_sec,
            step_sec=dpss_step_sec,
            nw=dpss_nw,
            ktap=dpss_ktap,
        )
        if f_mt.size:
            return f_mt, p_mt, "multitaper"
    nperseg = max(64, int(round(float(nperseg_sec) * sf)))
    n_samples = len(sig1d)
    freqs_ref: np.ndarray | None = None
    weighted_sum: np.ndarray | None = None
    total_weight = 0.0
    for s, e in clean_spans:
        i0 = max(0, int(round(s * sf)))
        i1 = min(n_samples, int(round(e * sf)))
        if (i1 - i0) < nperseg:
            continue
        seg = np.asarray(sig1d[i0:i1], dtype=float)
        if not np.all(np.isfinite(seg)):
            continue
        f, pxx = signal.welch(seg, fs=sf, nperseg=nperseg, noverlap=nperseg // 2)
        w = float(i1 - i0)
        if freqs_ref is None:
            freqs_ref = f
            weighted_sum = pxx * w
        else:
            weighted_sum = weighted_sum + pxx * w
        total_weight += w
    if freqs_ref is None or weighted_sum is None or total_weight <= 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float), "unestimable"
    method_used = "welch_fallback_short_span" if req == "multitaper" else "welch"
    return freqs_ref, weighted_sum / total_weight, method_used


def welch_psd_clean_spans(
    sig1d: np.ndarray,
    sf: float,
    clean_spans: Sequence[tuple[float, float]],
    *,
    nperseg_sec: float = 2.0,
    psd_method: str = "welch",
    dpss_window_sec: float = 6.0,
    dpss_step_sec: float = 1.0,
    dpss_nw: float = 3.0,
    dpss_ktap: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Duration-weighted Welch or DPSS multitaper PSD strictly inside contiguous clean spans."""
    f, pxx, _ = _psd_clean_spans_with_method(
        sig1d,
        sf,
        clean_spans,
        nperseg_sec=nperseg_sec,
        psd_method=psd_method,
        dpss_window_sec=dpss_window_sec,
        dpss_step_sec=dpss_step_sec,
        dpss_nw=dpss_nw,
        dpss_ktap=dpss_ktap,
    )
    return f, pxx


def integrate_psd_interval(
    freqs: np.ndarray,
    psd: np.ndarray,
    lo_hz: float,
    hi_hz: float,
    *,
    require_full_coverage: bool = True,
) -> float:
    """Exact trapezoidal integral of the linearly interpolated PSD on `[lo_hz, hi_hz]` (additive across edges).

    When `require_full_coverage=True` (default), intervals extending beyond the measurable
    spectrum `[freqs.min(), freqs.max()]` (e.g., bands above the Nyquist frequency) return `NaN`
    instead of silently clipping to Nyquist and misreporting a partial band under the full band name.
    """
    lo_req = float(lo_hz)
    hi_req = float(hi_hz)
    if not (np.isfinite(lo_req) and np.isfinite(hi_req)) or hi_req <= lo_req:
        return float("nan")
    f = np.asarray(freqs, dtype=float)
    p = np.asarray(psd, dtype=float)
    ok = np.isfinite(f) & np.isfinite(p)
    f, p = f[ok], p[ok]
    if f.size < 2:
        return float("nan")
    order = np.argsort(f, kind="mergesort")
    f, p = f[order], p[order]
    f_min, f_max = float(f[0]), float(f[-1])
    tol = 1.0e-9 * max(1.0, abs(f_max))
    if require_full_coverage and (lo_req < f_min - tol or hi_req > f_max + tol):
        return float("nan")
    lo = max(lo_req, f_min)
    hi = min(hi_req, f_max)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return float("nan")
    interior = (f > lo) & (f < hi)
    fx = np.concatenate([[lo], f[interior], [hi]])
    px = np.interp(fx, f, p)
    _trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if _trapezoid is not None:
        return float(_trapezoid(px, fx))
    return float(np.sum(0.5 * (px[:-1] + px[1:]) * np.diff(fx)))


def integrate_band_power(
    freqs: np.ndarray,
    psd: np.ndarray,
    bands: Mapping[str, tuple[float, float]],
    *,
    total_range_hz: tuple[float, float] = (1.0, 100.0),
) -> list[dict[str, Any]]:
    """Integrate `[lo, hi]` bands over the piecewise-linear PSD + unit-invariant `band_power_fraction`.

    Each band is integrated exactly between its edges (interpolating the PSD at `lo`/`hi`),
    so adjacent bands are additive: power([4, 8]) + power([8, 12]) == power([4, 12]).
    Bands or total-power ranges extending beyond the measurable spectrum (e.g., Nyquist)
    are explicitly marked `band_fully_covered=False` / `total_range_fully_covered=False`
    and emit `NaN` rather than silently clipping and misreporting a partial range.
    """
    f = np.asarray(freqs, dtype=float)
    p = np.asarray(psd, dtype=float)
    ok = np.isfinite(f) & np.isfinite(p)
    f_ok = np.sort(f[ok]) if np.any(ok) else np.empty(0, dtype=float)
    f_min = float(f_ok[0]) if f_ok.size >= 2 else float("nan")
    f_max = float(f_ok[-1]) if f_ok.size >= 2 else float("nan")
    tol = 1.0e-9 * max(1.0, abs(f_max)) if np.isfinite(f_max) else 0.0

    tot_lo, tot_hi = float(total_range_hz[0]), float(total_range_hz[1])
    total_covered = bool(
        f_ok.size >= 2
        and np.isfinite(tot_lo)
        and np.isfinite(tot_hi)
        and tot_hi > tot_lo
        and tot_lo >= f_min - tol
        and tot_hi <= f_max + tol
    )
    total_power = integrate_psd_interval(f, p, tot_lo, tot_hi, require_full_coverage=True)
    cov_hi = min(tot_hi, f_max) if np.isfinite(f_max) else np.nan
    covered_total_power = (
        integrate_psd_interval(f, p, tot_lo, cov_hi, require_full_coverage=True)
        if (np.isfinite(cov_hi) and cov_hi > tot_lo)
        else float("nan")
    )
    rows: list[dict[str, Any]] = []
    for name, (lo, hi) in bands.items():
        lo_f, hi_f = float(lo), float(hi)
        band_covered = bool(
            f_ok.size >= 2
            and np.isfinite(lo_f)
            and np.isfinite(hi_f)
            and hi_f > lo_f
            and lo_f >= f_min - tol
            and hi_f <= f_max + tol
        )
        bp = integrate_psd_interval(f, p, lo_f, hi_f, require_full_coverage=True)
        frac = float(bp / total_power) if (np.isfinite(bp) and np.isfinite(total_power) and total_power > 0) else np.nan
        cov_frac = (
            float(bp / covered_total_power)
            if (np.isfinite(bp) and np.isfinite(covered_total_power) and covered_total_power > 0)
            else np.nan
        )
        rows.append(
            {
                "band": str(name),
                "band_lo_hz": lo_f,
                "band_hi_hz": hi_f,
                "nyquist_hz": f_max,
                "band_fully_covered": band_covered,
                "total_range_fully_covered": total_covered,
                "band_power": bp,
                "band_power_fraction": frac,
                "covered_band_power_fraction": cov_frac,
                "total_power_1_100": total_power,
            }
        )
    return rows


def format_aperiodic_fit_range_label(lo_hz: float, hi_hz: float) -> str:
    """Format an actual 1/f fit interval `[lo_hz, hi_hz]` into a canonical label (e.g. `'aperiodic_1_45Hz'`, `'aperiodic_1_32Hz'`)."""
    if not (np.isfinite(lo_hz) and np.isfinite(hi_hz) and hi_hz > lo_hz):
        return "aperiodic_unestimable"

    def _fmt(v: float) -> str:
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.4g}"

    return f"aperiodic_{_fmt(float(lo_hz))}_{_fmt(float(hi_hz))}Hz"


def _verified_recording_nyquist_hz(bundle: Any, recording_id: str) -> float | None:
    """Derive a recording's measurable LFP Nyquist frequency strictly from locked bundle artifacts/metadata."""
    if bundle is None:
        return None
    rid = str(recording_id).strip()
    try:
        bp = bundle.lfp_band_power(rid)
        if bp is not None and not bp.empty and "nyquist_hz" in bp.columns:
            nyq_vals = pd.to_numeric(bp["nyquist_hz"], errors="coerce").dropna().to_numpy(float)
            if nyq_vals.size and np.isfinite(nyq_vals[0]) and nyq_vals[0] > 0:
                return float(nyq_vals[0])
    except Exception:
        pass

    try:
        recs = bundle.recordings
        if recs is None or recs.empty or "recording_id" not in recs.columns:
            return None
        sub = recs.loc[recs["recording_id"].astype(str).str.strip() == rid]
        if sub.empty:
            return None
        r0 = sub.iloc[0]
        domain = str(bundle.lfp_source_domain(rid)).upper() if hasattr(bundle, "lfp_source_domain") else "WBC"
        sf_cols = ("lfp_sampling_rate_hz",) if domain == "LFP" else ("wbc_sampling_rate_hz", "sampling_rate_hz")
        raw_sf: float | None = None
        for col in sf_cols:
            if col in sub.columns:
                val = pd.to_numeric(pd.Series([r0[col]]), errors="coerce").iloc[0]
                if np.isfinite(val) and float(val) > 0:
                    raw_sf = float(val)
                    break
        if raw_sf is None:
            return None
        # `extract_antialiased_lfp` keeps raw_sf when raw_sf <= 1.25 * target_sf_hz (default 1000 Hz),
        # otherwise decimates by integer step to ~1000 Hz (Nyquist ~500 Hz >= 45 Hz).
        if raw_sf <= 1250.0:
            return raw_sf / 2.0
        step = max(1, int(round(raw_sf / 1000.0)))
        return (raw_sf / float(step)) / 2.0
    except Exception:
        return None


def resolve_aperiodic_fit_labels(
    ap_df: pd.DataFrame,
    *,
    bundle: Any | None = None,
    requested_lo_hz: float = 1.0,
    requested_hi_hz: float = 45.0,
) -> pd.Series:
    """Derive per-row canonical 1/f fit-range labels from measured `(fit_lo_hz, fit_hi_hz)` columns.

    When a legacy `lfp_aperiodic.parquet` lacks explicit fit-range columns (`aperiodic_fit_range`
    or `fit_lo_hz`/`fit_hi_hz`), the actual participating FFT bins depend on both LFP sampling rate
    and Welch window length (`nperseg_sec`) and CANNOT be verified from Nyquist alone. Therefore
    legacy rows lacking explicit fit bounds are marked `'aperiodic_range_unknown'` (or
    `'aperiodic_unestimable'` if `method == 'insufficient_bins'`), keeping descriptive values while
    blocking unverified cross-range inferential pooling.
    """
    _ = (bundle, requested_lo_hz, requested_hi_hz)
    if ap_df is None or ap_df.empty:
        return pd.Series(dtype=str)
    if "aperiodic_fit_range" in ap_df.columns:
        raw = ap_df["aperiodic_fit_range"].fillna("").astype(str).str.strip()
        if (raw != "").all():
            return raw
    if {"fit_lo_hz", "fit_hi_hz"} <= set(ap_df.columns):
        los = pd.to_numeric(ap_df["fit_lo_hz"], errors="coerce").to_numpy(float)
        his = pd.to_numeric(ap_df["fit_hi_hz"], errors="coerce").to_numpy(float)
        return pd.Series(
            [format_aperiodic_fit_range_label(lo, hi) for lo, hi in zip(los, his)],
            index=ap_df.index,
            dtype=str,
        )

    has_method = "method" in ap_df.columns
    labels = [
        "aperiodic_unestimable"
        if (has_method and str(ap_df["method"].iat[idx_r]).strip() == "insufficient_bins")
        else "aperiodic_range_unknown"
        for idx_r in range(len(ap_df))
    ]
    return pd.Series(labels, index=ap_df.index, dtype=str)


def fit_aperiodic_1f(
    freqs: np.ndarray,
    psd: np.ndarray,
    *,
    lo_hz: float = 1.0,
    hi_hz: float = 45.0,
    exclude_freqs_hz: Sequence[float] = (),
    exclude_half_width_hz: float = 2.0,
) -> dict[str, Any]:
    """Robust log-log aperiodic (1/f) offset and exponent decomposition with log-spacing & notch protection."""
    req_lo = float(lo_hz)
    req_hi = float(hi_hz)
    f = np.asarray(freqs, dtype=float)
    p = np.asarray(psd, dtype=float)
    ok_all = np.isfinite(f) & np.isfinite(p)
    f_ok = np.sort(f[ok_all]) if np.any(ok_all) else np.empty(0, dtype=float)
    f_min = float(f_ok[0]) if f_ok.size >= 2 else float("nan")
    f_max = float(f_ok[-1]) if f_ok.size >= 2 else float("nan")
    tol = 1.0e-9 * max(1.0, abs(f_max)) if np.isfinite(f_max) else 0.0
    full_cov = bool(
        f_ok.size >= 2
        and np.isfinite(req_lo)
        and np.isfinite(req_hi)
        and req_hi > req_lo
        and req_lo >= f_min - tol
        and req_hi <= f_max + tol
    )

    sel = (f >= req_lo) & (f <= req_hi) & np.isfinite(p) & (p > 0)
    # Exclude ±exclude_half_width_hz around active mains notch troughs so deep negative notch valleys
    # never bias the 1/f slope downward!
    for f_ex in exclude_freqs_hz:
        f_ex_v = float(f_ex)
        if np.isfinite(f_ex_v) and f_ex_v > 0:
            sel &= np.abs(f - f_ex_v) > float(exclude_half_width_hz)
    n_bins = int(np.count_nonzero(sel))
    act_lo = float(np.min(f[sel])) if n_bins > 0 else float("nan")
    act_hi = float(np.max(f[sel])) if n_bins > 0 else float("nan")
    range_label = format_aperiodic_fit_range_label(act_lo, act_hi) if n_bins >= 5 else "aperiodic_unestimable"

    if n_bins < 5:
        return {
            "method": "insufficient_bins",
            "requested_fit_lo_hz": req_lo,
            "requested_fit_hi_hz": req_hi,
            "fit_lo_hz": act_lo,
            "fit_hi_hz": act_hi,
            "nyquist_hz": f_max,
            "fit_range_fully_covered": full_cov,
            "n_fit_bins": n_bins,
            "aperiodic_fit_range": range_label,
            "aperiodic_offset": np.nan,
            "aperiodic_exponent": np.nan,
            "r_squared": np.nan,
        }
    f_sel = f[sel]
    p_sel = p[sel]
    ord_f = np.argsort(f_sel)
    f_sel, p_sel = f_sel[ord_f], p_sel[ord_f]
    lx = np.log10(f_sel)
    ly = np.log10(p_sel)
    # Log-frequency density weights (proportional to local Δ(log10 f)) so linear Welch grids
    # do not let high frequencies dominate low-frequency 1/f slope estimation.
    if lx.size >= 3:
        dlx = np.empty_like(lx)
        dlx[0] = lx[1] - lx[0]
        dlx[-1] = lx[-1] - lx[-2]
        dlx[1:-1] = 0.5 * (lx[2:] - lx[:-2])
        base_w = np.clip(dlx, 1e-9, None)
    else:
        base_w = np.ones_like(lx)
    # Iterative Huber-like downweighting of both positive oscillatory peaks AND deep negative notch troughs
    rob_w = np.ones_like(lx)
    slope, intercept = 0.0, float(np.median(ly))
    for _ in range(5):
        w = base_w * rob_w
        w = w / np.sum(w)
        mx = float(np.sum(w * lx))
        my = float(np.sum(w * ly))
        denom = float(np.sum(w * (lx - mx) ** 2))
        slope = float(np.sum(w * (lx - mx) * (ly - my)) / denom) if denom > 0 else 0.0
        intercept = my - slope * mx
        resid = ly - (intercept + slope * lx)
        mad = float(np.median(np.abs(resid - np.median(resid)))) / 0.6744897501960817
        scale = max(mad, 1e-6)
        # Downweight strong positive spectral peaks AND deep negative notch dips
        rob_w = np.where(
            resid > 1.5 * scale,
            1.0 / (1.0 + (resid / scale) ** 2),
            np.where(resid < -2.5 * scale, 1.0 / (1.0 + (resid / (2.0 * scale)) ** 2), 1.0),
        )
    pred = intercept + slope * lx
    w_fin = (base_w * rob_w) / np.sum(base_w * rob_w)
    my_w = float(np.sum(w_fin * ly))
    ss_res_w = float(np.sum(w_fin * (ly - pred) ** 2))
    ss_tot_w = float(np.sum(w_fin * (ly - my_w) ** 2))
    r2 = float(1.0 - ss_res_w / ss_tot_w) if ss_tot_w > 0 else np.nan
    return {
        "method": "robust_loglog_1f" if full_cov else "robust_loglog_1f_truncated",
        "requested_fit_lo_hz": req_lo,
        "requested_fit_hi_hz": req_hi,
        "fit_lo_hz": act_lo,
        "fit_hi_hz": act_hi,
        "nyquist_hz": f_max,
        "fit_range_fully_covered": full_cov,
        "n_fit_bins": n_bins,
        "aperiodic_fit_range": range_label,
        "aperiodic_offset": float(intercept),
        "aperiodic_exponent": float(-slope),
        "r_squared": r2,
    }


def phase_binned_amplitude(phase: np.ndarray, amplitude: np.ndarray, n_bins: int = 18) -> np.ndarray:
    ph_raw = np.asarray(phase, dtype=float)
    amp = np.asarray(amplitude, dtype=float)
    fin = np.isfinite(ph_raw) & np.isfinite(amp)
    out = np.full(int(n_bins), np.nan, dtype=float)
    if not np.any(fin):
        return out
    ph_wrap = np.angle(np.exp(1j * ph_raw[fin]))
    amp_ok = amp[fin]
    edges = np.linspace(-np.pi, np.pi, int(n_bins) + 1)
    idx = np.clip(np.digitize(ph_wrap, edges) - 1, 0, int(n_bins) - 1)
    for b in range(int(n_bins)):
        sel = idx == b
        if np.any(sel):
            out[b] = float(np.mean(amp_ok[sel]))
    return out


def modulation_index_from_profile(mean_amp: np.ndarray) -> float:
    """FIX (P1): Tort MI without zero-filling empty phase bins (returns NaN if any bin is empty)."""
    arr = np.asarray(mean_amp, dtype=float)
    n_bins = arr.size
    if n_bins < 2 or not np.all(np.isfinite(arr)):
        return float("nan")
    total = float(np.sum(arr))
    if total <= 0:
        return 0.0
    p = np.clip(arr / total, 1e-12, None)
    p = p / np.sum(p)
    h = -float(np.sum(p * np.log(p)))
    return float((math.log(n_bins) - h) / math.log(n_bins))


def pairwise_coupling_by_band(
    lfp_2d: np.ndarray,
    sf: float,
    channel_names: Sequence[str],
    bands: Mapping[str, tuple[float, float]],
    *,
    nperseg_sec: float = 2.0,
    edge_trim_sec: float = 2.0,
    volume_conduction_risk: str = "unspecified",
) -> list[dict[str, Any]]:
    """Vectorized O(C) precomputed coherence, |Im(coherency)|, debiased WPLI, PLV, PPC, AEC & orthogonalized AEC."""
    lfp = np.asarray(lfp_2d, dtype=np.float32)
    if lfp.ndim != 2:
        return []
    n_samples, n_ch = lfp.shape
    nperseg = min(n_samples, max(64, int(round(nperseg_sec * sf))))
    noverlap = nperseg // 2
    step = max(1, nperseg - noverlap)
    n_welch_segments = ((n_samples - nperseg) // step + 1) if n_samples >= nperseg else 0
    has_valid_coherence = n_welch_segments >= 2
    trim = int(round(float(edge_trim_sec) * sf))
    has_trim_interior = n_samples > 2 * trim + 32
    if n_ch < 2 or nperseg < 16 or n_welch_segments < 1:
        return []

    # 1. Precompute per-channel STFT ONCE (O(C) instead of O(C^2) csd/welch calls!)
    # Matches scipy.signal.welch / csd Hann-windowed detrended segments.
    win = signal.windows.hann(nperseg, sym=False).astype(np.float64)
    # Build (n_freqs, n_segs, n_ch) complex64 STFT
    f, _, Zxx = signal.stft(
        lfp.astype(np.float64, copy=False),
        fs=sf,
        window=win,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        boundary=None,
        padded=False,
        axis=0,
    )
    # Zxx shape from axis=0 is (n_freqs, n_ch, n_segs) -> transpose to (n_freqs, n_segs, n_ch)
    S = np.transpose(Zxx, (0, 2, 1)).astype(np.complex64, copy=False)
    n_segs_eff = int(S.shape[1])
    has_valid_coherence = n_segs_eff >= 2
    f_min_c = float(f[0]) if f.size else np.nan
    f_max_c = float(f[-1]) if f.size else np.nan
    f_tol_c = 1.0e-9 * max(1.0, abs(f_max_c)) if np.isfinite(f_max_c) else 0.0

    # Per-channel auto-power per frequency: (n_freqs, n_ch)
    P_auto = np.mean(np.abs(S) ** 2, axis=1, dtype=np.float64)

    # 2. Precompute per-channel analytic signals ONCE per band using next_fast_len FFT (zero Bluestein blowup!)
    nyq = sf / 2.0
    nyq_ok = {b: (0.0 < float(lo) < float(hi) < 0.95 * nyq) for b, (lo, hi) in bands.items()}
    covered_bands: list[tuple[str, float, float, np.ndarray]] = []
    for band, (lo, hi) in bands.items():
        if not (f.size >= 2 and float(lo) >= f_min_c - f_tol_c and float(hi) <= f_max_c + f_tol_c):
            continue
        sel = (f >= float(lo)) & (f < float(hi))
        if sel.any():
            covered_bands.append((str(band), float(lo), float(hi), sel))
    if not covered_bands:
        return []

    n_fft = int(sp_fft.next_fast_len(n_samples))
    sl = slice(trim, n_samples - trim) if trim > 0 else slice(None)
    n_trim = (n_samples - 2 * trim) if has_trim_interior else 0
    # Pre-split trimmed analytic signals into non-overlapping 1 s windows for unbiased PPC
    ppc_win_n = max(16, int(round(1.0 * sf)))
    n_ppc_wins = (n_trim // ppc_win_n) if has_trim_interior else 0

    # Matrices per band: PLV, PPC, AEC, Orth-AEC across all (i, j) pairs
    band_Z: dict[str, np.ndarray] = {}
    band_U: dict[str, np.ndarray] = {}
    band_env: dict[str, np.ndarray] = {}
    band_plv_mat: dict[str, np.ndarray] = {}
    band_aec_mat: dict[str, np.ndarray] = {}
    if has_trim_interior:
        lfp_f64 = lfp.astype(np.float64, copy=False)
        for band, lo, hi, _ in covered_bands:
            if not nyq_ok[band]:
                continue
            sos = signal.butter(4, [max(lo, 1e-6) / nyq, min(hi, nyq * 0.99) / nyq], btype="bandpass", output="sos")
            bp_all = signal.sosfiltfilt(sos, lfp_f64, axis=0)
            ana_all = signal.hilbert(bp_all, N=n_fft, axis=0)[:n_samples, :][sl, :]
            Z_b = ana_all.astype(np.complex64, copy=False)
            amp_b = np.abs(Z_b).astype(np.float32, copy=False)
            u_b = np.divide(Z_b, np.maximum(amp_b, 1e-12), dtype=np.complex64)
            band_Z[band] = Z_b
            band_U[band] = u_b
            band_env[band] = amp_b
            # Vectorized PLV matrix via single BLAS GEMM: |(U^H @ U) / n_trim|
            plv_m = np.abs((u_b.conj().T @ u_b) / float(n_trim))
            band_plv_mat[band] = np.clip(plv_m.astype(np.float64), 0.0, 1.0)
            # Vectorized AEC matrix via single BLAS GEMM on z-scored envelopes
            e_mean = np.mean(amp_b, axis=0, keepdims=True, dtype=np.float64)
            e_c = amp_b.astype(np.float64) - e_mean
            e_std = np.sqrt(np.mean(e_c ** 2, axis=0, keepdims=True))
            valid_e = e_std > 1e-12
            e_z = np.divide(e_c, np.where(valid_e, e_std, 1.0))
            aec_m = (e_z.T @ e_z) / float(n_trim)
            aec_m = np.where(valid_e.T & valid_e, np.clip(aec_m, -1.0, 1.0), np.nan)
            band_aec_mat[band] = aec_m

    # Precompute pair index arrays
    ii_arr, jj_arr = np.triu_indices(n_ch, k=1)
    n_pairs = int(ii_arr.size)

    # 3. Compute coherence, |Im(coherency)|, and debiased WPLI per band in vectorized blocks
    eps32 = float(np.finfo(np.float32).eps)
    coh_by_band: dict[str, np.ndarray] = {}
    icoh_by_band: dict[str, np.ndarray] = {}
    wpli_by_band: dict[str, np.ndarray] = {}
    for band, _, _, sel in covered_bands:
        if not has_valid_coherence:
            coh_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            icoh_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            wpli_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            continue
        S_b = S[sel, :, :]  # (nf_b, n_segs, n_ch)
        Pa_b = P_auto[sel, :]  # (nf_b, n_ch)
        # Process pairs in chunks of 1024 to bound peak memory even on 384 channels (73,536 pairs)
        coh_v = np.empty(n_pairs, dtype=np.float64)
        icoh_v = np.empty(n_pairs, dtype=np.float64)
        wpli_v = np.empty(n_pairs, dtype=np.float64)
        blk = 1024
        for p0 in range(0, n_pairs, blk):
            p1 = min(n_pairs, p0 + blk)
            bi = ii_arr[p0:p1]
            bj = jj_arr[p0:p1]
            # Cross-spectrum per segment: S_i * conj(S_j), shape (nf_b, n_segs, p_blk)
            cxy_seg = S_b[:, :, bi] * np.conj(S_b[:, :, bj])
            pxy = np.mean(cxy_seg, axis=1, dtype=np.complex128)  # (nf_b, p_blk)
            denom = np.sqrt(np.clip(Pa_b[:, bi] * Pa_b[:, bj], 1e-300, None))
            cohy = pxy / denom
            coh_v[p0:p1] = np.nanmean(np.abs(cohy) ** 2, axis=0)
            icoh_v[p0:p1] = np.nanmean(np.abs(np.imag(cohy)), axis=0)
            # Vinck et al. (2011) debiased WPLI across STFT segments with relative float32 collinearity floor
            im_seg = np.imag(cxy_seg).astype(np.float64, copy=False)
            sum_mag = np.sum(np.abs(cxy_seg).astype(np.float64, copy=False), axis=1)
            sum_im = np.sum(im_seg, axis=1)
            sum_abs = np.sum(np.abs(im_seg), axis=1)
            sum_sq = np.sum(im_seg ** 2, axis=1)
            w_num = (sum_im ** 2) - sum_sq
            w_den = (sum_abs ** 2) - sum_sq
            valid_pow = sum_mag > 1e-15
            rel_w_floor = np.maximum(1e-30, (64.0 * eps32 * sum_mag) ** 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                wpli_f = np.where(
                    ~valid_pow,
                    np.nan,
                    np.where(w_den > rel_w_floor, w_num / np.where(w_den > rel_w_floor, w_den, 1.0), 0.0),
                )
            has_fin_w = np.any(np.isfinite(wpli_f), axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                wpli_v[p0:p1] = np.where(has_fin_w, np.nanmean(wpli_f, axis=0), np.nan)
        coh_by_band[band] = coh_v
        icoh_by_band[band] = icoh_v
        wpli_by_band[band] = wpli_v

    # 4. Compute unbiased PPC and Hipp-orthogonalized AEC per band in vectorized blocks
    ppc_by_band: dict[str, np.ndarray] = {}
    oaec_by_band: dict[str, np.ndarray] = {}
    for band, _, _, _ in covered_bands:
        if not (has_trim_interior and band in band_Z):
            ppc_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            oaec_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            continue
        Z_b = band_Z[band]
        U_b = band_U[band]
        env_b = band_env[band]
        # Downsample envelope/orthogonalized projections to <= 100 Hz for fast Hipp AEC
        env_stride = max(1, int(round(sf / 100.0)))
        Z_ds = Z_b[::env_stride, :]
        U_ds = U_b[::env_stride, :]
        Zr = np.ascontiguousarray(Z_ds.real, dtype=np.float32)
        Zi = np.ascontiguousarray(Z_ds.imag, dtype=np.float32)
        Ur = np.ascontiguousarray(U_ds.real, dtype=np.float32)
        Ui = np.ascontiguousarray(U_ds.imag, dtype=np.float32)
        E_ds = env_b[::env_stride, :].astype(np.float32, copy=False)
        E_ds_c = E_ds - np.mean(E_ds, axis=0, keepdims=True)
        E_ds_sd = np.sqrt(np.mean(E_ds_c ** 2, axis=0))

        # Windowed mean complex unit phase differences for PPC via single batched 3D matmul
        ppc_v = np.full(n_pairs, np.nan, dtype=np.float64)
        if n_ppc_wins >= 2:
            U_win = U_b[: n_ppc_wins * ppc_win_n, :].reshape(n_ppc_wins, ppc_win_n, n_ch)
            inv_w = np.float32(1.0 / float(ppc_win_n))
            m_all = np.matmul(U_win.transpose(0, 2, 1), U_win.conj()) * inv_w
            sum_unit = np.sum(m_all / np.maximum(np.abs(m_all), 1e-12), axis=0, dtype=np.complex128)
            r2_mat = np.abs(sum_unit) ** 2
            ppc_mat = (r2_mat - float(n_ppc_wins)) / float(n_ppc_wins * (n_ppc_wins - 1))
            ppc_v = ppc_mat[ii_arr, jj_arr]

        oaec_v = np.full(n_pairs, np.nan, dtype=np.float64)
        blk = 2048
        for p0 in range(0, n_pairs, blk):
            p1 = min(n_pairs, p0 + blk)
            bi = ii_arr[p0:p1]
            bj = jj_arr[p0:p1]
            # Hipp et al. (2012) symmetric orthogonalized amplitude envelope correlation
            # Im(Z_j * conj(U_i)) = Zi_j * Ur_i - Zr_j * Ui_i (zero complex temporary allocation!)
            y_orth_i = np.abs(Zi[:, bj] * Ur[:, bi] - Zr[:, bj] * Ui[:, bi])
            x_orth_j = np.abs(Zi[:, bi] * Ur[:, bj] - Zr[:, bi] * Ui[:, bj])
            yi_c = y_orth_i - np.mean(y_orth_i, axis=0, keepdims=True)
            xj_c = x_orth_j - np.mean(x_orth_j, axis=0, keepdims=True)
            yi_sd = np.sqrt(np.mean(yi_c ** 2, axis=0))
            xj_sd = np.sqrt(np.mean(xj_c ** 2, axis=0))
            valid_env = (E_ds_sd[bi] > 1e-12) & (E_ds_sd[bj] > 1e-12)
            rel_floor_y = np.maximum(1e-12, 64.0 * eps32 * E_ds_sd[bj])
            rel_floor_x = np.maximum(1e-12, 64.0 * eps32 * E_ds_sd[bi])
            with np.errstate(divide="ignore", invalid="ignore"):
                c1 = np.where(
                    ~valid_env,
                    np.nan,
                    np.where(
                        yi_sd > rel_floor_y,
                        np.mean(E_ds_c[:, bi] * yi_c, axis=0) / np.where(yi_sd > rel_floor_y, E_ds_sd[bi] * yi_sd, 1.0),
                        0.0,
                    ),
                )
                c2 = np.where(
                    ~valid_env,
                    np.nan,
                    np.where(
                        xj_sd > rel_floor_x,
                        np.mean(E_ds_c[:, bj] * xj_c, axis=0) / np.where(xj_sd > rel_floor_x, E_ds_sd[bj] * xj_sd, 1.0),
                        0.0,
                    ),
                )
            oaec_v[p0:p1] = np.where(valid_env, np.clip(0.5 * (c1.astype(np.float64) + c2.astype(np.float64)), -1.0, 1.0), np.nan)
        ppc_by_band[band] = ppc_v
        oaec_by_band[band] = oaec_v

    rows: list[dict[str, Any]] = []
    ch_names_str = [str(c) for c in channel_names]
    for p_idx in range(n_pairs):
        ci = int(ii_arr[p_idx])
        cj = int(jj_arr[p_idx])
        cname_i = ch_names_str[ci]
        cname_j = ch_names_str[cj]
        for band, _, _, _ in covered_bands:
            plv_val = float(band_plv_mat[band][ci, cj]) if band in band_plv_mat else np.nan
            aec_val = float(band_aec_mat[band][ci, cj]) if band in band_aec_mat else np.nan
            rows.append(
                {
                    "channel_i": cname_i,
                    "channel_j": cname_j,
                    "band": band,
                    "n_welch_segments": int(n_segs_eff),
                    "coherence": float(coh_by_band[band][p_idx]),
                    "imaginary_coherence": float(icoh_by_band[band][p_idx]),
                    "wpli_debiased": float(wpli_by_band[band][p_idx]),
                    "plv": plv_val,
                    "ppc": float(ppc_by_band[band][p_idx]),
                    "amplitude_envelope_correlation": aec_val,
                    "orth_amplitude_envelope_correlation": float(oaec_by_band[band][p_idx]),
                    "volume_conduction_risk": str(volume_conduction_risk),
                }
            )
    return rows


def lempel_ziv_complexity(bits: np.ndarray) -> int:
    """Fast LZ76 complexity via binary-search `bytes.find` with zero-entropy constant-signal guard."""
    arr = np.asarray(bits).astype(np.uint8).ravel()
    n = int(arr.size)
    if n == 0 or bool(np.all(arr == arr[0])):
        return 0
    buf = (arr != 0).astype(np.uint8).tobytes()
    i = 0
    c = 0
    while i < n:
        # Exponential search followed by binary search on match length inside buf[0 : i + L - 1]
        if buf.find(buf[i : i + 1], 0, i) == -1:
            c += 1
            i += 1
            continue
        lo_len = 1
        hi_len = 2
        while i + hi_len <= n and buf.find(buf[i : i + hi_len], 0, i + hi_len - 1) != -1:
            lo_len = hi_len
            hi_len *= 2
        hi_len = min(hi_len, n - i + 1)
        while lo_len + 1 < hi_len:
            mid = (lo_len + hi_len) // 2
            if buf.find(buf[i : i + mid], 0, i + mid - 1) != -1:
                lo_len = mid
            else:
                hi_len = mid
        c += 1
        i += lo_len + 1
    return int(c)


def window_lzc_pac_states(
    clean_segments: Iterable[dict[str, Any]],
    sf: float,
    *,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    lzc_band: tuple[float, float] = (1.0, 45.0),
    pac_phase_band: tuple[float, float] = (4.0, 8.0),
    pac_amp_band: tuple[float, float] = (30.0, 80.0),
    edge_trim_sec: float = 2.0,
    n_pac_bins: int = 18,
    n_shuffles: int = 20,
    seed: int = 1729,
) -> pd.DataFrame:
    """FIX (P1): Bandpass + Hilbert on FULL clean segments with edge trimming BEFORE sliding-window slicing.

    - Computes LZC **per channel** (then averages across channels) so complexity is invariant to
      surviving channel count & ordering and scales O(C) instead of O(C^2).
    - Flat/constant zero-entropy signals emit `lzc_norm_shuffle = 0.0` (never `1.0`).
    - Explicitly gates LZC and PAC bands against Nyquist AND PAC modulation sideband width
      (`amp_hi - amp_lo >= 2 * phase_hi`).
    """
    rng = np.random.default_rng(seed)
    sf_f = float(sf)
    nyq = sf_f / 2.0
    lzc_lo, lzc_hi = float(lzc_band[0]), float(lzc_band[1])
    ph_lo, ph_hi = float(pac_phase_band[0]), float(pac_phase_band[1])
    amp_lo, amp_hi = float(pac_amp_band[0]), float(pac_amp_band[1])
    lzc_covered = bool(np.isfinite(nyq) and nyq > 0 and 0.0 < lzc_lo < lzc_hi < 0.99 * nyq)
    pac_sideband_valid = bool((amp_hi - amp_lo) >= 2.0 * ph_hi - 1e-9)
    pac_covered = bool(
        np.isfinite(nyq)
        and nyq > 0
        and 0.0 < ph_lo < ph_hi < 0.99 * nyq
        and 0.0 < amp_lo < amp_hi < 0.99 * nyq
        and pac_sideband_valid
    )

    trim = int(round(float(edge_trim_sec) * sf_f))
    win = max(8, int(round(float(window_sec) * sf_f)))
    step = max(1, int(round(float(step_sec) * sf_f)))
    sym_rate = min(sf_f, 4.0 * lzc_hi)
    decim = max(1, int(round(sf_f / sym_rate))) if sym_rate > 0 else 1

    rows: list[dict[str, Any]] = []
    for seg in clean_segments:
        data = np.asarray(seg["data"], dtype=float)
        if data.ndim == 1:
            data = data[:, None]
        n_samp, n_ch = data.shape
        if n_samp <= 2 * trim + win:
            continue
        seg_start_s = float(seg["start_sec"])

        # Pre-compute analytic signals on FULL contiguous clean segment first using next_fast_len FFT!
        n_fft = int(sp_fft.next_fast_len(n_samp))
        n_inner = n_samp - 2 * trim
        sl = slice(trim, n_samp - trim) if trim > 0 else slice(None)
        lzc_env: np.ndarray | None = None
        if lzc_covered:
            sos_lzc = signal.butter(4, [max(lzc_lo, 1e-6) / nyq, min(lzc_hi, 0.99 * nyq) / nyq], btype="bandpass", output="sos")
            bp_lzc = signal.sosfiltfilt(sos_lzc, data, axis=0)
            lzc_env = np.abs(signal.hilbert(bp_lzc, N=n_fft, axis=0)[:n_samp, :])[sl, :]
        pac_ph: np.ndarray | None = None
        pac_amp: np.ndarray | None = None
        if pac_covered:
            sos_ph = signal.butter(4, [max(ph_lo, 1e-6) / nyq, min(ph_hi, 0.99 * nyq) / nyq], btype="bandpass", output="sos")
            sos_am = signal.butter(4, [max(amp_lo, 1e-6) / nyq, min(amp_hi, 0.99 * nyq) / nyq], btype="bandpass", output="sos")
            pac_ph = np.angle(signal.hilbert(signal.sosfiltfilt(sos_ph, data, axis=0), N=n_fft, axis=0)[:n_samp, :])[sl, :]
            pac_amp = np.abs(signal.hilbert(signal.sosfiltfilt(sos_am, data, axis=0), N=n_fft, axis=0)[:n_samp, :])[sl, :]

        inner_start_s = seg_start_s + trim / sf_f
        for off in range(0, n_inner - win + 1, step):
            if lzc_env is not None:
                w_env = lzc_env[off : off + win, :]
                ch_raws: list[float] = []
                ch_norms: list[float] = []
                for ch in range(n_ch):
                    col_w = w_env[:, ch]
                    if not np.all(np.isfinite(col_w)) or float(np.ptp(col_w)) <= 1e-12:
                        ch_raws.append(0.0)
                        ch_norms.append(0.0)
                        continue
                    med_c = float(np.median(col_w))
                    bits_ch = (col_w > med_c)[::decim]
                    rc = lempel_ziv_complexity(bits_ch)
                    if rc == 0:
                        ch_raws.append(0.0)
                        ch_norms.append(0.0)
                        continue
                    shuf = [lempel_ziv_complexity(rng.permutation(bits_ch)) for _ in range(int(n_shuffles))]
                    m_shuf = float(np.mean(shuf)) if shuf else np.nan
                    ch_raws.append(float(rc))
                    ch_norms.append(float(rc / m_shuf) if (np.isfinite(m_shuf) and m_shuf > 0) else np.nan)
                raw_c: float = float(np.nanmean(ch_raws)) if ch_raws else np.nan
                lzc_norm: float = float(np.nanmean(ch_norms)) if any(np.isfinite(ch_norms)) else np.nan
            else:
                raw_c = np.nan
                lzc_norm = np.nan

            if pac_ph is not None and pac_amp is not None:
                mis = [
                    modulation_index_from_profile(
                        phase_binned_amplitude(
                            pac_ph[off : off + win, ch], pac_amp[off : off + win, ch], n_bins=n_pac_bins
                        )
                    )
                    for ch in range(n_ch)
                ]
                finite_mis = [m for m in mis if np.isfinite(m)]
                pac_val = float(np.mean(finite_mis)) if finite_mis else np.nan
            else:
                pac_val = np.nan

            rows.append(
                {
                    "window_start_s": inner_start_s + off / sf_f,
                    "window_stop_s": inner_start_s + (off + win) / sf_f,
                    "nyquist_hz": nyq,
                    "lzc_band_lo_hz": lzc_lo,
                    "lzc_band_hi_hz": lzc_hi,
                    "lzc_band_fully_covered": lzc_covered,
                    "pac_phase_band_lo_hz": ph_lo,
                    "pac_phase_band_hi_hz": ph_hi,
                    "pac_amp_band_lo_hz": amp_lo,
                    "pac_amp_band_hi_hz": amp_hi,
                    "pac_sideband_valid": pac_sideband_valid,
                    "pac_bands_fully_covered": pac_covered,
                    "lzc_raw": raw_c,
                    "lzc_norm_shuffle": lzc_norm,
                    "pac_mi": pac_val,
                    "n_channels": n_ch,
                }
            )
    return pd.DataFrame(rows)


def waveform_shape_asymmetry(
    sig1d: np.ndarray,
    sf: float,
    lo: float,
    hi: float,
    *,
    sharpness_window_sec: float = 0.005,
    amplitude_quantile: float = 0.5,
) -> dict[str, float]:
    """Cycle-by-cycle rise-decay and symmetric peak-trough asymmetry (Cole & Voytek 2017)."""
    x = np.asarray(sig1d, dtype=float)
    out = {"n_cycles": 0, "rise_decay_asymmetry": np.nan, "peak_trough_asymmetry": np.nan}
    if x.size < int(4 * sf / max(lo, 1e-6)) or not (0 < lo < hi < 0.48 * sf):
        return out
    narrow = bandpass(x, sf, lo, hi, order=3)
    env = np.abs(signal.hilbert(narrow))
    broad = bandpass(x, sf, max(0.5 * lo, 0.2), min(4.0 * hi, 0.45 * sf), order=3)
    sign = np.signbit(narrow)
    crossings = np.flatnonzero(sign[:-1] != sign[1:]) + 1
    if crossings.size < 4:
        return out
    peaks: list[int] = []
    troughs: list[int] = []
    for idx in range(len(crossings) - 1):
        c0, c1 = int(crossings[idx]), int(crossings[idx + 1])
        if narrow[c0] >= 0:
            peaks.append(c0 + int(np.argmax(broad[c0:c1])))
        else:
            troughs.append(c0 + int(np.argmin(broad[c0:c1])))
    troughs_arr = np.asarray(troughs, dtype=int)
    k = max(1, int(round(sharpness_window_sec * sf)))
    thresh = float(np.quantile(env, amplitude_quantile))
    rd_list: list[float] = []
    pt_list: list[float] = []
    for p in peaks:
        before = troughs_arr[troughs_arr < p]
        after = troughs_arr[troughs_arr > p]
        if before.size == 0 or after.size == 0:
            continue
        t0, t1 = int(before[-1]), int(after[0])
        if t0 - k < 0 or t1 + k >= x.size or env[p] < thresh:
            continue
        rise, decay = p - t0, t1 - p
        peak_sharp = 0.5 * ((broad[p] - broad[p - k]) + (broad[p] - broad[p + k]))
        # FIX: symmetric average of leading (t0) and trailing (t1) trough sharpness
        t0_sharp = 0.5 * ((broad[t0 + k] - broad[t0]) + (broad[t0 - k] - broad[t0]))
        t1_sharp = 0.5 * ((broad[t1 + k] - broad[t1]) + (broad[t1 - k] - broad[t1]))
        trough_sharp = 0.5 * (t0_sharp + t1_sharp)
        if rise > 0 and decay > 0 and peak_sharp > 0 and trough_sharp > 0:
            rd_list.append(float(math.log(rise / decay)))
            pt_list.append(float(math.log(peak_sharp / trough_sharp)))
    if not rd_list:
        return out
    return {
        "n_cycles": int(len(rd_list)),
        "rise_decay_asymmetry": float(np.mean(rd_list)),
        "peak_trough_asymmetry": float(np.mean(pt_list)),
    }


def _fit_ar_ridge(x: np.ndarray, order: int, ridge: float) -> np.ndarray:
    n = x.size
    rows = n - order
    design = np.empty((rows, order), dtype=float)
    for k in range(order):
        design[:, k] = x[order - 1 - k : n - 1 - k]
    target = x[order:]
    gram = design.T @ design
    scale = float(np.trace(gram)) / order if order else 1.0
    gram[np.diag_indices_from(gram)] += ridge * max(scale, 1e-12)
    return np.linalg.solve(gram, design.T @ target)


def _ar_forecast(x: np.ndarray, coef: np.ndarray, n_ahead: int) -> np.ndarray:
    order = coef.size
    history = list(x[-order:][::-1])
    out = np.empty(n_ahead, dtype=float)
    for i in range(n_ahead):
        val = float(np.dot(coef, history[:order]))
        out[i] = val
        history.insert(0, val)
        history.pop()
    return out


def pre_onset_phase(
    trace: np.ndarray,
    sf: float,
    onset_index: int,
    lo: float,
    hi: float,
    *,
    pre_cycles: float = 6.0,
    forecast_cycles: float = 1.5,
    filter_cycles: float = 3.0,
    ar_order: int | None = None,
    ridge: float = 1e-3,
    clean_spans: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Forward-only (strictly causal) onset phase via linear-phase FIR + ridge AR forecast.

    Never reads any sample at or after `onset_index`. Default `filter_cycles=3.0`
    ensures adequate FIR bandpass transition width (fixing v1's overly short 1.0 cycle).
    When `clean_spans` is provided, verifies 100% of the pre-onset filter support
    `[t_onset - n_pre/sf, t_onset]` lies within a single contiguous clean span;
    otherwise returns `NaN` (`method='unobservable_pre_onset_masked'`).
    """
    arr = np.asarray(trace, dtype=float)
    sf = float(sf)
    onset = int(onset_index)
    n_pre = int(round(float(pre_cycles) * sf / float(lo)))
    numtaps = int(round(float(filter_cycles) * sf / float(lo))) | 1
    half = numtaps // 2
    nan_out = {
        "phase_rad": float("nan"),
        "phase_deg": float("nan"),
        "amplitude": float("nan"),
        "method": "insufficient_pre_samples",
        "ar_order": 0,
    }
    n_usable = n_pre - 2 * half
    if n_usable < 16 or onset - n_pre < 0 or onset > arr.size:
        return nan_out
    if clean_spans is not None:
        t_req_start = (onset - n_pre) / sf
        t_req_end = onset / sf
        tol = 1.0 / sf + 1e-6
        covered = any((float(cs) <= t_req_start + tol) and (float(ce) >= t_req_end - tol) for cs, ce in clean_spans)
        if not covered:
            return {
                "phase_rad": float("nan"),
                "phase_deg": float("nan"),
                "amplitude": float("nan"),
                "method": "unobservable_pre_onset_masked",
                "ar_order": 0,
            }
    pre = arr[onset - n_pre : onset]
    if not np.all(np.isfinite(pre)):
        return nan_out
    pre = pre - float(np.mean(pre))
    taps = signal.firwin(numtaps, [float(lo), float(hi)], pass_zero=False, fs=sf)
    usable = np.convolve(pre, taps, mode="valid")
    order = int(ar_order) if ar_order is not None else int(min(round(sf / float(lo)), usable.size // 4, 300))
    order = max(2, min(order, usable.size - 2))
    coef = _fit_ar_ridge(usable, order, float(ridge))
    n_ahead = half + max(1, int(round(float(forecast_cycles) * sf / float(lo))))
    forecast = _ar_forecast(usable, coef, n_ahead)
    extended = np.concatenate([usable, forecast])
    analytic = signal.hilbert(extended)
    onset_at = usable.size + half
    ph = float(np.angle(analytic[onset_at]))
    return {
        "phase_rad": ph,
        "phase_deg": float(wrap_deg(ph)),
        "amplitude": float(np.abs(analytic[onset_at])),
        "method": "pre_onset_fir_ar_forecast",
        "ar_order": order,
    }


def pairwise_phase_consistency(phases_rad: np.ndarray) -> float:
    ph = np.asarray(phases_rad, dtype=float)
    ph = ph[np.isfinite(ph)]
    n = ph.size
    if n < 2:
        return float("nan")
    r2 = float(np.abs(np.sum(np.exp(1j * ph))) ** 2)
    return float((r2 - n) / (n * (n - 1)))


def extract_antialiased_lfp(
    recording: Any,
    channel_ids: Sequence[str],
    *,
    target_sf_hz: float = 1000.0,
    chunk_duration_sec: float = 60.0,
) -> tuple[np.ndarray, float]:
    """FIX (P1): Anti-aliased full-recording LFP extraction (zero 600s cap, zero aliasing).

    Streams chunk-by-chunk across 100% of frames using `scipy.signal.resample_poly`
    (polyphase FIR anti-aliasing lowpass before decimation) when `sf > target_sf_hz`,
    preventing high-frequency signals (e.g. 994 Hz at 10 kHz) from folding into
    low-frequency LFP bands (e.g. 6 Hz theta).
    """
    from .io import get_traces_in_uV

    sf = float(recording.get_sampling_frequency())
    n_frames = int(recording.get_num_frames(segment_index=0))
    ch_list = [str(c) for c in channel_ids]
    if n_frames <= 0 or not ch_list:
        return np.empty((0, len(ch_list)), dtype=np.float32), sf

    if sf <= float(target_sf_hz) * 1.25:
        step = 1
        out_sf = sf
    else:
        step = max(1, int(round(sf / float(target_sf_hz))))
        out_sf = sf / float(step)

    # Overlap chunks by 0.25 s on each side when decimating to avoid chunk-boundary FIR transients
    pad_f = int(round(0.25 * sf)) if step > 1 else 0
    chunk_f = max(step * 64, int(round(float(chunk_duration_sec) * sf)))
    # Align chunk_f to exact multiple of step
    chunk_f = (chunk_f // step) * step
    pad_f = (pad_f // step) * step

    parts: list[np.ndarray] = []
    for start in range(0, n_frames, chunk_f):
        stop = min(n_frames, start + chunk_f)
        read_s = max(0, start - pad_f)
        read_e = min(n_frames, stop + pad_f)
        tr = np.asarray(
            get_traces_in_uV(recording, segment_index=0, start_frame=read_s, end_frame=read_e, channel_ids=ch_list),
            dtype=np.float64,
        )
        # Fill any non-finite values with channel median solely so FIR anti-aliasing filter stays finite
        if not np.isfinite(tr).all():
            med = np.nanmedian(tr, axis=0, keepdims=True)
            med = np.where(np.isfinite(med), med, 0.0)
            tr = np.where(np.isfinite(tr), tr, med)
        if step > 1:
            dec = signal.resample_poly(tr, up=1, down=step, axis=0)
            trim_l = (start - read_s) // step
            expected_len = int(math.ceil((stop - start) / float(step)))
            dec = dec[trim_l : trim_l + expected_len, :]
            parts.append(dec.astype(np.float32))
        else:
            parts.append(tr.astype(np.float32))

    return np.vstack(parts) if parts else np.empty((0, len(ch_list)), dtype=np.float32), float(out_sf)


def extract_causal_decimated_lfp(
    recording: Any,
    channel_ids: Sequence[str],
    *,
    target_sf_hz: float = 1000.0,
    chunk_duration_sec: float = 120.0,
    m_aa: int = 4,
) -> tuple[np.ndarray, float, int, int]:
    """Strictly causal anti-aliased decimated LFP extraction (zero lookahead across samples).

    Returns `(traces_f32, out_sf_hz, decimation_step, aa_delay_dec_samples)`.
    Sample `j` of the returned array depends ONLY on raw frames `<= j * decimation_step`,
    guaranteeing zero post-onset leakage when persisted inside `lfp_trace_1khz.npz`.
    """
    from .io import get_traces_in_uV

    sf = float(recording.get_sampling_frequency())
    n_frames = int(recording.get_num_frames(segment_index=0))
    ch_list = [str(c) for c in channel_ids]
    if n_frames <= 0 or not ch_list:
        return np.empty((0, len(ch_list)), dtype=np.float32), sf, 1, 0

    if sf <= float(target_sf_hz) * 1.25:
        step = 1
        out_sf = sf
        aa_delay = 0
        taps_aa: np.ndarray | None = None
    else:
        step = max(1, int(round(sf / float(target_sf_hz))))
        out_sf = sf / float(step)
        aa_delay = int(m_aa)
        taps_aa = signal.firwin(2 * aa_delay * step + 1, 0.45 * out_sf, fs=sf)

    chunk_f = max(step * 64, int(round(float(chunk_duration_sec) * sf)))
    chunk_f = (chunk_f // step) * step

    zi: np.ndarray | None = None
    parts: list[np.ndarray] = []
    for start in range(0, n_frames, chunk_f):
        stop = min(n_frames, start + chunk_f)
        tr = np.asarray(
            get_traces_in_uV(recording, segment_index=0, start_frame=start, end_frame=stop, channel_ids=ch_list),
            dtype=np.float64,
        )
        if not np.isfinite(tr).all():
            tr = np.where(np.isfinite(tr), tr, 0.0)
        if step == 1 or taps_aa is None:
            parts.append(tr.astype(np.float32))
            continue
        if zi is None:
            zi_1d = signal.lfilter_zi(taps_aa, [1.0])
            zi = zi_1d[:, None] * tr[0:1, :]
        y_chunk, zi = signal.lfilter(taps_aa, [1.0], tr, axis=0, zi=zi)
        parts.append(y_chunk[::step, :].astype(np.float32))

    out = np.vstack(parts) if parts else np.empty((0, len(ch_list)), dtype=np.float32)
    return out, float(out_sf), int(step), int(aa_delay)


def causal_pre_onset_phase_from_1khz_trace(
    causal_trace_1d: np.ndarray,
    *,
    sf: float,
    raw_sf: float,
    decimation_step: int,
    aa_delay_samples: int,
    event_time_s: float,
    stream_start_time_s: float,
    lo_hz: float,
    hi_hz: float,
    pre_cycles: float = 6.0,
    forecast_cycles: float = 1.5,
    filter_cycles: float = 3.0,
    ar_order: int | None = None,
    ridge: float = 1e-3,
    clean_spans: Sequence[tuple[float, float]] | None = None,
    fixed_notches_hz: Sequence[float] = (),
    auto_notch_candidates_hz: Sequence[float] = (),
) -> dict[str, Any]:
    """Strictly causal pre-onset phase directly from persisted `causal_traces_uV` (0.0-bit post-onset leakage)."""
    arr = np.asarray(causal_trace_1d, dtype=np.float64)
    step = max(1, int(decimation_step))
    aa_del = max(0, int(aa_delay_samples))
    rel_t0 = float(event_time_s) - float(stream_start_time_s)
    raw_onset = int(math.floor(rel_t0 * float(raw_sf) + 1e-9))

    if rel_t0 < -1e-9:
        return {"phase_rad": float("nan"), "phase_deg": float("nan"), "amplitude": float("nan"), "method": "before_stream_start", "ar_order": 0}
    if raw_onset <= 0:
        return {"phase_rad": float("nan"), "phase_deg": float("nan"), "amplitude": float("nan"), "method": "insufficient_pre_samples", "ar_order": 0}

    j_last = (raw_onset - 1) // step
    end_dec = j_last + 1
    if end_dec > arr.size:
        return {"phase_rad": float("nan"), "phase_deg": float("nan"), "amplitude": float("nan"), "method": "insufficient_pre_samples", "ar_order": 0}

    lo = float(lo_hz)
    hi = float(hi_hz)
    if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi < 0.49 * float(sf)):
        return {"phase_rad": float("nan"), "phase_deg": float("nan"), "amplitude": float("nan"), "method": "band_exceeds_nyquist", "ar_order": 0}

    # Strictly pre-onset mains notch selection (< t_onset ONLY)
    if fixed_notches_hz:
        active_notches = tuple(sorted(float(f) for f in fixed_notches_hz if 2.0 < float(f) < 0.45 * float(sf)))
    elif auto_notch_candidates_hz:
        ln_s = max(0, end_dec - max(256, int(round(20.0 * float(sf)))))
        active_notches = _detect_pre_onset_mains_hz(arr[ln_s:end_dec, None], float(sf), auto_notch_candidates_hz)
    else:
        active_notches = ()

    numtaps_bp = int(round(float(filter_cycles) * float(sf) / lo)) | 1
    taps = signal.firwin(numtaps_bp, [lo, hi], pass_zero=False, fs=float(sf))
    for f0 in active_notches:
        n_nt = max(31, int(round(0.20 * float(sf)))) | 1
        lo_n = max(0.5, f0 - 2.0)
        hi_n = min(0.48 * float(sf), f0 + 2.0)
        if lo_n < hi_n:
            taps_nt = signal.firwin(n_nt, [lo_n, hi_n], pass_zero=True, fs=float(sf))
            taps = np.convolve(taps, taps_nt)

    half = len(taps) // 2
    n_pre = max(int(round(float(pre_cycles) * float(sf) / lo)), 2 * half + 64)
    start_dec = end_dec - n_pre
    if start_dec < 0 or (n_pre - 2 * half) < 16:
        return {"phase_rad": float("nan"), "phase_deg": float("nan"), "amplitude": float("nan"), "method": "insufficient_pre_samples", "ar_order": 0}

    if clean_spans is not None:
        t_req_start = max(0.0, float(start_dec - 2 * aa_del) / float(sf))
        t_req_end = float(j_last * step) / float(raw_sf)
        tol = 1.0 / float(sf) + 1e-6
        if not any((float(cs) <= t_req_start + tol) and (float(ce) >= t_req_end - tol) for cs, ce in clean_spans):
            return {
                "phase_rad": float("nan"),
                "phase_deg": float("nan"),
                "amplitude": float("nan"),
                "method": "unobservable_pre_onset_masked",
                "ar_order": 0,
            }

    pre = arr[start_dec:end_dec]
    if not np.all(np.isfinite(pre)):
        return {"phase_rad": float("nan"), "phase_deg": float("nan"), "amplitude": float("nan"), "method": "insufficient_pre_samples", "ar_order": 0}

    pre = pre - float(np.mean(pre))
    usable = np.convolve(pre, taps, mode="valid")
    order = int(ar_order) if ar_order is not None else int(min(round(float(sf) / lo), usable.size // 4, 300))
    order = max(2, min(order, usable.size - 2))
    coef = _fit_ar_ridge(usable, order, float(ridge))

    delta_dec = rel_t0 * float(sf) - float(j_last - half - aa_del)
    n_forecast_extra = max(1, int(round(float(forecast_cycles) * float(sf) / lo)))
    n_forecast = max(1, int(math.ceil(delta_dec)) + 2 + n_forecast_extra)
    forecast = _ar_forecast(usable, coef, n_forecast)
    extended = np.concatenate([usable, forecast])
    analytic = signal.hilbert(extended)

    idx_f = float(usable.size - 1) + delta_dec
    i0 = int(math.floor(idx_f))
    frac = idx_f - float(i0)
    if i0 < 0 or i0 + 1 >= analytic.size:
        return {"phase_rad": float("nan"), "phase_deg": float("nan"), "amplitude": float("nan"), "method": "insufficient_pre_samples", "ar_order": order}
    if frac <= 1e-9:
        z_at = analytic[i0]
        ph = float(np.angle(z_at))
        amp = float(np.abs(z_at))
    else:
        ph0 = float(np.angle(analytic[i0]))
        ph1 = float(np.angle(analytic[i0 + 1]))
        dph = float(np.angle(np.exp(1j * (ph1 - ph0))))
        ph = float(np.angle(np.exp(1j * (ph0 + frac * dph))))
        amp = float((1.0 - frac) * np.abs(analytic[i0]) + frac * np.abs(analytic[i0 + 1]))

    return {
        "phase_rad": ph,
        "phase_deg": float(wrap_deg(ph)),
        "amplitude": amp,
        "method": "pre_onset_fir_ar_forecast_1khz_causal",
        "ar_order": order,
    }


def is_causal_1khz_pre_onset_clean(
    causal_traces_2d: np.ndarray,
    sf: float,
    *,
    req_start_dec: int,
    end_dec: int,
    pad_s: float = 0.5,
    z_thresh: float = 7.0,
    min_dur_ms: float = 5.0,
    merge_gap_ms: float = 100.0,
) -> list[bool]:
    """Strictly causal pre-onset artifact check using ONLY `causal_traces_2d[:end_dec, :]` (< t_onset).

    Avoids post-onset leakage from whole-recording `bad_intervals.parquet` (whose two-sided
    `sosfiltfilt` highpass can ring backward from a massive post-onset stimulus artifact into `< t_onset`).
    """
    arr = np.asarray(causal_traces_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return []
    n_ch = int(arr.shape[1])
    if end_dec <= 0 or end_dec > arr.shape[0] or req_start_dec < 0 or sf <= 0.0:
        return [False] * n_ch

    # Inspect STRICTLY pre-onset history [0, end_dec) — zero post-onset sample access!
    hist = arr[:end_dec, :]
    med = np.nanmedian(hist, axis=0, keepdims=True)
    med = np.where(np.isfinite(med), med, 0.0)
    mad_sd = np.nanmedian(np.abs(hist - med), axis=0, keepdims=True) / 0.6744897501960817
    sd = np.where(np.isfinite(mad_sd) & (mad_sd > 1e-6), mad_sd, 1.0)

    lookback_f = int(math.ceil((float(pad_s) + float(merge_gap_ms) / 1000.0 + 0.25) * float(sf)))
    scan_s = max(0, int(req_start_dec) - lookback_f)
    sub = hist[scan_s:end_dec, :]
    n_sub = int(sub.shape[0])
    if n_sub == 0:
        return [False] * n_ch

    finite = np.isfinite(sub)
    rail = np.zeros_like(finite, dtype=bool)
    min_rail = max(8, int(round(0.008 * float(sf))))
    if n_sub >= min_rail:
        same = (sub[1:, :] == sub[:-1, :]) & finite[1:, :] & finite[:-1, :]
        for ci in range(n_ch):
            if same[:, ci].any():
                d_s = np.diff(same[:, ci].astype(np.int8), prepend=0, append=0)
                for r0, r1 in zip(np.flatnonzero(d_s == 1), np.flatnonzero(d_s == -1)):
                    if (r1 - r0) >= (min_rail - 1):
                        rail[r0 : min(n_sub, r1 + 1), ci] = True

    hard_bad = (~finite) | rail
    per_ch_bad = hard_bad | (np.abs(sub - med) / sd >= float(z_thresh))

    req_s_t = float(req_start_dec) / float(sf)
    req_e_t = float(end_dec) / float(sf)
    offset_s = float(scan_s) / float(sf)
    tol_s = 0.5 / float(sf)

    min_shared = 1 if n_ch == 1 else min(n_ch, max(2, int(math.ceil(0.25 * n_ch))))
    shared_bad = np.sum(per_ch_bad, axis=1) >= min_shared
    shared_hard = np.sum(hard_bad, axis=1) >= min_shared if n_ch > 1 else hard_bad[:, 0]
    shared_ivs = (
        _boolean_runs_to_intervals(
            shared_bad,
            shared_hard,
            float(sf),
            min_duration_ms=float(min_dur_ms),
            merge_gap_ms=float(merge_gap_ms),
            offset_sec=offset_s,
        )
        if shared_bad.any()
        else []
    )
    if any((float(a) < req_e_t - tol_s) and (float(b) + float(pad_s) > req_s_t + tol_s) for a, b in shared_ivs):
        return [False] * n_ch

    out_clean: list[bool] = []
    for ci in range(n_ch):
        if not per_ch_bad[:, ci].any():
            out_clean.append(True)
            continue
        ivs = _boolean_runs_to_intervals(
            per_ch_bad[:, ci],
            hard_bad[:, ci],
            float(sf),
            min_duration_ms=float(min_dur_ms),
            merge_gap_ms=float(merge_gap_ms),
            offset_sec=offset_s,
        )
        blocked = any((float(a) < req_e_t - tol_s) and (float(b) + float(pad_s) > req_s_t + tol_s) for a, b in ivs)
        out_clean.append(not blocked)
    return out_clean


def _detect_pre_onset_mains_hz(
    pre_traces_2d: np.ndarray,
    sf: float,
    candidate_freqs_hz: Sequence[float] = (50.0, 60.0),
    prominence_threshold_db: float = 6.0,
) -> tuple[float, ...]:
    """Detect dominant mains frequency strictly from pre-onset samples (`< t_onset`)."""
    if pre_traces_2d.ndim != 2 or pre_traces_2d.shape[0] < 256 or sf < 120.0:
        return ()
    finite_rows = np.all(np.isfinite(pre_traces_2d), axis=1)
    tr = pre_traces_2d[finite_rows]
    if tr.shape[0] < 256:
        return ()
    nperseg = min(tr.shape[0], max(256, int(round(2.0 * sf))))
    freqs, psd = signal.welch(tr, fs=sf, nperseg=nperseg, axis=0)
    psd_db = 10.0 * np.log10(np.clip(np.median(psd, axis=1), 1e-30, None))
    scores: dict[float, float] = {}
    for f0 in candidate_freqs_hz:
        f_val = float(f0)
        if f_val >= 0.48 * sf:
            continue
        peak_mask = (freqs >= f_val - 1.5) & (freqs <= f_val + 1.5)
        flank_mask = ((freqs >= f_val - 6.0) & (freqs < f_val - 2.0)) | ((freqs > f_val + 2.0) & (freqs <= f_val + 6.0))
        if peak_mask.any() and flank_mask.any():
            scores[f_val] = float(np.max(psd_db[peak_mask]) - np.median(psd_db[flank_mask]))
    if not scores:
        return ()
    best_f = max(scores, key=lambda k: scores[k])
    return (best_f,) if scores[best_f] >= float(prominence_threshold_db) else ()


class _CausalPreOnsetArtifactTracker:
    """Strictly causal, bounded-RAM incremental artifact tracker for pre-onset phase gating.

    Advances monotonically in small `float32` chunks strictly up to each event's `raw_onset`
    (NEVER reading any sample `>= raw_onset` and NEVER re-reading earlier history across
    adjacent events!). Enforces BOTH per-channel AND stream-wide shared artifact votes.
    """

    def __init__(
        self,
        recording: Any,
        channel_ids: Sequence[str],
        *,
        raw_sf: float,
        qc_cfg: Mapping[str, Any],
        stream_domain: str = "LFP",
    ) -> None:
        self.recording = recording
        self.ch_list = [str(c) for c in channel_ids]
        self.n_ch = len(self.ch_list)
        self.raw_sf = float(raw_sf)
        self.dom = str(stream_domain or "LFP").upper()
        cfg = dict(qc_cfg or {})
        if self.dom == "WBC":
            self.z_thresh = float(cfg.get("wbc_artifact_z", 10.0))
            self.min_dur_ms = float(cfg.get("wbc_artifact_min_duration_ms", 3.0))
            self.merge_gap_ms = float(cfg.get("wbc_artifact_merge_gap_ms", 50.0))
            self.min_ch = int(cfg.get("wbc_shared_min_channels", 2))
            self.min_frac = float(cfg.get("wbc_shared_min_fraction", 0.25))
        else:
            self.z_thresh = float(cfg.get("lfp_artifact_z", 7.0))
            self.min_dur_ms = float(cfg.get("lfp_artifact_min_duration_ms", 5.0))
            self.merge_gap_ms = float(cfg.get("lfp_artifact_merge_gap_ms", 100.0))
            self.min_ch = int(cfg.get("lfp_shared_min_channels", 2))
            self.min_frac = float(cfg.get("lfp_shared_min_fraction", 0.25))
        self.pad_s = float(cfg.get("mask_padding_sec", 0.5))
        self.min_shared = (
            1
            if self.n_ch == 1
            else min(self.n_ch, max(self.min_ch, int(math.ceil(self.min_frac * self.n_ch)), 2))
        )

        # Bounded float32 chunk (~8 MB max per chunk even at 30 kHz x 128 ch)
        self.chunk_frames = max(
            64,
            min(int(round(5.0 * self.raw_sf)), max(256, int(2_000_000 // max(1, self.n_ch)))),
        )
        # Strided deterministic causal baseline ring (<= 4096 float32 samples/ch => <= 2 MB at 128 ch!)
        self.stride_f = max(1, int(round(self.raw_sf / 250.0)))
        self.max_base_samples = 4096
        self.cursor_frame = 0
        self._det_ring: list[np.ndarray] = []
        self._det_ring_len = 0
        self._bb_ring: list[np.ndarray] = []
        self._bb_ring_len = 0

    def _append_ring(self, ring: list[np.ndarray], cur_len: int, arr: np.ndarray) -> int:
        if arr.shape[0] == 0:
            return cur_len
        ring.append(arr)
        cur_len += int(arr.shape[0])
        while cur_len > self.max_base_samples and len(ring) > 1:
            excess = cur_len - self.max_base_samples
            head_n = int(ring[0].shape[0])
            if head_n <= excess:
                ring.pop(0)
                cur_len -= head_n
            else:
                ring[0] = ring[0][excess:, :]
                cur_len -= excess
                break
        if cur_len > self.max_base_samples and len(ring) == 1:
            ring[0] = ring[0][-self.max_base_samples :, :]
            cur_len = int(ring[0].shape[0])
        return cur_len

    def advance_to(self, target_frame: int) -> None:
        """Read ONLY new delta frames `[cursor_frame, target_frame)` in bounded float32 chunks."""
        from .io import get_traces_in_uV
        from .qc import _highpass_chunk

        tgt = int(target_frame)
        if tgt <= self.cursor_frame or self.n_ch == 0:
            return
        pos = self.cursor_frame
        while pos < tgt:
            end = min(tgt, pos + self.chunk_frames)
            chunk = np.asarray(
                get_traces_in_uV(self.recording, segment_index=0, start_frame=pos, end_frame=end, channel_ids=self.ch_list),
                dtype=np.float32,
            )
            if chunk.ndim == 1:
                chunk = chunk[:, None]
            finite = np.isfinite(chunk)
            if self.dom == "WBC" and self.raw_sf > 700.0 and chunk.shape[0] >= 64:
                det_c = _highpass_chunk(chunk.astype(np.float64), self.raw_sf, cutoff_hz=300.0).astype(np.float32)
            else:
                med_c = np.nanmedian(np.where(finite, chunk, np.nan), axis=0, keepdims=True)
                med_c = np.where(np.isfinite(med_c), med_c, 0.0).astype(np.float32)
                det_c = chunk - med_c

            # Deterministic phase alignment to global sample index so chunking never shifts subsampling
            rem = pos % self.stride_f
            first_off = 0 if rem == 0 else (self.stride_f - rem)
            if first_off < chunk.shape[0]:
                self._det_ring_len = self._append_ring(self._det_ring, self._det_ring_len, det_c[first_off :: self.stride_f, :])
                if self.dom == "WBC":
                    self._bb_ring_len = self._append_ring(self._bb_ring, self._bb_ring_len, chunk[first_off :: self.stride_f, :])
            pos = end
        self.cursor_frame = tgt

    def is_clean_by_channel(self, *, raw_onset: int, read_s: int) -> dict[str, bool]:
        """Evaluate strictly-causal per-channel + shared artifact masks on `[scan_s, raw_onset)`."""
        from .io import get_traces_in_uV
        from .qc import _boolean_runs_to_intervals, _highpass_chunk

        if self.n_ch == 0 or raw_onset <= 0:
            return {ch: False for ch in self.ch_list}

        self.advance_to(raw_onset)
        if not self._det_ring:
            return {ch: False for ch in self.ch_list}

        det_hist = np.concatenate(self._det_ring, axis=0)
        sd_vec = (
            np.nanmedian(np.abs(np.where(np.isfinite(det_hist), det_hist, np.nan)), axis=0)
            / 0.6744897501960817
        ).astype(np.float64)
        sd_vec = np.where(np.isfinite(sd_vec) & (sd_vec > 1e-6), sd_vec, 1e-6)

        if self.dom == "WBC" and self._bb_ring:
            bb_hist = np.concatenate(self._bb_ring, axis=0)
            bb_fin = np.isfinite(bb_hist)
            bb_med = np.nanmedian(np.where(bb_fin, bb_hist, np.nan), axis=0).astype(np.float64)
            bb_med = np.where(np.isfinite(bb_med), bb_med, 0.0)
            bb_sd = (
                np.nanmedian(np.abs(np.where(bb_fin, bb_hist - bb_med[None, :], np.nan)), axis=0)
                / 0.6744897501960817
            ).astype(np.float64)
            bb_sd = np.where(np.isfinite(bb_sd) & (bb_sd > 1e-6), bb_sd, 1e-6)
        else:
            bb_med = np.zeros(self.n_ch, dtype=np.float64)
            bb_sd = np.ones(self.n_ch, dtype=np.float64)

        # Read ONLY the local pre-onset window that can mask `[read_s, raw_onset)` (~2-4 s)
        margin_f = int(math.ceil((self.pad_s + self.merge_gap_ms / 1000.0 + 0.05) * self.raw_sf))
        scan_s = max(0, int(read_s) - margin_f)
        loc = np.asarray(
            get_traces_in_uV(self.recording, segment_index=0, start_frame=scan_s, end_frame=raw_onset, channel_ids=self.ch_list),
            dtype=np.float32,
        )
        if loc.ndim == 1:
            loc = loc[:, None]
        n_loc = int(loc.shape[0])
        if n_loc == 0:
            return {ch: False for ch in self.ch_list}

        finite = np.isfinite(loc)
        rail = np.zeros_like(finite, dtype=bool)
        if n_loc >= 8:
            same = (loc[1:, :] == loc[:-1, :]) & finite[1:, :] & finite[:-1, :]
            for ci in range(self.n_ch):
                if same[:, ci].any():
                    d_s = np.diff(same[:, ci].astype(np.int8), prepend=0, append=0)
                    for r0, r1 in zip(np.flatnonzero(d_s == 1), np.flatnonzero(d_s == -1)):
                        if (r1 - r0) >= 7:
                            rail[r0 : min(n_loc, r1 + 1), ci] = True

        if self.dom == "WBC" and self.raw_sf > 700.0 and n_loc >= 64:
            det_loc = _highpass_chunk(loc.astype(np.float64), self.raw_sf, cutoff_hz=300.0)
        else:
            med_l = np.nanmedian(np.where(finite, loc, np.nan), axis=0, keepdims=True)
            med_l = np.where(np.isfinite(med_l), med_l, 0.0)
            det_loc = loc.astype(np.float64) - med_l

        abs_z = np.abs(det_loc) / sd_vec[None, :]
        hard_bad = (~finite) | rail
        per_ch_bad = hard_bad | (abs_z >= self.z_thresh)

        if self.dom == "WBC":
            bb_raw = (np.abs(loc.astype(np.float64) - bb_med[None, :]) / bb_sd[None, :]) >= max(self.z_thresh, 12.0)
            min_bb_f = max(1, int(round(0.010 * self.raw_sf)))
            for ci in range(self.n_ch):
                if bb_raw[:, ci].any():
                    d_bb = np.diff(bb_raw[:, ci].astype(np.int8), prepend=0, append=0)
                    for r0, r1 in zip(np.flatnonzero(d_bb == 1), np.flatnonzero(d_bb == -1)):
                        if (r1 - r0) >= min_bb_f:
                            per_ch_bad[r0:r1, ci] = True

        req_s_t = read_s / self.raw_sf
        req_e_t = raw_onset / self.raw_sf
        offset_s = scan_s / self.raw_sf
        tol_s = 1.0 / self.raw_sf + 1e-6

        # Stream-wide shared artifact voting (e.g., >=2 of 3 channels simultaneously artifacted -> blocks all channels!)
        shared_bad = np.sum(per_ch_bad, axis=1) >= self.min_shared
        shared_hard = np.sum(hard_bad, axis=1) >= self.min_shared if self.n_ch > 1 else hard_bad[:, 0]
        shared_ivs = (
            _boolean_runs_to_intervals(
                shared_bad,
                shared_hard,
                self.raw_sf,
                min_duration_ms=self.min_dur_ms,
                merge_gap_ms=self.merge_gap_ms,
                offset_sec=offset_s,
            )
            if shared_bad.any()
            else []
        )
        shared_blocked = any((float(a) < req_e_t - tol_s) and (float(b) + self.pad_s > req_s_t + tol_s) for a, b in shared_ivs)

        clean_map: dict[str, bool] = {}
        for ci, ch in enumerate(self.ch_list):
            if shared_blocked:
                clean_map[ch] = False
                continue
            if not per_ch_bad[:, ci].any():
                clean_map[ch] = True
                continue
            ivs = _boolean_runs_to_intervals(
                per_ch_bad[:, ci],
                hard_bad[:, ci],
                self.raw_sf,
                min_duration_ms=self.min_dur_ms,
                merge_gap_ms=self.merge_gap_ms,
                offset_sec=offset_s,
            )
            blocked = any((float(a) < req_e_t - tol_s) and (float(b) + self.pad_s > req_s_t + tol_s) for a, b in ivs)
            clean_map[ch] = not blocked
        return clean_map


def compute_causal_event_pre_onset_phases_from_recording(
    recording: Any,
    channel_ids: Sequence[str],
    *,
    recording_id: str,
    clean_spans_by_channel: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    events_df: pd.DataFrame | None,
    target_sf_hz: float = 1000.0,
    phase_band: tuple[float, float] = (4.0, 8.0),
    pre_cycles: float = 6.0,
    forecast_cycles: float = 1.5,
    filter_cycles: float = 3.0,
    notch_freqs_hz: Sequence[float] = (),
    auto_notch_candidates_hz: Sequence[float] = (),
    ar_order: int | None = None,
    ridge: float = 1e-3,
    stream_start_time_s: float | None = None,
    causal_qc_cfg: Mapping[str, Any] | None = None,
    causal_stream_domain: str = "LFP",
    rereference_mode: str = "none",
    geometry_df: pd.DataFrame | None = None,
    lfp_input_reference: str = "hardware_native",
) -> pd.DataFrame:
    """Strictly causal pre-onset slow-wave phase directly from the RAW stream.

    Hard causality guarantee:
    For an event at physical time `t0`, stream alignment (`raw_onset = floor((t0 - stream_t0) * raw_sf)`),
    optional causal artifact masking (`causal_qc_cfg`), automatic mains line-noise detection,
    and signal filtering/AR forecasting read ONLY raw frames strictly prior to `t0` (`< raw_onset`).
    Mutating ANY raw sample at or after `t0` produces bit-for-bit identical phases and observability!
    """
    from .io import get_recording_start_time_s, get_traces_in_uV

    ch_list = [str(c) for c in channel_ids]
    if events_df is None or events_df.empty or "event_time_s" not in events_df.columns or not ch_list:
        return pd.DataFrame()
    rec_ev = events_df.loc[events_df["recording_id"].astype(str) == str(recording_id)].sort_values("event_time_s")
    if rec_ev.empty:
        return pd.DataFrame()

    reref_norm = str(rereference_mode or "none").strip().lower()
    _, ref_ch_list, _ = apply_lfp_rereference(
        np.zeros((1, len(ch_list)), dtype=np.float32),
        ch_list,
        mode=reref_norm,
        geometry_df=geometry_df,
        lfp_input_reference=lfp_input_reference,
    )
    if not ref_ch_list:
        return pd.DataFrame()

    constituents_by_ref_ch: dict[str, list[str]]
    if reref_norm == "none" or len(ch_list) < 2:
        constituents_by_ref_ch = {ch: [ch] for ch in ref_ch_list}
    elif reref_norm == "car":
        constituents_by_ref_ch = {ch: list(ch_list) for ch in ref_ch_list}
    elif reref_norm == "cmr":
        constituents_by_ref_ch = {ch: [ch] for ch in ref_ch_list}
    else:
        order = list(range(len(ch_list)))
        if geometry_df is not None and not geometry_df.empty and {"channel_id", "y_um"} <= set(geometry_df.columns):
            g_map: dict[str, tuple[float, float]] = {}
            for r_g in geometry_df.itertuples(index=False):
                cid_g = str(getattr(r_g, "channel_id", "")).strip()
                y_v = float(getattr(r_g, "y_um", 0.0))
                x_v = float(getattr(r_g, "x_um", 0.0)) if hasattr(r_g, "x_um") else 0.0
                if cid_g and np.isfinite(y_v):
                    g_map[cid_g] = (x_v, y_v)
            if all(c in g_map for c in ch_list):
                order = sorted(range(len(ch_list)), key=lambda idx: (g_map[ch_list[idx]][0], g_map[ch_list[idx]][1], idx))
        if reref_norm == "bipolar_adjacent":
            constituents_by_ref_ch = {
                f"{ch_list[order[k]]}-{ch_list[order[k + 1]]}": [ch_list[order[k]], ch_list[order[k + 1]]]
                for k in range(len(order) - 1)
            }
        else:
            constituents_by_ref_ch = {}
            for pos, idx in enumerate(order):
                if pos == 0:
                    constituents_by_ref_ch[ch_list[idx]] = [ch_list[idx], ch_list[order[1]]]
                elif pos == len(order) - 1:
                    constituents_by_ref_ch[ch_list[idx]] = [ch_list[idx], ch_list[order[-2]]]
                else:
                    constituents_by_ref_ch[ch_list[idx]] = [
                        ch_list[order[pos - 1]],
                        ch_list[idx],
                        ch_list[order[pos + 1]],
                    ]

    raw_sf = float(recording.get_sampling_frequency())
    n_frames_total = int(recording.get_num_frames(segment_index=0))
    stream_t0 = (
        float(stream_start_time_s)
        if (stream_start_time_s is not None and np.isfinite(float(stream_start_time_s)))
        else float(get_recording_start_time_s(recording))
    )
    lo, hi = float(phase_band[0]), float(phase_band[1])

    if raw_sf <= float(target_sf_hz) * 1.25:
        step = 1
        out_sf = raw_sf
        m_aa = 0
        taps_aa = np.array([1.0], dtype=float)
    else:
        step = max(1, int(round(raw_sf / float(target_sf_hz))))
        out_sf = raw_sf / float(step)
        m_aa = 4
        taps_aa = signal.firwin(2 * m_aa * step + 1, 0.45 * out_sf, fs=raw_sf)

    # Nyquist guard: if the phase band's upper cutoff meets or exceeds Nyquist (e.g., 4-8 Hz on 16 Hz LFP),
    # emit NaN rows with explicit `phase_band_exceeds_nyquist` status instead of crashing precheck!
    if not (np.isfinite(out_sf) and out_sf > 0.0 and np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi < 0.99 * (0.5 * out_sf)):
        nyq_rows: list[dict[str, Any]] = []
        for ev in rec_ev.itertuples(index=False):
            t0 = float(ev.event_time_s)
            ev_id = str(getattr(ev, "event_id", ""))
            ev_name = str(getattr(ev, "event_name", ""))
            for ch in ref_ch_list:
                nyq_rows.append(
                    {
                        "recording_id": str(recording_id),
                        "channel_id": ch,
                        "event_id": ev_id,
                        "event_name": ev_name,
                        "event_time_s": t0,
                        "phase_band_lo_hz": lo,
                        "phase_band_hi_hz": hi,
                        "phase_rad": float("nan"),
                        "phase_deg": float("nan"),
                        "amplitude": float("nan"),
                        "method": "phase_band_exceeds_nyquist",
                        "ar_order": 0,
                    }
                )
        return pd.DataFrame(nyq_rows)

    numtaps_bp = int(round(float(filter_cycles) * out_sf / lo)) | 1
    base_taps_bp = signal.firwin(numtaps_bp, [lo, hi], pass_zero=False, fs=out_sf)
    taps_cache: dict[tuple[float, ...], np.ndarray] = {}
    causal_tracker = (
        _CausalPreOnsetArtifactTracker(
            recording,
            ch_list,
            raw_sf=raw_sf,
            qc_cfg=causal_qc_cfg,
            stream_domain=causal_stream_domain,
        )
        if causal_qc_cfg is not None
        else None
    )

    def _get_taps(notches: tuple[float, ...]) -> np.ndarray:
        key = tuple(sorted(float(f) for f in notches if 2.0 < float(f) < 0.45 * out_sf))
        if key in taps_cache:
            return taps_cache[key]
        t_cur = base_taps_bp
        for f0 in key:
            n_nt = max(31, int(round(0.20 * out_sf))) | 1
            lo_n = max(0.5, f0 - 2.0)
            hi_n = min(0.48 * out_sf, f0 + 2.0)
            if lo_n < hi_n:
                taps_nt = signal.firwin(n_nt, [lo_n, hi_n], pass_zero=True, fs=out_sf)
                t_cur = np.convolve(t_cur, taps_nt)
        taps_cache[key] = t_cur
        return t_cur

    fixed_notches = tuple(float(f) for f in notch_freqs_hz)
    auto_cands = tuple(float(f) for f in auto_notch_candidates_hz)
    n_forecast_extra = max(1, int(round(float(forecast_cycles) * out_sf / lo)))
    ln_window_frames = max(256, int(round(20.0 * raw_sf)))
    if len(ch_list) <= 32:
        ch_subset_ln = ch_list
    else:
        pick_ln = np.linspace(0, len(ch_list) - 1, num=32, dtype=int)
        ch_subset_ln = [ch_list[i] for i in dict.fromkeys(pick_ln.tolist())]

    ph_rows: list[dict[str, Any]] = []
    for ev in rec_ev.itertuples(index=False):
        t0 = float(ev.event_time_s)
        ev_id = str(getattr(ev, "event_id", ""))
        ev_name = str(getattr(ev, "event_name", ""))
        rel_t0 = t0 - stream_t0
        raw_onset = int(math.floor(rel_t0 * raw_sf + 1e-9))

        if raw_onset <= 0 or raw_onset > n_frames_total:
            miss_method = "before_stream_start" if rel_t0 < -1e-9 else "insufficient_pre_samples"
            for ch in ref_ch_list:
                ph_rows.append(
                    {
                        "recording_id": str(recording_id),
                        "channel_id": ch,
                        "event_id": ev_id,
                        "event_name": ev_name,
                        "event_time_s": t0,
                        "phase_band_lo_hz": lo,
                        "phase_band_hi_hz": hi,
                        "phase_rad": float("nan"),
                        "phase_deg": float("nan"),
                        "amplitude": float("nan"),
                        "method": miss_method,
                        "ar_order": 0,
                    }
                )
            continue

        # Strictly pre-onset mains frequency selection (zero post-onset leakage!)
        if fixed_notches:
            ev_notches = fixed_notches
        elif auto_cands:
            ln_s = max(0, raw_onset - ln_window_frames)
            pre_ln_tr = np.asarray(
                get_traces_in_uV(recording, segment_index=0, start_frame=ln_s, end_frame=raw_onset, channel_ids=ch_subset_ln),
                dtype=np.float64,
            )
            ev_notches = _detect_pre_onset_mains_hz(pre_ln_tr, raw_sf, auto_cands)
        else:
            ev_notches = ()

        taps = _get_taps(ev_notches)
        half = len(taps) // 2
        n_pre_dec = max(int(round(float(pre_cycles) * out_sf / lo)), 2 * half + 64)
        n_raw_needed = (n_pre_dec - 1) * step + 1 + 2 * m_aa * step
        read_s = raw_onset - n_raw_needed

        if read_s < 0 or (n_pre_dec - 2 * half) < 16:
            for ch in ref_ch_list:
                ph_rows.append(
                    {
                        "recording_id": str(recording_id),
                        "channel_id": ch,
                        "event_id": ev_id,
                        "event_name": ev_name,
                        "event_time_s": t0,
                        "phase_band_lo_hz": lo,
                        "phase_band_hi_hz": hi,
                        "phase_rad": float("nan"),
                        "phase_deg": float("nan"),
                        "amplitude": float("nan"),
                        "method": "insufficient_pre_samples",
                        "ar_order": 0,
                    }
                )
            continue

        t_req_start = stream_t0 + read_s / raw_sf
        t_req_end = stream_t0 + raw_onset / raw_sf
        tol = 1.0 / raw_sf + 1e-6

        causal_clean_map = (
            causal_tracker.is_clean_by_channel(raw_onset=raw_onset, read_s=read_s)
            if causal_tracker is not None
            else None
        )

        # Read STRICTLY pre-onset raw samples [read_s, raw_onset) — zero post-onset access!
        raw_slice = np.asarray(
            get_traces_in_uV(recording, segment_index=0, start_frame=read_s, end_frame=raw_onset, channel_ids=ch_list),
            dtype=np.float64,
        )
        if reref_norm == "none" or len(ch_list) < 2:
            work_slice = raw_slice
        else:
            ref_arr32, _, _ = apply_lfp_rereference(
                raw_slice,
                ch_list,
                mode=reref_norm,
                geometry_df=geometry_df,
                lfp_input_reference=lfp_input_reference,
            )
            work_slice = np.asarray(ref_arr32, dtype=np.float64)

        for ci, ch in enumerate(ref_ch_list):
            constituents = constituents_by_ref_ch.get(ch, [ch])
            if clean_spans_by_channel is not None:
                if ch in clean_spans_by_channel:
                    spans = clean_spans_by_channel.get(ch, [])
                    covered = any((float(cs) <= t_req_start + tol) and (float(ce) >= t_req_end - tol) for cs, ce in spans)
                else:
                    covered = all(
                        any(
                            (float(cs) <= t_req_start + tol) and (float(ce) >= t_req_end - tol)
                            for cs, ce in clean_spans_by_channel.get(c_raw, [])
                        )
                        for c_raw in constituents
                    )
            else:
                covered = True
            if causal_clean_map is not None:
                covered = covered and all(bool(causal_clean_map.get(c_raw, False)) for c_raw in constituents)
            if not covered:
                res = {
                    "phase_rad": float("nan"),
                    "phase_deg": float("nan"),
                    "amplitude": float("nan"),
                    "method": "unobservable_pre_onset_masked",
                    "ar_order": 0,
                }
            else:
                col = work_slice[:, ci]
                if not np.all(np.isfinite(col)):
                    res = {
                        "phase_rad": float("nan"),
                        "phase_deg": float("nan"),
                        "amplitude": float("nan"),
                        "method": "insufficient_pre_samples",
                        "ar_order": 0,
                    }
                else:
                    col_c = col - float(np.mean(col))
                    if step > 1:
                        aa_valid = signal.fftconvolve(col_c, taps_aa, mode="valid")
                        dec_pre = aa_valid[::-step][::-1]
                    else:
                        dec_pre = col_c
                    dec_pre = dec_pre - float(np.mean(dec_pre))
                    usable = np.convolve(dec_pre, taps, mode="valid")
                    order = int(ar_order) if ar_order is not None else int(min(round(out_sf / lo), usable.size // 4, 300))
                    order = max(2, min(order, usable.size - 2))
                    coef = _fit_ar_ridge(usable, order, float(ridge))
                    total_delay = half + m_aa
                    forecast = _ar_forecast(usable, coef, total_delay + n_forecast_extra)
                    extended = np.concatenate([usable, forecast])
                    analytic = signal.hilbert(extended)
                    # Compensate exact decimation grid offset +(step-1)/raw_sf when step > 1
                    onset_at = usable.size + total_delay - (1 if step > 1 else 0)
                    ph = float(np.angle(analytic[onset_at]))
                    res = {
                        "phase_rad": ph,
                        "phase_deg": float(wrap_deg(ph)),
                        "amplitude": float(np.abs(analytic[onset_at])),
                        "method": "pre_onset_fir_ar_forecast_raw_causal",
                        "ar_order": order,
                    }
            ph_rows.append(
                {
                    "recording_id": str(recording_id),
                    "channel_id": ch,
                    "event_id": ev_id,
                    "event_name": ev_name,
                    "event_time_s": t0,
                    "phase_band_lo_hz": lo,
                    "phase_band_hi_hz": hi,
                    **res,
                }
            )
    return pd.DataFrame(ph_rows)


def compute_recording_lfp_products(
    lfp_2d: np.ndarray,
    sf: float,
    channel_ids: Sequence[str],
    *,
    recording_id: str,
    clean_spans_by_channel: Mapping[str, Sequence[tuple[float, float]]],
    common_clean_spans: Sequence[tuple[float, float]],
    bands: Mapping[str, tuple[float, float]],
    events_df: pd.DataFrame | None = None,
    nperseg_sec: float = 2.0,
    edge_trim_sec: float = 2.0,
    phase_band: tuple[float, float] = (4.0, 8.0),
    phase_filter_cycles: float = 3.0,
    psd_method: str = "welch",
    dpss_cfg: Mapping[str, Any] | None = None,
    notched_freqs_hz: Sequence[float] = (),
    volume_conduction_risk: str = "unspecified",
    max_coupling_channels: int = 128,
    stream_start_time_s: float = 0.0,
    raw_lfp_2d: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-channel band power, 1/f aperiodic, multi-span vectorized coupling, and causal pre-onset phases."""
    ch_list = [str(c) for c in channel_ids]
    d_cfg = dict(dpss_cfg or {})
    bp_rows: list[dict[str, Any]] = []
    ap_rows: list[dict[str, Any]] = []
    for ci, ch in enumerate(ch_list):
        f, pxx, psd_used = _psd_clean_spans_with_method(
            lfp_2d[:, ci],
            sf,
            clean_spans_by_channel.get(ch, []),
            nperseg_sec=nperseg_sec,
            psd_method=psd_method,
            dpss_window_sec=float(d_cfg.get("dpss_window_sec", 6.0)),
            dpss_step_sec=float(d_cfg.get("dpss_step_sec", 1.0)),
            dpss_nw=float(d_cfg.get("dpss_nw", 3.0)),
            dpss_ktap=int(d_cfg.get("dpss_ktap", 5)),
        )
        if f.size:
            for br in integrate_band_power(f, pxx, bands):
                bp_rows.append({"recording_id": str(recording_id), "channel_id": ch, **br, "psd_method_used": psd_used})
            ap = fit_aperiodic_1f(f, pxx, exclude_freqs_hz=notched_freqs_hz)
            ap_rows.append({"recording_id": str(recording_id), "channel_id": ch, **ap, "psd_method_used": psd_used})

    # Vectorized multi-span pairwise LFP coupling across ALL valid jointly-clean spans per pair
    # (never discarding 90% of recording for only the single longest span, and O(C) FFTs instead of O(C^2)!).
    from .intervals import intersect_intervals

    cpl_rows: list[dict[str, Any]] = []
    min_pair_frames = int(round(max(2.0 * nperseg_sec, 2.0 * edge_trim_sec + 1.0) * sf))
    if len(ch_list) >= 2:
        if len(ch_list) <= max(2, int(max_coupling_channels)):
            cpl_idx = list(range(len(ch_list)))
        else:
            pick = np.linspace(0, len(ch_list) - 1, num=max(2, int(max_coupling_channels)), dtype=int)
            cpl_idx = list(dict.fromkeys(pick.tolist()))

        # Group channels that share identical clean spans (the 99% case: all clean channels share common_clean_spans!)
        norm_spans_by_ci: dict[int, tuple[tuple[float, float], ...]] = {}
        for ci in cpl_idx:
            ch = ch_list[ci]
            raw_sp = clean_spans_by_channel.get(ch, common_clean_spans)
            norm_spans_by_ci[ci] = tuple((round(float(a), 6), round(float(b), 6)) for a, b in raw_sp)

        def _combine_multi_span_rows(
            span_results: list[tuple[float, list[dict[str, Any]]]]
        ) -> list[dict[str, Any]]:
            if not span_results:
                return []
            if len(span_results) == 1:
                return span_results[0][1]
            metric_keys = (
                "coherence",
                "imaginary_coherence",
                "wpli_debiased",
                "plv",
                "ppc",
                "amplitude_envelope_correlation",
                "orth_amplitude_envelope_correlation",
            )
            acc: dict[tuple[str, str, str], dict[str, Any]] = {}
            for weight_s, rows_s in span_results:
                for r in rows_s:
                    k = (r["channel_i"], r["channel_j"], r["band"])
                    slot = acc.get(k)
                    if slot is None:
                        slot = {
                            "channel_i": r["channel_i"],
                            "channel_j": r["channel_j"],
                            "band": r["band"],
                            "n_welch_segments": 0,
                            "volume_conduction_risk": r.get("volume_conduction_risk", volume_conduction_risk),
                            "_num": {mk: 0.0 for mk in metric_keys},
                            "_den": {mk: 0.0 for mk in metric_keys},
                        }
                        acc[k] = slot
                    slot["n_welch_segments"] += int(r.get("n_welch_segments", 0))
                    for mk in metric_keys:
                        val = float(r.get(mk, np.nan))
                        if np.isfinite(val):
                            slot["_num"][mk] += weight_s * val
                            slot["_den"][mk] += weight_s
            merged_rows: list[dict[str, Any]] = []
            for slot in acc.values():
                row_out = {
                    "channel_i": slot["channel_i"],
                    "channel_j": slot["channel_j"],
                    "band": slot["band"],
                    "n_welch_segments": int(slot["n_welch_segments"]),
                    "volume_conduction_risk": slot["volume_conduction_risk"],
                }
                for mk in metric_keys:
                    row_out[mk] = float(slot["_num"][mk] / slot["_den"][mk]) if slot["_den"][mk] > 0.0 else np.nan
                merged_rows.append(row_out)
            return merged_rows

        unique_span_sets = set(norm_spans_by_ci.values())
        if len(unique_span_sets) == 1:
            # All channels share identical clean spans -> ONE batched multi-span vectorized pass!
            shared_spans = next(iter(unique_span_sets))
            span_res_list: list[tuple[float, list[dict[str, Any]]]] = []
            sub_names = [ch_list[ci] for ci in cpl_idx]
            for s_sp, e_sp in shared_spans:
                i0 = max(0, int(round(s_sp * sf)))
                i1 = min(lfp_2d.shape[0], int(round(e_sp * sf)))
                if (i1 - i0) < min_pair_frames:
                    continue
                seg = lfp_2d[i0:i1, cpl_idx]
                if not np.all(np.isfinite(seg)):
                    continue
                rows_sp = pairwise_coupling_by_band(
                    seg,
                    sf,
                    sub_names,
                    bands,
                    nperseg_sec=nperseg_sec,
                    edge_trim_sec=edge_trim_sec,
                    volume_conduction_risk=volume_conduction_risk,
                )
                if rows_sp:
                    span_res_list.append((float(i1 - i0) / sf, rows_sp))
            for row in _combine_multi_span_rows(span_res_list):
                cpl_rows.append({"recording_id": str(recording_id), **row})
        else:
            # Heterogeneous per-channel local masks: evaluate each pair over ALL its own jointly clean spans
            for idx_a, ci in enumerate(cpl_idx):
                for cj in cpl_idx[idx_a + 1 :]:
                    ch_i, ch_j = ch_list[ci], ch_list[cj]
                    if ch_i in clean_spans_by_channel and ch_j in clean_spans_by_channel:
                        pair_spans = intersect_intervals(clean_spans_by_channel[ch_i], clean_spans_by_channel[ch_j])
                    else:
                        pair_spans = list(common_clean_spans)
                    if not pair_spans:
                        continue
                    pair_span_res: list[tuple[float, list[dict[str, Any]]]] = []
                    for s_sp, e_sp in pair_spans:
                        i0 = max(0, int(round(s_sp * sf)))
                        i1 = min(lfp_2d.shape[0], int(round(e_sp * sf)))
                        if (i1 - i0) < min_pair_frames:
                            continue
                        seg = lfp_2d[i0:i1, [ci, cj]]
                        if not np.all(np.isfinite(seg)):
                            continue
                        rows_sp = pairwise_coupling_by_band(
                            seg,
                            sf,
                            [ch_i, ch_j],
                            bands,
                            nperseg_sec=nperseg_sec,
                            edge_trim_sec=edge_trim_sec,
                            volume_conduction_risk=volume_conduction_risk,
                        )
                        if rows_sp:
                            pair_span_res.append((float(i1 - i0) / sf, rows_sp))
                    for row in _combine_multi_span_rows(pair_span_res):
                        cpl_rows.append({"recording_id": str(recording_id), **row})

    # Causal pre-onset slow-wave phase per event per channel (strictly forward-only, using un-notched raw_lfp_2d when supplied!)
    ph_rows: list[dict[str, Any]] = []
    phase_src = raw_lfp_2d if raw_lfp_2d is not None else lfp_2d
    if events_df is not None and not events_df.empty and "event_time_s" in events_df.columns:
        rec_ev = events_df.loc[events_df["recording_id"].astype(str) == str(recording_id)].sort_values("event_time_s")
        t0_off = float(stream_start_time_s) if np.isfinite(float(stream_start_time_s)) else 0.0
        for ev in rec_ev.itertuples(index=False):
            t0 = float(ev.event_time_s)
            onset_idx = int(math.floor((t0 - t0_off) * sf + 1e-9))
            for ci, ch in enumerate(ch_list):
                ch_spans_rel = [
                    (float(a) - t0_off, float(b) - t0_off)
                    for a, b in clean_spans_by_channel.get(ch, [])
                ]
                res = pre_onset_phase(
                    phase_src[:, ci],
                    sf,
                    onset_idx,
                    phase_band[0],
                    phase_band[1],
                    filter_cycles=phase_filter_cycles,
                    clean_spans=ch_spans_rel,
                )
                ph_rows.append(
                    {
                        "recording_id": str(recording_id),
                        "channel_id": ch,
                        "event_id": str(getattr(ev, "event_id", "")),
                        "event_name": str(getattr(ev, "event_name", "")),
                        "event_time_s": t0,
                        "phase_band_lo_hz": float(phase_band[0]),
                        "phase_band_hi_hz": float(phase_band[1]),
                        **res,
                    }
                )

    return (
        pd.DataFrame(bp_rows),
        pd.DataFrame(ap_rows),
        pd.DataFrame(cpl_rows),
        pd.DataFrame(ph_rows),
    )


def compute_epoch_lfp_band_power(
    lfp_2d: np.ndarray,
    sf: float,
    channel_ids: Sequence[str],
    *,
    recording_id: str,
    epochs_df: pd.DataFrame | None,
    clean_spans_by_channel: Mapping[str, Sequence[tuple[float, float]]],
    bands: Mapping[str, tuple[float, float]],
    nperseg_sec: float = 2.0,
    psd_method: str = "welch",
    dpss_cfg: Mapping[str, Any] | None = None,
    stream_start_time_s: float = 0.0,
) -> pd.DataFrame:
    """Section B: Epoch-resolved LFP spectral band power strictly inside per-epoch clean spans."""
    from .intervals import intersect_intervals, total_interval_duration

    cols = [
        "recording_id", "epoch_id", "phase", "channel_id", "band",
        "band_lo_hz", "band_hi_hz", "nyquist_hz", "band_fully_covered",
        "total_range_fully_covered", "band_power", "band_power_fraction",
        "covered_band_power_fraction", "total_power_1_100", "valid_duration_s",
        "psd_method_used",
    ]
    if epochs_df is None or epochs_df.empty or lfp_2d.size == 0 or not channel_ids:
        return pd.DataFrame(columns=cols)
    rec_ep = epochs_df.loc[epochs_df["recording_id"].astype(str) == str(recording_id)].sort_values("start_s")
    if rec_ep.empty:
        return pd.DataFrame(columns=cols)
    ch_list = [str(c) for c in channel_ids]
    d_cfg = dict(dpss_cfg or {})
    t0_off = float(stream_start_time_s) if np.isfinite(float(stream_start_time_s)) else 0.0
    rows: list[dict[str, Any]] = []
    for ep in rec_ep.itertuples(index=False):
        ep_id = str(getattr(ep, "epoch_id", ""))
        phase = str(getattr(ep, "phase", ""))
        ep_s = float(getattr(ep, "start_s", 0.0)) - t0_off
        ep_e = float(getattr(ep, "stop_s", 0.0)) - t0_off
        if ep_e <= ep_s:
            continue
        for ci, ch in enumerate(ch_list):
            ch_sp_rel = [(float(a) - t0_off, float(b) - t0_off) for a, b in clean_spans_by_channel.get(ch, [])]
            ep_spans = intersect_intervals([(ep_s, ep_e)], ch_sp_rel)
            val_dur = total_interval_duration(ep_spans)
            if val_dur < float(nperseg_sec):
                continue
            f, pxx, psd_used = _psd_clean_spans_with_method(
                lfp_2d[:, ci],
                sf,
                ep_spans,
                nperseg_sec=nperseg_sec,
                psd_method=psd_method,
                dpss_window_sec=float(d_cfg.get("dpss_window_sec", 6.0)),
                dpss_step_sec=float(d_cfg.get("dpss_step_sec", 1.0)),
                dpss_nw=float(d_cfg.get("dpss_nw", 3.0)),
                dpss_ktap=int(d_cfg.get("dpss_ktap", 5)),
            )
            if f.size:
                for br in integrate_band_power(f, pxx, bands):
                    rows.append(
                        {
                            "recording_id": str(recording_id),
                            "epoch_id": ep_id,
                            "phase": phase,
                            "channel_id": ch,
                            **br,
                            "valid_duration_s": float(val_dur),
                            "psd_method_used": psd_used,
                        }
                    )
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def compute_spike_field_ppc(
    lfp_2d: np.ndarray,
    sf: float,
    channel_ids: Sequence[str],
    *,
    recording_id: str,
    unit_spike_trains: Mapping[str, np.ndarray],
    curated_units_df: pd.DataFrame | None,
    regions_df: pd.DataFrame | None = None,
    clean_spans_by_channel: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    unit_clean_spans_by_key: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    bands: Mapping[str, tuple[float, float]] | None = None,
    edge_trim_sec: float = 2.0,
    stream_start_time_s: float = 0.0,
    min_spikes: int = 10,
    prefer_other_channel_in_region: bool = True,
) -> pd.DataFrame:
    """Section B: Unbiased Vinck et al. (2010) Spike-Field Pairwise Phase Consistency from locked LFP traces.

    Pairs each unit hierarchically: same channel -> same brain region -> recording-wide fallback,
    evaluating strictly on jointly clean spike & LFP spans with edge trimming.
    """
    from .intervals import intersect_intervals, mask_times_to_intervals

    cols = [
        "recording_id", "unit_key", "channel_id", "lfp_pairing_scope", "band",
        "n_spikes_clean", "spike_field_ppc", "mean_phase_rad", "mean_phase_deg", "resultant_length",
    ]
    if lfp_2d.size == 0 or not channel_ids or not unit_spike_trains:
        return pd.DataFrame(columns=cols)
    arr = np.asarray(lfp_2d, dtype=np.float64)
    n_samples, n_ch = arr.shape
    ch_list = [str(c) for c in channel_ids]
    ch_to_idx = {c: i for i, c in enumerate(ch_list)}
    t0_off = float(stream_start_time_s) if np.isfinite(float(stream_start_time_s)) else 0.0
    dur_s = n_samples / float(sf) if sf > 0 else 0.0
    if dur_s <= 0.0:
        return pd.DataFrame(columns=cols)

    use_bands = dict(
        bands
        or {
            "delta_1_4": (1.0, 4.0),
            "theta_4_8": (4.0, 8.0),
            "alpha_8_12": (8.0, 12.0),
            "beta_12_30": (12.0, 30.0),
            "low_gamma_30_45": (30.0, 45.0),
        }
    )
    nyq = float(sf) / 2.0
    valid_bands = {b: (float(lo), float(hi)) for b, (lo, hi) in use_bands.items() if 0.0 < float(lo) < float(hi) < 0.95 * nyq}
    if not valid_bands:
        return pd.DataFrame(columns=cols)

    # Map channels -> region (recording-specific precedence)
    ch_reg: dict[str, str] = {}
    if regions_df is not None and not regions_df.empty and {"channel_id", "region"} <= set(regions_df.columns):
        r_all = regions_df.copy()
        if "recording_id" in r_all.columns:
            r_rec = r_all.loc[r_all["recording_id"].astype(str).str.strip() == str(recording_id)]
            r_glob = r_all.loc[r_all["recording_id"].fillna("").astype(str).str.strip() == ""]
            for src_df in (r_glob, r_rec):
                for r in src_df.itertuples(index=False):
                    reg_s = str(getattr(r, "region", "") or "").strip()
                    if reg_s:
                        ch_reg[str(getattr(r, "channel_id", "")).strip()] = reg_s
        else:
            for r in r_all.itertuples(index=False):
                reg_s = str(getattr(r, "region", "") or "").strip()
                if reg_s:
                    ch_reg[str(getattr(r, "channel_id", "")).strip()] = reg_s

    unit_ch_map: dict[str, str] = {}
    if curated_units_df is not None and not curated_units_df.empty and "unit_key" in curated_units_df.columns:
        for r in curated_units_df.itertuples(index=False):
            uk_s = str(getattr(r, "unit_key", "")).strip()
            pk_c = str(getattr(r, "peak_channel_id", "") or getattr(r, "channel_id", "") or "").strip()
            if uk_s and pk_c:
                unit_ch_map[uk_s] = pk_c

    # Precompute band-passed Hilbert phase on clean-interpolated traces (preventing masked artifact ringing!)
    n_fft = int(sp_fft.next_fast_len(n_samples))
    phase_by_band: dict[str, np.ndarray] = {}
    work_arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float64, copy=True)
    if clean_spans_by_channel is not None:
        idx_axis = np.arange(n_samples, dtype=np.float64)
        for ci, ch in enumerate(ch_list):
            c_spans = clean_spans_by_channel.get(ch)
            if c_spans is None:
                continue
            good_mask = np.zeros(n_samples, dtype=bool)
            for cs, ce in c_spans:
                i0 = max(0, int(math.floor((float(cs) - t0_off) * float(sf))))
                i1 = min(n_samples, int(math.ceil((float(ce) - t0_off) * float(sf))))
                if i1 > i0:
                    good_mask[i0:i1] = True
            good_mask &= np.isfinite(work_arr[:, ci])
            if not good_mask.all():
                if good_mask.any():
                    work_arr[~good_mask, ci] = np.interp(idx_axis[~good_mask], idx_axis[good_mask], work_arr[good_mask, ci])
                else:
                    work_arr[:, ci] = 0.0
    if not np.isfinite(work_arr).all():
        work_arr = np.where(np.isfinite(work_arr), work_arr, 0.0)
    for bname, (lo, hi) in valid_bands.items():
        sos = signal.butter(4, [max(lo, 1e-6) / nyq, min(hi, 0.99 * nyq) / nyq], btype="bandpass", output="sos")
        bp = signal.sosfiltfilt(sos, work_arr, axis=0)
        phase_by_band[bname] = np.angle(signal.hilbert(bp, N=n_fft, axis=0)[:n_samples, :]).astype(np.float32)

    trim_s = max(0.0, float(edge_trim_sec))
    rows: list[dict[str, Any]] = []
    for uk, raw_sp in unit_spike_trains.items():
        uk_s = str(uk)
        u_ch = unit_ch_map.get(uk_s, "")
        other_same_reg = (
            [c for c in ch_list if c != u_ch and ch_reg.get(c) == ch_reg[u_ch]]
            if (prefer_other_channel_in_region and u_ch in ch_reg)
            else []
        )
        if other_same_reg:
            target_ch = other_same_reg[0]
            scope = "same_region_other_channel"
            target_indices = [ch_to_idx[c] for c in other_same_reg]
        elif u_ch in ch_to_idx:
            target_ch = u_ch
            scope = "same_channel"
            target_indices = [ch_to_idx[u_ch]]
        elif u_ch in ch_reg and any(ch_reg.get(c) == ch_reg[u_ch] for c in ch_list):
            reg_u = ch_reg[u_ch]
            same_reg_chs = [c for c in ch_list if ch_reg.get(c) == reg_u]
            target_ch = same_reg_chs[0]
            scope = "same_region"
            target_indices = [ch_to_idx[c] for c in same_reg_chs]
        else:
            target_ch = ch_list[0]
            scope = "recording_fallback"
            target_indices = [0]

        # Build jointly clean trimmed spans for unit & paired LFP channel(s)
        u_spans = (
            list(unit_clean_spans_by_key.get(uk_s, [(t0_off, t0_off + dur_s)]))
            if unit_clean_spans_by_key is not None
            else [(t0_off, t0_off + dur_s)]
        )
        joint_spans = list(u_spans)
        if clean_spans_by_channel is not None:
            for ti in target_indices:
                c_sp = clean_spans_by_channel.get(ch_list[ti], [(t0_off, t0_off + dur_s)])
                joint_spans = intersect_intervals(joint_spans, c_sp)
        trimmed_spans = [(a + trim_s, b - trim_s) for a, b in joint_spans if (b - a) > 2.0 * trim_s]

        sp_times = np.sort(np.asarray(raw_sp, dtype=float))
        if sp_times.size and trimmed_spans:
            clean_sp = sp_times[mask_times_to_intervals(sp_times, trimmed_spans)]
        else:
            clean_sp = np.empty(0, dtype=float)
        sp_idx = np.round((clean_sp - t0_off) * float(sf)).astype(int)
        sp_idx = sp_idx[(sp_idx >= 0) & (sp_idx < n_samples)]
        n_clean = int(sp_idx.size)

        for bname in valid_bands:
            if n_clean < int(min_spikes):
                rows.append(
                    {
                        "recording_id": str(recording_id),
                        "unit_key": uk_s,
                        "channel_id": target_ch,
                        "lfp_pairing_scope": scope,
                        "band": bname,
                        "n_spikes_clean": n_clean,
                        "spike_field_ppc": np.nan,
                        "mean_phase_rad": np.nan,
                        "mean_phase_deg": np.nan,
                        "resultant_length": np.nan,
                    }
                )
                continue
            ph_mat = phase_by_band[bname][sp_idx, :][:, target_indices]  # (n_clean, k_ch)
            if ph_mat.shape[1] == 1:
                ph_vec = ph_mat[:, 0].astype(np.float64)
            else:
                z_ch = np.mean(np.exp(1j * ph_mat.astype(np.float64)), axis=1)
                ok_r = np.abs(z_ch) >= 1e-6
                ph_vec = np.angle(z_ch[ok_r])
            if ph_vec.size < int(min_spikes):
                ppc_v = mean_ph = mean_deg = r_len = np.nan
            else:
                ppc_v = pairwise_phase_consistency(ph_vec)
                z_mean = np.mean(np.exp(1j * ph_vec))
                r_len = float(np.abs(z_mean))
                mean_ph = float(np.angle(z_mean)) if r_len >= 1e-9 else np.nan
                mean_deg = float(wrap_deg(mean_ph)) if np.isfinite(mean_ph) else np.nan
            rows.append(
                {
                    "recording_id": str(recording_id),
                    "unit_key": uk_s,
                    "channel_id": target_ch,
                    "lfp_pairing_scope": scope,
                    "band": bname,
                    "n_spikes_clean": int(ph_vec.size),
                    "spike_field_ppc": ppc_v,
                    "mean_phase_rad": mean_ph,
                    "mean_phase_deg": mean_deg,
                    "resultant_length": r_len,
                }
            )
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
