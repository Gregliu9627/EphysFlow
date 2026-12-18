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

import functools
from itertools import combinations, groupby
import math
import re
from typing import Any, Iterable, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy import fft as sp_fft
from scipy import signal

from .qc import _boolean_runs_to_intervals

_WIRE_TOKEN_RE = re.compile(
    r"^(?P<probe>(?:imec|obx|probe|shank|bank)\d+[_.:-])?"
    r"(?P<stream>wb|wbc|fp|fpl|lfp|lf|spkc|spk|ap|ch|csc|ad)[_-]?0*(?P<num>\d+)$",
    re.IGNORECASE,
)


def _canonical_wire_token(ch_id: str) -> tuple[str, int] | None:
    """Return canonical `(probe_prefix, wire_index)` when `ch_id` uses a standard stream prefix."""
    s = str(ch_id).strip()
    if not s:
        return None
    m = _WIRE_TOKEN_RE.match(s)
    if not m:
        return None
    probe = (m.group("probe") or "").strip().lower().rstrip("_.:-")
    return (probe, int(m.group("num")))


def _is_same_physical_wire(ch_a: str, ch_b: str) -> bool:
    """True when two channel IDs map to the same physical electrode contact (e.g. `WB01` and `FP01`)."""
    a = str(ch_a).strip()
    b = str(ch_b).strip()
    if not a or not b:
        return False
    if a == b:
        return True
    ta = _canonical_wire_token(a)
    tb = _canonical_wire_token(b)
    return ta is not None and tb is not None and ta == tb


def _resolve_lfp_region_by_channel(
    channel_ids: Sequence[str],
    regions_df: pd.DataFrame | None,
    *,
    recording_id: str | None = None,
    lfp_source_domain: str = "WBC",
) -> dict[str, str]:
    """Resolve `channel_id -> region` for LFP channels respecting `lfp_source_domain` and per-recording overrides."""
    if regions_df is None or regions_df.empty or not {"channel_id", "region"} <= set(regions_df.columns):
        return {}
    ch_set = {str(c).strip() for c in channel_ids if str(c).strip()}
    if not ch_set:
        return {}
    dom = str(lfp_source_domain or "WBC").strip().upper()
    allow_wbc_fb = dom == "WBC"
    stream_order = ("WBC", "", "LFP") if allow_wbc_fb else ("", "LFP")
    rid_target = str(recording_id).strip() if recording_id is not None else ""

    df = regions_df.copy()
    if "stream_id" in df.columns:
        df["_s"] = df["stream_id"].astype(object).where(df["stream_id"].notna(), "").astype(str).str.strip().str.upper()
    else:
        df["_s"] = ""
    if "recording_id" in df.columns:
        df["_r"] = df["recording_id"].astype(object).where(df["recording_id"].notna(), "").astype(str).str.strip()
    else:
        df["_r"] = ""

    per_rec: dict[str, str] = {}
    glob: dict[str, str] = {}
    for s_pref in stream_order:
        sub = df.loc[df["_s"] == s_pref]
        for row in sub.itertuples(index=False):
            cid = str(getattr(row, "channel_id", "")).strip()
            reg = str(getattr(row, "region", "")).strip()
            r_val = str(getattr(row, "_r", "")).strip()
            if not cid or not reg or cid not in ch_set:
                continue
            if not r_val:
                glob[cid] = reg
            elif rid_target and r_val == rid_target:
                per_rec[cid] = reg
    out = dict(glob)
    out.update(per_rec)
    return out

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
    x = np.asarray(sig1d, dtype=float)
    if not (lo_c < hi_c) or x.size == 0:
        return np.zeros_like(x, dtype=float)
    if np.all(np.isfinite(x)):
        x = x - float(np.mean(x))
        if float(np.ptp(x)) <= 1e-12:
            return np.zeros_like(x, dtype=float)
    sos = signal.butter(order, [lo_c / nyq, hi_c / nyq], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, x)


def _plan_lfp_spatial_rereference(
    channel_ids: Sequence[str],
    *,
    mode: str = "none",
    geometry_df: pd.DataFrame | None = None,
    recording_id: str | None = None,
    regions_df: pd.DataFrame | None = None,
    lfp_source_domain: str = "WBC",
    allow_cross_region_reference: bool = False,
) -> tuple[list[list[int]], list[str], dict[str, list[str]], dict[str, tuple[float, float]], bool]:
    """Build canonical shank/column/region tracks, output channel names, and constituent maps for LFP re-referencing.

    Shared by BOTH `apply_lfp_rereference` and `compute_causal_event_pre_onset_phases_from_recording` so
    bipolar, 1D-Laplacian, CAR, and CMR constituent masks always match the actual re-referenced traces bit-for-bit.
    When multi-region metadata (`regions_df`) is provided and `allow_cross_region_reference=False`, spatial
    re-referencing is strictly isolated per brain region so S1/SC (or any dual-area implant) never inject
    one region's LFP into another region!
    """
    ch_list = [str(c) for c in channel_ids]
    n_ch = len(ch_list)
    m = str(mode or "none").strip().lower()

    reg_map: dict[str, str] = {}
    distinct_regs: list[str] = []
    if m != "none" and not bool(allow_cross_region_reference) and regions_df is not None:
        reg_map = _resolve_lfp_region_by_channel(
            ch_list,
            regions_df,
            recording_id=recording_id,
            lfp_source_domain=lfp_source_domain,
        )
        if reg_map:
            unmapped = [c for c in ch_list if c not in reg_map]
            if unmapped:
                raise ValueError(
                    f"Partial Regions mapping for LFP re-referencing (mode={m!r}, recording_id={recording_id!r}): "
                    f"unmapped LFP channel(s) {unmapped[:8]}. Map all usable LFP channels in Regions or explicitly "
                    "set allow_cross_region_reference=true."
                )
            distinct_regs = list(dict.fromkeys(reg_map[c] for c in ch_list))

    if m == "none" or n_ch < 2:
        return [list(range(n_ch))], list(ch_list), {ch: [ch] for ch in ch_list}, {}, False

    if m in {"car", "cmr"}:
        if len(distinct_regs) > 1:
            reg_groups: list[list[int]] = []
            const_map_reg: dict[str, list[str]] = {}
            for r_name in distinct_regs:
                idxs_r = [i for i, c in enumerate(ch_list) if reg_map[c] == r_name]
                if len(idxs_r) < 2:
                    raise ValueError(
                        f"Region-scoped LFP {m.upper()} requires >= 2 usable LFP channels in region {r_name!r} "
                        f"(found {len(idxs_r)}: {[ch_list[i] for i in idxs_r]}). Use mode='none' or explicitly "
                        "set allow_cross_region_reference=true."
                    )
                reg_groups.append(idxs_r)
                chs_r = [ch_list[i] for i in idxs_r]
                for c in chs_r:
                    const_map_reg[c] = list(chs_r)
            return reg_groups, list(ch_list), const_map_reg, {}, False
        const_map = {ch: list(ch_list) for ch in ch_list}
        return [list(range(n_ch))], list(ch_list), const_map, {}, False

    shank_groups: list[list[int]] = [list(range(n_ch))]
    g_map: dict[str, tuple[float, float]] = {}
    has_full_geom = False
    if geometry_df is not None and not geometry_df.empty and {"channel_id", "y_um"} <= set(geometry_df.columns):
        has_shank_col = "shank_id" in geometry_df.columns
        shank_raw_map: dict[str, str] = {}
        if "recording_id" in geometry_df.columns:
            g_rid_s = geometry_df["recording_id"].astype(object).where(geometry_df["recording_id"].notna(), "").astype(str).str.strip()
            g_glob = geometry_df.loc[g_rid_s == ""]
            if recording_id is not None and str(recording_id).strip():
                g_rec = geometry_df.loc[g_rid_s == str(recording_id).strip()]
                g_srcs: tuple[pd.DataFrame, ...] = (g_glob, g_rec)
            else:
                g_non_glob = geometry_df.loc[g_rid_s != ""]
                g_srcs = (g_non_glob, g_glob) if not g_glob.empty else (geometry_df,)
        else:
            g_srcs = (geometry_df,)
        for g_src in g_srcs:
            for r in g_src.itertuples(index=False):
                cid = str(getattr(r, "channel_id", "")).strip()
                y_v = float(getattr(r, "y_um", 0.0))
                x_v = float(getattr(r, "x_um", 0.0)) if hasattr(r, "x_um") else 0.0
                if cid and np.isfinite(y_v) and np.isfinite(x_v):
                    g_map[cid] = (x_v, y_v)
                    if has_shank_col:
                        s_raw = getattr(r, "shank_id", "")
                        s_str = "" if (s_raw is None or (isinstance(s_raw, float) and np.isnan(s_raw))) else str(s_raw).strip()
                        if s_str:
                            shank_raw_map[cid] = s_str
        if all(c in g_map for c in ch_list):
            has_full_geom = True
            if has_shank_col and all(c in shank_raw_map for c in ch_list):
                by_shank: dict[str, list[int]] = {}
                for idx, cid in enumerate(ch_list):
                    by_shank.setdefault(shank_raw_map[cid], []).append(idx)
                raw_shanks = [
                    sorted(idxs, key=lambda i: (g_map[ch_list[i]][1], g_map[ch_list[i]][0], i))
                    for _, idxs in sorted(by_shank.items(), key=lambda kv: (min(g_map[ch_list[i]][0] for i in kv[1]), kv[0]))
                ]
            else:
                x_sorted = sorted(range(n_ch), key=lambda i: (g_map[ch_list[i]][0], g_map[ch_list[i]][1], i))
                clusters: list[list[int]] = []
                for idx in x_sorted:
                    x_cur = g_map[ch_list[idx]][0]
                    if not clusters or (x_cur - g_map[ch_list[clusters[-1][-1]]][0]) > 100.0:
                        clusters.append([idx])
                    else:
                        clusters[-1].append(idx)
                raw_shanks = [
                    sorted(grp, key=lambda i: (g_map[ch_list[i]][1], g_map[ch_list[i]][0], i))
                    for grp in clusters
                ]

            shank_groups = []
            for grp in raw_shanks:
                by_x: dict[float, list[int]] = {}
                for idx in grp:
                    x_q = round(g_map[ch_list[idx]][0], 1)
                    by_x.setdefault(x_q, []).append(idx)
                y_vals = [round(g_map[ch_list[idx]][1], 3) for idx in grp]
                has_dup_y = len(set(y_vals)) < len(grp)
                multi_col = len(by_x) >= 2 and (has_dup_y or all(len(v) >= 2 for v in by_x.values()))
                if multi_col:
                    for x_q in sorted(by_x.keys()):
                        col_idxs = sorted(by_x[x_q], key=lambda i: (g_map[ch_list[i]][1], i))
                        shank_groups.append(col_idxs)
                else:
                    shank_groups.append(grp)

    if len(distinct_regs) > 1:
        split_groups: list[list[int]] = []
        for grp in shank_groups:
            if has_full_geom:
                for _, run_it in groupby(grp, key=lambda i: reg_map[ch_list[i]]):
                    split_groups.append(list(run_it))
            else:
                by_reg_grp: dict[str, list[int]] = {}
                for idx in grp:
                    by_reg_grp.setdefault(reg_map[ch_list[idx]], []).append(idx)
                for r_idxs in by_reg_grp.values():
                    split_groups.append(r_idxs)
        shank_groups = split_groups

    if m == "bipolar_adjacent":
        out_names: list[str] = []
        const_map: dict[str, list[str]] = {}
        pair_tracks: list[list[int]] = []
        for grp in shank_groups:
            if len(grp) < 2:
                continue
            max_dy_allowed = float("inf")
            if has_full_geom and len(grp) >= 4:
                dys = [abs(g_map[ch_list[grp[k + 1]]][1] - g_map[ch_list[grp[k]]][1]) for k in range(len(grp) - 1)]
                pos_dys = [d for d in dys if d > 1e-9]
                if pos_dys:
                    med_dy = float(np.median(pos_dys))
                    if med_dy > 0.0:
                        max_dy_allowed = 5.0 * med_dy
            for k in range(len(grp) - 1):
                i0, i1 = grp[k], grp[k + 1]
                if has_full_geom and abs(g_map[ch_list[i1]][1] - g_map[ch_list[i0]][1]) > max_dy_allowed:
                    continue
                nm = f"{ch_list[i0]}-{ch_list[i1]}"
                out_names.append(nm)
                const_map[nm] = [ch_list[i0], ch_list[i1]]
                pair_tracks.append([i0, i1])
        return pair_tracks, out_names, const_map, g_map, has_full_geom

    const_map_lap: dict[str, list[str]] = {}
    for grp in shank_groups:
        if len(grp) == 1:
            const_map_lap[ch_list[grp[0]]] = [ch_list[grp[0]]]
            continue
        for pos, idx in enumerate(grp):
            if pos == 0:
                const_map_lap[ch_list[idx]] = [ch_list[idx], ch_list[grp[1]]]
            elif pos == len(grp) - 1:
                const_map_lap[ch_list[idx]] = [ch_list[idx], ch_list[grp[-2]]]
            else:
                const_map_lap[ch_list[idx]] = [ch_list[grp[pos - 1]], ch_list[idx], ch_list[grp[pos + 1]]]
    return shank_groups, list(ch_list), const_map_lap, g_map, has_full_geom


def apply_lfp_rereference(
    lfp_2d: np.ndarray,
    channel_ids: Sequence[str],
    *,
    mode: str = "none",
    geometry_df: pd.DataFrame | None = None,
    lfp_input_reference: str = "hardware_native",
    recording_id: str | None = None,
    regions_df: pd.DataFrame | None = None,
    lfp_source_domain: str = "WBC",
    allow_cross_region_reference: bool = False,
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

    tracks, out_names, _, g_map, has_full_geom = _plan_lfp_spatial_rereference(
        ch_list,
        mode=m,
        geometry_df=geometry_df,
        recording_id=recording_id,
        regions_df=regions_df,
        lfp_source_domain=lfp_source_domain,
        allow_cross_region_reference=allow_cross_region_reference,
    )

    if m == "car":
        out = np.empty_like(arr, dtype=np.float32)
        for grp in tracks:
            sub = arr[:, grp]
            tot = np.nansum(sub, axis=1, dtype=np.float64)
            cnt = np.sum(np.isfinite(sub), axis=1)
            denom = np.maximum(cnt - 1, 1)
            for loc_i, orig_ci in enumerate(grp):
                col = sub[:, loc_i]
                fin_c = np.isfinite(col)
                ref_c = np.where(cnt > 1, (tot - np.where(fin_c, col, 0.0)) / denom, 0.0)
                out[:, orig_ci] = np.where(fin_c, col - ref_c.astype(np.float32), np.nan)
        return out, ch_list, {
            "rereference_mode": m,
            "lfp_input_reference": in_ref,
            "volume_conduction_risk": "mitigated",
            "n_channels_out": n_ch,
            "n_reference_groups": len(tracks),
            "region_scoped_rereference": bool(len(tracks) > 1),
        }

    if m == "cmr":
        from .reference import _leave_one_out_group_median

        work = arr.astype(np.float32, copy=False)
        out = np.empty_like(work, dtype=np.float32)
        for grp in tracks:
            g_arr = np.asarray(grp, dtype=np.intp)
            t_blk = max(1024, 8_000_000 // max(1, int(g_arr.size)))
            for t0_b in range(0, work.shape[0], t_blk):
                t1_b = min(work.shape[0], t0_b + t_blk)
                blk = work[t0_b:t1_b, g_arr]
                ref_b = _leave_one_out_group_median(blk)
                ref_safe_b = np.where(np.isfinite(ref_b), ref_b, np.float32(0.0))
                out[t0_b:t1_b, g_arr] = np.where(np.isfinite(blk), blk - ref_safe_b, np.nan)
        return out, ch_list, {
            "rereference_mode": m,
            "lfp_input_reference": in_ref,
            "volume_conduction_risk": "mitigated",
            "n_channels_out": n_ch,
            "n_reference_groups": len(tracks),
            "region_scoped_rereference": bool(len(tracks) > 1),
        }

    if m == "bipolar_adjacent":
        out_cols = [(arr[:, pair[0]] - arr[:, pair[1]]).astype(np.float32) for pair in tracks]
        out_arr = np.column_stack(out_cols) if out_cols else np.empty((arr.shape[0], 0), dtype=np.float32)
        return out_arr, out_names, {
            "rereference_mode": m,
            "lfp_input_reference": in_ref,
            "volume_conduction_risk": "mitigated",
            "n_channels_out": len(out_names),
        }

    out = np.empty_like(arr, dtype=np.float32)
    for grp in tracks:
        if len(grp) == 1:
            out[:, grp[0]] = arr[:, grp[0]]
            continue
        for pos, idx in enumerate(grp):
            if pos == 0:
                out[:, idx] = arr[:, idx] - arr[:, grp[1]]
            elif pos == len(grp) - 1:
                out[:, idx] = arr[:, idx] - arr[:, grp[-2]]
            else:
                prev_idx = grp[pos - 1]
                next_idx = grp[pos + 1]
                if has_full_geom:
                    x_p, y_p = g_map[ch_list[prev_idx]]
                    x_c, y_c = g_map[ch_list[idx]]
                    x_n, y_n = g_map[ch_list[next_idx]]
                    h_minus = abs(y_c - y_p)
                    h_plus = abs(y_n - y_c)
                    if h_minus <= 1e-9 or h_plus <= 1e-9:
                        h_minus = math.hypot(x_c - x_p, y_c - y_p)
                        h_plus = math.hypot(x_n - x_c, y_n - y_c)
                    h_sum = h_minus + h_plus
                    if h_sum > 1e-9:
                        w_prev = np.float32(h_plus / h_sum)
                        w_next = np.float32(h_minus / h_sum)
                    else:
                        w_prev = np.float32(0.5)
                        w_next = np.float32(0.5)
                else:
                    w_prev = np.float32(0.5)
                    w_next = np.float32(0.5)
                out[:, idx] = arr[:, idx] - (w_prev * arr[:, prev_idx] + w_next * arr[:, next_idx])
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
    exposure: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Duration-weighted DPSS multitaper PSD strictly inside contiguous clean spans."""
    nwin = max(64, int(round(float(window_sec) * sf)))
    nstep = max(1, int(round(float(step_sec) * sf)))
    n_samples = len(sig1d)
    tapers = signal.windows.dpss(nwin, NW=float(nw), Kmax=max(1, int(ktap)))
    freqs = np.fft.rfftfreq(nwin, d=1.0 / sf)
    psd_sum = np.zeros(freqs.size, dtype=np.float64)
    n_wins = 0
    used_samples = 0
    for s, e in clean_spans:
        i0 = max(0, int(round(s * sf)))
        i1 = min(n_samples, int(round(e * sf)))
        if (i1 - i0) < nwin:
            continue
        seg = np.asarray(sig1d[i0:i1], dtype=np.float64)
        if not np.all(np.isfinite(seg)):
            continue
        used_samples += seg.size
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
    if exposure is not None:
        exposure.update(psd_span_duration_s=used_samples / sf, n_psd_windows=n_wins)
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
    exposure: dict[str, Any] | None = None,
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
            exposure=exposure,
        )
        if f_mt.size:
            return f_mt, p_mt, "multitaper"
    nperseg = max(64, int(round(float(nperseg_sec) * sf)))
    n_samples = len(sig1d)
    freqs_ref: np.ndarray | None = None
    weighted_sum: np.ndarray | None = None
    total_weight = 0.0
    n_windows = 0
    for s, e in clean_spans:
        i0 = max(0, int(round(s * sf)))
        i1 = min(n_samples, int(round(e * sf)))
        if (i1 - i0) < nperseg:
            continue
        seg = np.asarray(sig1d[i0:i1], dtype=float)
        if not np.all(np.isfinite(seg)):
            continue
        f, pxx = signal.welch(seg, fs=sf, nperseg=nperseg, noverlap=nperseg // 2)
        n_windows += 1 + (seg.size - nperseg) // (nperseg - nperseg // 2)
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
    if exposure is not None:
        exposure.update(psd_span_duration_s=total_weight / sf, n_psd_windows=n_windows)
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
    sampling_rate_hz: float | None = None,
) -> list[dict[str, Any]]:
    """Integrate `[lo, hi]` bands over the piecewise-linear PSD + unit-invariant `band_power_fraction`.

    Each band is integrated exactly between its edges (interpolating the PSD at `lo`/`hi`),
    so adjacent bands are additive: power([4, 8]) + power([8, 12]) == power([4, 12]).
    Bands or total-power ranges extending beyond the measurable spectrum (e.g., Nyquist)
    are explicitly marked `band_fully_covered=False` / `total_range_fully_covered=False`
    and emit `NaN` rather than silently clipping and misreporting a partial range.
    For odd FFT lengths the final bin is below Nyquist. Pass the sample rate to
    distinguish them. Spectrum-only calls retain the historical upper-bin estimate.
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
                "nyquist_hz": f_max if sampling_rate_hz is None else float(sampling_rate_hz) / 2.0,
                "spectrum_max_hz": f_max,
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
    sampling_rate_hz: float | None = None,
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
            "nyquist_hz": f_max if sampling_rate_hz is None else float(sampling_rate_hz) / 2.0,
            "spectrum_max_hz": f_max,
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
        "nyquist_hz": f_max if sampling_rate_hz is None else float(sampling_rate_hz) / 2.0,
        "spectrum_max_hz": f_max,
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


def pairwise_coupling_by_band_multi_span(
    lfp_segments: Sequence[np.ndarray],
    sf: float,
    channel_names: Sequence[str],
    bands: Mapping[str, tuple[float, float]],
    *,
    nperseg_sec: float = 2.0,
    edge_trim_sec: float = 2.0,
    volume_conduction_risk: str = "unspecified",
    pair_indices: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Pooled multi-span vectorized O(C) coherence, |Im(coherency)|, debiased WPLI, PLV, PPC, AEC & Hipp oAEC.

    Computes STFT segments and edge-trimmed analytic signals independently inside each clean contiguous span
    (zero cross-gap leakage), then POOLS segments/phasors across all clean spans before computing coupling
    magnitudes — eliminating the O(1/K_s) short-span positive bias on fragmented recordings!
    """
    segs = [np.asarray(s, dtype=np.float32) for s in lfp_segments if s is not None and np.asarray(s).ndim == 2 and np.asarray(s).shape[0] > 0]
    if not segs:
        return []
    n_ch = int(segs[0].shape[1])
    if n_ch < 2 or any(int(s.shape[1]) != n_ch for s in segs):
        return []
    max_len = max(int(s.shape[0]) for s in segs)
    nperseg = min(max_len, max(64, int(round(nperseg_sec * sf))))
    noverlap = nperseg // 2
    trim = int(round(float(edge_trim_sec) * sf))
    if nperseg < 16:
        return []

    win = signal.windows.hann(nperseg, sym=False).astype(np.float64)
    stft_parts: list[np.ndarray] = []
    f_ref: np.ndarray | None = None
    sel_union: np.ndarray | None = None
    covered_bands: list[tuple[str, float, float, np.ndarray]] = []
    segs_ct: list[np.ndarray] = []
    for seg in segs:
        if not np.all(np.isfinite(seg)):
            continue
        seg_ct32 = np.ascontiguousarray(seg.T, dtype=np.float32)
        segs_ct.append(seg_ct32)
        if seg.shape[0] < nperseg:
            continue
        f_s, _, Zxx = signal.stft(
            seg_ct32.astype(np.float64, copy=False),
            fs=sf,
            window=win,
            nperseg=nperseg,
            noverlap=noverlap,
            detrend="constant",
            boundary=None,
            padded=False,
            axis=-1,
        )
        if Zxx.shape[2] >= 1:
            if f_ref is None:
                f_min_c = float(f_s[0]) if f_s.size else np.nan
                f_max_c = float(f_s[-1]) if f_s.size else np.nan
                f_tol_c = 1.0e-9 * max(1.0, abs(f_max_c)) if np.isfinite(f_max_c) else 0.0
                sel_u = np.zeros(f_s.shape, dtype=bool)
                raw_cov: list[tuple[str, float, float]] = []
                for band, (lo, hi) in bands.items():
                    if not (f_s.size >= 2 and float(lo) >= f_min_c - f_tol_c and float(hi) <= f_max_c + f_tol_c):
                        continue
                    sel_b = (f_s >= float(lo)) & (f_s < float(hi))
                    if sel_b.any():
                        sel_u |= sel_b
                        raw_cov.append((str(band), float(lo), float(hi)))
                if not raw_cov or not sel_u.any():
                    return []
                sel_union = sel_u
                f_ref = f_s[sel_union]
                covered_bands = [
                    (b_nm, lo_b, hi_b, (f_ref >= lo_b) & (f_ref < hi_b))
                    for b_nm, lo_b, hi_b in raw_cov
                ]
            stft_parts.append(np.transpose(Zxx[:, sel_union, :], (1, 2, 0)).astype(np.complex64, copy=False))
    if not stft_parts or f_ref is None or not covered_bands:
        return []
    S = np.concatenate(stft_parts, axis=1)
    del stft_parts
    f = f_ref
    n_segs_eff = int(S.shape[1])
    has_valid_coherence = n_segs_eff >= 2

    P_auto = np.mean(
        S.real.astype(np.float64) ** 2 + S.imag.astype(np.float64) ** 2,
        axis=1,
    )

    nyq = sf / 2.0
    nyq_ok = {b: (0.0 < float(lo) < float(hi) < 0.95 * nyq) for b, (lo, hi) in bands.items()}

    if pair_indices is not None:
        ii_arr = np.asarray(pair_indices[0], dtype=np.intp)
        jj_arr = np.asarray(pair_indices[1], dtype=np.intp)
    else:
        ii_arr, jj_arr = np.triu_indices(n_ch, k=1)
    n_pairs = int(ii_arr.size)
    if n_pairs == 0:
        return []
    use_sparse_pair_ppc = bool(pair_indices is not None and n_pairs < max(1, (n_ch * (n_ch - 1)) // 4))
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
        S_b = S[sel, :, :]
        Pa_b = P_auto[sel, :]
        coh_v = np.empty(n_pairs, dtype=np.float64)
        icoh_v = np.empty(n_pairs, dtype=np.float64)
        wpli_v = np.empty(n_pairs, dtype=np.float64)
        blk = max(1, min(1024, 4_000_000 // max(1, int(S_b.shape[0]) * n_segs_eff)))
        for p0 in range(0, n_pairs, blk):
            p1 = min(n_pairs, p0 + blk)
            bi = ii_arr[p0:p1]
            bj = jj_arr[p0:p1]
            cxy_seg = S_b[:, :, bi] * np.conj(S_b[:, :, bj])
            pxy = np.mean(cxy_seg, axis=1, dtype=np.complex128)
            valid_pair_pow = (Pa_b[:, bi] > 1e-30) & (Pa_b[:, bj] > 1e-30)
            denom = np.sqrt(np.where(valid_pair_pow, Pa_b[:, bi] * Pa_b[:, bj], 1.0))
            cohy = np.where(valid_pair_pow, pxy / denom, np.nan + 0j)
            coh_bins = np.where(valid_pair_pow, np.clip(np.abs(cohy) ** 2, 0.0, 1.0), np.nan)
            icoh_bins = np.where(valid_pair_pow, np.clip(np.abs(np.imag(cohy)), 0.0, 1.0), np.nan)
            has_fin_c = np.any(valid_pair_pow, axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                coh_v[p0:p1] = np.where(has_fin_c, np.nanmean(coh_bins, axis=0), np.nan)
                icoh_v[p0:p1] = np.where(has_fin_c, np.nanmean(icoh_bins, axis=0), np.nan)
            im_seg = np.imag(cxy_seg).astype(np.float64, copy=False)
            sum_mag = np.sum(np.abs(cxy_seg).astype(np.float64, copy=False), axis=1)
            sum_im = np.sum(im_seg, axis=1)
            sum_abs = np.sum(np.abs(im_seg), axis=1)
            sum_sq = np.sum(im_seg ** 2, axis=1)
            w_num = (sum_im ** 2) - sum_sq
            w_den = (sum_abs ** 2) - sum_sq
            peak_mag = np.max(sum_mag, axis=0, keepdims=True)
            valid_pow = valid_pair_pow & (sum_mag > 1e-15) & (sum_mag >= 1e-6 * peak_mag)
            sum_mag_ref = np.maximum(sum_mag, 1e-4 * peak_mag)
            rel_w_floor = np.maximum(1e-30, (64.0 * eps32 * sum_mag_ref) ** 2)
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
    del S, P_auto

    trim_segs_ct = [s_ct for s_ct in segs_ct if s_ct.shape[1] > 2 * trim + 32]
    ppc_win_n = max(16, int(round(1.0 * sf)))
    env_stride = max(1, int(round(sf / 100.0)))
    ch_blk_hilb = 32

    plv_by_band: dict[str, np.ndarray] = {}
    aec_by_band: dict[str, np.ndarray] = {}
    ppc_by_band: dict[str, np.ndarray] = {}
    oaec_by_band: dict[str, np.ndarray] = {}
    for band, lo, hi, _ in covered_bands:
        if not (trim_segs_ct and nyq_ok[band]):
            plv_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            aec_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            ppc_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            oaec_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            continue
        sos = signal.butter(4, [max(lo, 1e-6) / nyq, min(hi, nyq * 0.99) / nyq], btype="bandpass", output="sos")
        z_parts: list[np.ndarray] = []
        plv_gram = np.zeros((n_ch, n_ch), dtype=np.complex128)
        aec_shift: np.ndarray | None = None
        aec_sum = np.zeros(n_ch, dtype=np.float64)
        aec_sum_sq = np.zeros(n_ch, dtype=np.float64)
        aec_gram = np.zeros((n_ch, n_ch), dtype=np.float64)
        n_trim_tot = 0
        ppc_unit_sum = np.zeros((n_ch, n_ch), dtype=np.complex128) if not use_sparse_pair_ppc else None
        ppc_pair_unit_sum = np.zeros(n_pairs, dtype=np.complex128) if use_sparse_pair_ppc else None
        n_ppc_wins_total = 0
        t_blk_wins = max(1, 65536 // max(1, ppc_win_n))
        t_blk = t_blk_wins * ppc_win_n
        inv_ppc_w = 1.0 / float(ppc_win_n)
        for s_ct in trim_segs_ct:
            n_s = int(s_ct.shape[1])
            n_fft = int(sp_fft.next_fast_len(n_s))
            sl = slice(trim, n_s - trim) if trim > 0 else slice(None)
            n_t_s = int(n_s - 2 * trim) if trim > 0 else n_s
            ana_s = np.empty((n_t_s, n_ch), dtype=np.complex64)
            for c0 in range(0, n_ch, ch_blk_hilb):
                c1 = min(n_ch, c0 + ch_blk_hilb)
                seg_b = s_ct[c0:c1, :].astype(np.float64, copy=True)
                seg_b -= np.mean(seg_b, axis=-1, keepdims=True)
                flat_seg_m = np.ptp(seg_b, axis=-1) <= 1e-12
                if bool(np.any(flat_seg_m)):
                    seg_b[flat_seg_m, :] = 0.0
                bp_ct = signal.sosfiltfilt(sos, seg_b, axis=-1)
                del seg_b
                F_r = sp_fft.rfft(bp_ct.astype(np.float32, copy=False), n=n_fft, axis=-1)
                del bp_ct
                H_c = np.zeros((c1 - c0, n_fft), dtype=np.complex64)
                H_c[:, 0] = F_r[:, 0]
                if n_fft % 2 == 0:
                    H_c[:, 1 : n_fft // 2] = 2.0 * F_r[:, 1 : n_fft // 2]
                    H_c[:, n_fft // 2] = F_r[:, n_fft // 2]
                else:
                    H_c[:, 1 : (n_fft + 1) // 2] = 2.0 * F_r[:, 1 : (n_fft + 1) // 2]
                del F_r
                ana_ct = sp_fft.ifft(H_c, axis=-1)[:, :n_s][:, sl]
                del H_c
                ana_s[:, c0:c1] = ana_ct.T.astype(np.complex64, copy=False)
                del ana_ct
            z_parts.append(ana_s[::env_stride, :].copy())

            # Stream in PPC-window-aligned 64-bit blocks: eliminates float32/complex64 BLAS mantissa
            # saturation & catastrophic cancellation on 1–2h spans AND avoids holding full-span amp/u/PPC tensors!
            for t0 in range(0, n_t_s, t_blk):
                t1 = min(n_t_s, t0 + t_blk)
                ana_b = ana_s[t0:t1, :].astype(np.complex128)
                amp_b = np.abs(ana_b)
                u_b = np.divide(ana_b, np.maximum(amp_b, 1e-12))
                del ana_b
                if aec_shift is None:
                    aec_shift = np.mean(amp_b, axis=0, keepdims=True)
                da_b = amp_b - aec_shift
                del amp_b
                plv_gram += u_b.conj().T @ u_b
                aec_sum += np.sum(da_b, axis=0)
                aec_sum_sq += np.sum(da_b * da_b, axis=0)
                aec_gram += da_b.T @ da_b
                del da_b
                nw_b = (t1 - t0) // ppc_win_n
                if nw_b >= 1:
                    U_w = u_b[: nw_b * ppc_win_n, :].reshape(nw_b, ppc_win_n, n_ch)
                    if use_sparse_pair_ppc and ppc_pair_unit_sum is not None:
                        p_blk = 2048
                        for p0_k in range(0, n_pairs, p_blk):
                            p1_k = min(n_pairs, p0_k + p_blk)
                            bi_k = ii_arr[p0_k:p1_k]
                            bj_k = jj_arr[p0_k:p1_k]
                            m_p = np.mean(U_w[:, :, bi_k] * np.conj(U_w[:, :, bj_k]), axis=1)
                            ppc_pair_unit_sum[p0_k:p1_k] += np.sum(
                                m_p / np.maximum(np.abs(m_p), 1e-12), axis=0
                            )
                    elif ppc_unit_sum is not None:
                        m_all = np.matmul(U_w.transpose(0, 2, 1), U_w.conj()) * inv_ppc_w
                        ppc_unit_sum += np.sum(m_all / np.maximum(np.abs(m_all), 1e-12), axis=0)
                        del m_all
                    n_ppc_wins_total += nw_b
                    del U_w
                del u_b
            n_trim_tot += n_t_s
            del ana_s
        Z_ds = np.vstack(z_parts)
        del z_parts

        E_ds = np.abs(Z_ds).astype(np.float32, copy=False)
        E_ds_rms = np.sqrt(np.mean(E_ds.astype(np.float64) ** 2, axis=0))
        valid_sig_pair = (E_ds_rms[ii_arr] > 1e-12) & (E_ds_rms[jj_arr] > 1e-12)

        plv_m = np.clip(np.abs(plv_gram / float(n_trim_tot)), 0.0, 1.0)
        plv_by_band[band] = np.where(valid_sig_pair, plv_m[ii_arr, jj_arr], np.nan)

        inv_n = 1.0 / float(n_trim_tot)
        e_mean = aec_sum * inv_n
        e_var = np.maximum(aec_sum_sq * inv_n - e_mean ** 2, 0.0)
        e_std = np.sqrt(e_var)
        valid_e = e_std > 1e-12
        cov_m = aec_gram * inv_n - np.outer(e_mean, e_mean)
        denom_aec = np.outer(np.where(valid_e, e_std, 1.0), np.where(valid_e, e_std, 1.0))
        aec_m = np.where(np.outer(valid_e, valid_e), np.clip(cov_m / denom_aec, -1.0, 1.0), np.nan)
        aec_by_band[band] = aec_m[ii_arr, jj_arr]

        ppc_v = np.full(n_pairs, np.nan, dtype=np.float64)
        if n_ppc_wins_total >= 2:
            if use_sparse_pair_ppc and ppc_pair_unit_sum is not None:
                r2_vec = np.abs(ppc_pair_unit_sum) ** 2
                ppc_v = (r2_vec - float(n_ppc_wins_total)) / float(n_ppc_wins_total * (n_ppc_wins_total - 1))
            elif ppc_unit_sum is not None:
                r2_mat = np.abs(ppc_unit_sum) ** 2
                ppc_mat = (r2_mat - float(n_ppc_wins_total)) / float(n_ppc_wins_total * (n_ppc_wins_total - 1))
                ppc_v = ppc_mat[ii_arr, jj_arr]
            ppc_v = np.where(valid_sig_pair, ppc_v, np.nan)

        U_ds = np.divide(Z_ds, np.maximum(E_ds, 1e-12), dtype=np.complex64)
        Zr = np.ascontiguousarray(Z_ds.real, dtype=np.float32)
        Zi = np.ascontiguousarray(Z_ds.imag, dtype=np.float32)
        Ur = np.ascontiguousarray(U_ds.real, dtype=np.float32)
        Ui = np.ascontiguousarray(U_ds.imag, dtype=np.float32)
        del Z_ds, U_ds
        E_ds_c = E_ds - np.mean(E_ds, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        E_ds_sd = np.sqrt(np.mean(E_ds_c ** 2, axis=0, dtype=np.float64))

        oaec_v = np.full(n_pairs, np.nan, dtype=np.float64)
        blk = max(1, min(2048, 8_000_000 // max(1, int(E_ds.shape[0]))))
        for p0 in range(0, n_pairs, blk):
            p1 = min(n_pairs, p0 + blk)
            bi = ii_arr[p0:p1]
            bj = jj_arr[p0:p1]
            valid_env = (E_ds_sd[bi] > 1e-12) & (E_ds_sd[bj] > 1e-12)
            rel_floor_y = np.maximum(1e-12, 64.0 * eps32 * np.maximum(E_ds_sd[bj], E_ds_rms[bj]))
            rel_floor_x = np.maximum(1e-12, 64.0 * eps32 * np.maximum(E_ds_sd[bi], E_ds_rms[bi]))

            y_orth_i = np.abs(Zi[:, bj] * Ur[:, bi] - Zr[:, bj] * Ui[:, bi])
            yi_c = y_orth_i - np.mean(y_orth_i, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            del y_orth_i
            yi_sd = np.sqrt(np.mean(yi_c ** 2, axis=0, dtype=np.float64))
            cov_1 = np.mean(E_ds_c[:, bi] * yi_c, axis=0, dtype=np.float64)
            del yi_c
            with np.errstate(divide="ignore", invalid="ignore"):
                c1 = np.where(
                    ~valid_env,
                    np.nan,
                    np.where(
                        yi_sd > rel_floor_y,
                        cov_1 / np.where(yi_sd > rel_floor_y, E_ds_sd[bi] * yi_sd, 1.0),
                        0.0,
                    ),
                )

            x_orth_j = np.abs(Zi[:, bi] * Ur[:, bj] - Zr[:, bi] * Ui[:, bj])
            xj_c = x_orth_j - np.mean(x_orth_j, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            del x_orth_j
            xj_sd = np.sqrt(np.mean(xj_c ** 2, axis=0, dtype=np.float64))
            cov_2 = np.mean(E_ds_c[:, bj] * xj_c, axis=0, dtype=np.float64)
            del xj_c
            with np.errstate(divide="ignore", invalid="ignore"):
                c2 = np.where(
                    ~valid_env,
                    np.nan,
                    np.where(
                        xj_sd > rel_floor_x,
                        cov_2 / np.where(xj_sd > rel_floor_x, E_ds_sd[bj] * xj_sd, 1.0),
                        0.0,
                    ),
                )
            oaec_v[p0:p1] = np.where(valid_env, np.clip(0.5 * (c1 + c2), -1.0, 1.0), np.nan)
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
            rows.append(
                {
                    "channel_i": cname_i,
                    "channel_j": cname_j,
                    "band": band,
                    "n_welch_segments": int(n_segs_eff),
                    "coherence": float(coh_by_band[band][p_idx]),
                    "imaginary_coherence": float(icoh_by_band[band][p_idx]),
                    "wpli_debiased": float(wpli_by_band[band][p_idx]),
                    "plv": float(plv_by_band[band][p_idx]),
                    "ppc": float(ppc_by_band[band][p_idx]),
                    "amplitude_envelope_correlation": float(aec_by_band[band][p_idx]),
                    "orth_amplitude_envelope_correlation": float(oaec_by_band[band][p_idx]),
                    "volume_conduction_risk": str(volume_conduction_risk),
                }
            )
    return rows


def _pairwise_coupling_by_band_per_channel_spans(
    lfp_2d: np.ndarray,
    sf: float,
    channel_names: Sequence[str],
    clean_spans_list: Sequence[Sequence[tuple[float, float]]],
    bands: Mapping[str, tuple[float, float]],
    *,
    nperseg_sec: float = 2.0,
    edge_trim_sec: float = 2.0,
    volume_conduction_risk: str = "unspecified",
) -> list[dict[str, Any]]:
    """O(C) vectorized masked multi-channel coupling when contacts have distinct local artifact spans.

    Avoids O(C^2) full-recording re-filtering / re-STFT when many channels carry distinct local
    artifact masks (e.g., 24 microwires -> 276 pairs). Computes per-channel STFT on a uniform grid
    (strictly inside each channel's clean spans) and per-channel clean-span Hilbert analytic signals
    (strictly inside each channel's clean spans with `±edge_trim_sec` trimmed), then evaluates every
    pairwise metric (`coherence`, `imaginary_coherence`, `wpli_debiased`, `plv`, `ppc`, `aec`, `oaec`)
    strictly on each pair's jointly clean windows/samples via BLAS Gram matrices.
    """
    arr = np.asarray(lfp_2d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return []
    n_samples, n_ch = int(arr.shape[0]), int(arr.shape[1])
    nperseg = min(n_samples, max(64, int(round(float(nperseg_sec) * float(sf)))))
    noverlap = nperseg // 2
    step = max(1, nperseg - noverlap)
    trim = int(round(float(edge_trim_sec) * float(sf)))
    if nperseg < 16 or n_samples < nperseg:
        return []

    starts = np.arange(0, n_samples - nperseg + 1, step, dtype=np.int64)
    n_wins = int(starts.size)
    if n_wins == 0:
        return []

    # Per-channel STFT window validity: strictly inside a clean span AND 100% finite
    valid_win = np.zeros((n_wins, n_ch), dtype=bool)
    for ci in range(n_ch):
        for s_sp, e_sp in clean_spans_list[ci]:
            i0 = max(0, int(round(float(s_sp) * float(sf))))
            i1 = min(n_samples, int(round(float(e_sp) * float(sf))))
            if (i1 - i0) >= nperseg:
                valid_win[:, ci] |= (starts >= i0) & ((starts + nperseg) <= i1)

    bad_cs = np.empty((n_samples + 1, n_ch), dtype=np.int64)
    bad_cs[0, :] = 0
    np.cumsum(~np.isfinite(arr), axis=0, out=bad_cs[1:, :])
    valid_win &= (bad_cs[starts + nperseg, :] - bad_cs[starts, :]) == 0
    del bad_cs
    if not bool(np.any(valid_win)):
        return []

    f_s = sp_fft.rfftfreq(nperseg, d=1.0 / float(sf))
    f_min_c = float(f_s[0]) if f_s.size else np.nan
    f_max_c = float(f_s[-1]) if f_s.size else np.nan
    f_tol_c = 1.0e-9 * max(1.0, abs(f_max_c)) if np.isfinite(f_max_c) else 0.0
    sel_union = np.zeros(f_s.shape, dtype=bool)
    raw_cov: list[tuple[str, float, float]] = []
    for band, (lo, hi) in bands.items():
        if not (f_s.size >= 2 and float(lo) >= f_min_c - f_tol_c and float(hi) <= f_max_c + f_tol_c):
            continue
        sel_b = (f_s >= float(lo)) & (f_s < float(hi))
        if sel_b.any():
            sel_union |= sel_b
            raw_cov.append((str(band), float(lo), float(hi)))
    if not raw_cov or not sel_union.any():
        return []

    f_ref = f_s[sel_union]
    covered_bands = [
        (b_nm, lo_b, hi_b, (f_ref >= lo_b) & (f_ref < hi_b))
        for b_nm, lo_b, hi_b in raw_cov
    ]
    n_f_sel = int(f_ref.size)

    win = signal.windows.hann(nperseg, sym=False).astype(np.float64)
    inv_win_sum = 1.0 / max(float(np.sum(win)), 1e-12)
    off_w = np.arange(nperseg, dtype=np.int64)[None, :]
    S_all = np.zeros((n_f_sel, n_wins, n_ch), dtype=np.complex64)
    for ci in range(n_ch):
        w_ok = np.flatnonzero(valid_win[:, ci])
        if w_ok.size == 0:
            continue
        col_c = arr[:, ci].astype(np.float64, copy=False)
        w_starts = starts[w_ok]
        for k0 in range(0, w_ok.size, 512):
            k1 = min(w_ok.size, k0 + 512)
            seg_w = col_c[w_starts[k0:k1, None] + off_w]
            seg_w -= np.mean(seg_w, axis=1, keepdims=True)
            seg_w *= win[None, :]
            Z_k = sp_fft.rfft(seg_w, axis=-1)[:, sel_union] * inv_win_sum
            S_all[:, w_ok[k0:k1], ci] = Z_k.T.astype(np.complex64, copy=False)

    ii_arr, jj_arr = np.triu_indices(n_ch, k=1)
    n_pairs = int(ii_arr.size)
    if n_pairs == 0:
        return []

    # Exact jointly-valid STFT window count per pair
    n_segs_pair = np.empty(n_pairs, dtype=np.int64)
    for p0 in range(0, n_pairs, 2048):
        p1 = min(n_pairs, p0 + 2048)
        n_segs_pair[p0:p1] = np.sum(valid_win[:, ii_arr[p0:p1]] & valid_win[:, jj_arr[p0:p1]], axis=0)
    if not bool(np.any(n_segs_pair > 0)):
        return []

    eps32 = float(np.finfo(np.float32).eps)
    coh_by_band: dict[str, np.ndarray] = {}
    icoh_by_band: dict[str, np.ndarray] = {}
    wpli_by_band: dict[str, np.ndarray] = {}
    for band, _, _, sel in covered_bands:
        S_b = S_all[sel, :, :]
        P_b = S_b.real.astype(np.float64) ** 2 + S_b.imag.astype(np.float64) ** 2
        coh_v = np.full(n_pairs, np.nan, dtype=np.float64)
        icoh_v = np.full(n_pairs, np.nan, dtype=np.float64)
        wpli_v = np.full(n_pairs, np.nan, dtype=np.float64)
        blk = max(1, min(256, 2_000_000 // max(1, int(S_b.shape[0]) * n_wins)))
        for p0 in range(0, n_pairs, blk):
            p1 = min(n_pairs, p0 + blk)
            bi = ii_arr[p0:p1]
            bj = jj_arr[p0:p1]
            joint_w = valid_win[:, bi] & valid_win[:, bj]
            ns_p = n_segs_pair[p0:p1]
            has_coh_p = ns_p >= 2
            if not bool(np.any(has_coh_p)):
                continue
            inv_ns = np.where(has_coh_p, 1.0 / np.maximum(ns_p, 1), 0.0)
            # Compute auto-spectra strictly over jointly-clean windows so Cauchy-Schwarz holds identically!
            pxx_p = np.sum(P_b[:, :, bi] * joint_w[None, :, :], axis=1) * inv_ns[None, :]
            pyy_p = np.sum(P_b[:, :, bj] * joint_w[None, :, :], axis=1) * inv_ns[None, :]
            # S_b is already 0 outside valid_win, so S_b[:,:,bi]*conj(S_b[:,:,bj]) is strictly 0 outside joint_w!
            cxy_seg = S_b[:, :, bi] * np.conj(S_b[:, :, bj])
            pxy_p = np.sum(cxy_seg, axis=1, dtype=np.complex128) * inv_ns[None, :]
            valid_pair_pow = has_coh_p[None, :] & (pxx_p > 1e-30) & (pyy_p > 1e-30)
            denom = np.sqrt(np.where(valid_pair_pow, pxx_p * pyy_p, 1.0))
            cohy = np.where(valid_pair_pow, pxy_p / denom, np.nan + 0j)
            coh_bins = np.where(valid_pair_pow, np.clip(np.abs(cohy) ** 2, 0.0, 1.0), np.nan)
            icoh_bins = np.where(valid_pair_pow, np.clip(np.abs(np.imag(cohy)), 0.0, 1.0), np.nan)
            has_fin_c = np.any(valid_pair_pow, axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                coh_v[p0:p1] = np.where(has_fin_c, np.nanmean(coh_bins, axis=0), np.nan)
                icoh_v[p0:p1] = np.where(has_fin_c, np.nanmean(icoh_bins, axis=0), np.nan)

            im_seg = np.imag(cxy_seg).astype(np.float64, copy=False)
            sum_mag = np.sum(np.abs(cxy_seg).astype(np.float64, copy=False), axis=1)
            sum_im = np.sum(im_seg, axis=1)
            sum_abs = np.sum(np.abs(im_seg), axis=1)
            sum_sq = np.sum(im_seg ** 2, axis=1)
            w_num = (sum_im ** 2) - sum_sq
            w_den = (sum_abs ** 2) - sum_sq
            peak_mag = np.max(sum_mag, axis=0, keepdims=True)
            valid_pow = valid_pair_pow & (sum_mag > 1e-15) & (sum_mag >= 1e-6 * peak_mag)
            sum_mag_ref = np.maximum(sum_mag, 1e-4 * peak_mag)
            rel_w_floor = np.maximum(1e-30, (64.0 * eps32 * sum_mag_ref) ** 2)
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
    del S_all, valid_win

    # Pre-resolve per-channel contiguous clean spans long enough for edge-trimmed Hilbert
    nyq = float(sf) / 2.0
    nyq_ok = {b: (0.0 < float(lo) < float(hi) < 0.95 * nyq) for b, (lo, hi) in bands.items()}
    ppc_win_n = max(16, int(round(1.0 * float(sf))))
    env_stride = max(1, int(round(float(sf) / 100.0)))
    t_blk_wins = max(1, 65536 // max(1, ppc_win_n))
    t_blk = t_blk_wins * ppc_win_n
    inv_ppc_w = 1.0 / float(ppc_win_n)

    ch_hilb_spans: list[list[tuple[int, int]]] = []
    any_hilb_spans = False
    for ci in range(n_ch):
        sp_ok: list[tuple[int, int]] = []
        for s_sp, e_sp in clean_spans_list[ci]:
            i0 = max(0, int(round(float(s_sp) * float(sf))))
            i1 = min(n_samples, int(round(float(e_sp) * float(sf))))
            if (i1 - i0) > (2 * trim + 32) and bool(np.all(np.isfinite(arr[i0:i1, ci]))):
                sp_ok.append((i0, i1))
                any_hilb_spans = True
        ch_hilb_spans.append(sp_ok)

    plv_by_band: dict[str, np.ndarray] = {}
    aec_by_band: dict[str, np.ndarray] = {}
    ppc_by_band: dict[str, np.ndarray] = {}
    oaec_by_band: dict[str, np.ndarray] = {}

    for band, lo, hi, _ in covered_bands:
        if not (any_hilb_spans and nyq_ok[band]):
            plv_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            aec_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            ppc_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            oaec_by_band[band] = np.full(n_pairs, np.nan, dtype=np.float64)
            continue

        sos = signal.butter(4, [max(lo, 1e-6) / nyq, min(hi, nyq * 0.99) / nyq], btype="bandpass", output="sos")
        ana_all = np.zeros((n_samples, n_ch), dtype=np.complex64)
        valid_samp = np.zeros((n_samples, n_ch), dtype=bool)
        for ci in range(n_ch):
            for i0, i1 in ch_hilb_spans[ci]:
                n_s = i1 - i0
                seg_1d = arr[i0:i1, ci].astype(np.float64, copy=True)
                seg_1d -= float(np.mean(seg_1d))
                t_lo = i0 + trim
                t_hi = i1 - trim
                if float(np.ptp(seg_1d)) <= 1e-12:
                    valid_samp[t_lo:t_hi, ci] = True
                    continue
                bp = signal.sosfiltfilt(sos, seg_1d)
                n_fft = int(sp_fft.next_fast_len(n_s))
                F_r = sp_fft.rfft(bp.astype(np.float32, copy=False), n=n_fft)
                H_c = np.zeros(n_fft, dtype=np.complex64)
                H_c[0] = F_r[0]
                if n_fft % 2 == 0:
                    H_c[1 : n_fft // 2] = 2.0 * F_r[1 : n_fft // 2]
                    H_c[n_fft // 2] = F_r[n_fft // 2]
                else:
                    H_c[1 : (n_fft + 1) // 2] = 2.0 * F_r[1 : (n_fft + 1) // 2]
                ana_1d = sp_fft.ifft(H_c)[:n_s]
                sl = slice(trim, n_s - trim) if trim > 0 else slice(None)
                ana_all[t_lo:t_hi, ci] = ana_1d[sl].astype(np.complex64, copy=False)
                valid_samp[t_lo:t_hi, ci] = True

        # Decimate for Hipp oAEC and estimate stable per-channel AEC shift before freeing ana_all
        Z_ds = ana_all[::env_stride, :].copy()
        M_ds = valid_samp[::env_stride, :].copy()
        E_ds = np.abs(Z_ds).astype(np.float32, copy=False)
        n_ds_ch = np.sum(M_ds, axis=0, dtype=np.float64)
        aec_shift = np.where(n_ds_ch > 0, np.sum(E_ds * M_ds, axis=0, dtype=np.float64) / np.maximum(n_ds_ch, 1.0), 0.0)

        N_mat = np.zeros((n_ch, n_ch), dtype=np.float64)
        plv_gram = np.zeros((n_ch, n_ch), dtype=np.complex128)
        sum_a_on_pair = np.zeros((n_ch, n_ch), dtype=np.float64)
        sum_a2_on_pair = np.zeros((n_ch, n_ch), dtype=np.float64)
        sum_ab_on_pair = np.zeros((n_ch, n_ch), dtype=np.float64)
        sum_e2_on_pair = np.zeros((n_ch, n_ch), dtype=np.float64)
        ppc_unit_sum = np.zeros((n_ch, n_ch), dtype=np.complex128)
        ppc_n_wins = np.zeros((n_ch, n_ch), dtype=np.int64)

        for t0 in range(0, n_samples, t_blk):
            t1 = min(n_samples, t0 + t_blk)
            m_b_bool = valid_samp[t0:t1, :]
            if not bool(np.any(m_b_bool)):
                continue
            m_b = m_b_bool.astype(np.float64)
            ana_b = ana_all[t0:t1, :].astype(np.complex128)
            amp_b = np.abs(ana_b) * m_b
            u_b = np.where(m_b_bool, np.divide(ana_b, np.maximum(np.abs(ana_b), 1e-12)), 0.0)
            del ana_b
            da_b = (amp_b - aec_shift[None, :]) * m_b

            N_mat += m_b.T @ m_b
            plv_gram += u_b.conj().T @ u_b
            sum_a_on_pair += da_b.T @ m_b
            sum_a2_on_pair += (da_b * da_b).T @ m_b
            sum_ab_on_pair += da_b.T @ da_b
            sum_e2_on_pair += (amp_b * amp_b).T @ m_b
            del da_b, amp_b, m_b

            nw_b = (t1 - t0) // ppc_win_n
            if nw_b >= 1:
                M_w = m_b_bool[: nw_b * ppc_win_n, :].reshape(nw_b, ppc_win_n, n_ch)
                win_ok = np.all(M_w, axis=1)
                if bool(np.any(win_ok)):
                    U_w = u_b[: nw_b * ppc_win_n, :].reshape(nw_b, ppc_win_n, n_ch) * win_ok[:, None, :]
                    m_all = np.matmul(U_w.transpose(0, 2, 1), U_w.conj()) * inv_ppc_w
                    jw_ppc = win_ok[:, :, None] & win_ok[:, None, :]
                    ppc_unit_sum += np.sum(
                        np.where(jw_ppc, m_all / np.maximum(np.abs(m_all), 1e-12), 0.0),
                        axis=0,
                    )
                    ppc_n_wins += np.sum(jw_ppc, axis=0)
                    del U_w, m_all, jw_ppc
                del M_w, win_ok
            del u_b
        del ana_all, valid_samp

        n_ij = N_mat[ii_arr, jj_arr]
        has_n = n_ij > 0.0
        inv_nij = np.where(has_n, 1.0 / np.maximum(n_ij, 1.0), 0.0)
        rms_i = np.sqrt(np.maximum(sum_e2_on_pair[ii_arr, jj_arr] * inv_nij, 0.0))
        rms_j = np.sqrt(np.maximum(sum_e2_on_pair[jj_arr, ii_arr] * inv_nij, 0.0))
        valid_sig_pair = has_n & (rms_i > 1e-12) & (rms_j > 1e-12)

        plv_pair = np.clip(np.abs(plv_gram[ii_arr, jj_arr]) * inv_nij, 0.0, 1.0)
        plv_by_band[band] = np.where(valid_sig_pair, plv_pair, np.nan)

        mean_i = sum_a_on_pair[ii_arr, jj_arr] * inv_nij
        mean_j = sum_a_on_pair[jj_arr, ii_arr] * inv_nij
        var_i = np.maximum(sum_a2_on_pair[ii_arr, jj_arr] * inv_nij - mean_i ** 2, 0.0)
        var_j = np.maximum(sum_a2_on_pair[jj_arr, ii_arr] * inv_nij - mean_j ** 2, 0.0)
        std_i = np.sqrt(var_i)
        std_j = np.sqrt(var_j)
        cov_ij = sum_ab_on_pair[ii_arr, jj_arr] * inv_nij - mean_i * mean_j
        valid_aec = (n_ij >= 2.0) & (std_i > 1e-12) & (std_j > 1e-12)
        aec_by_band[band] = np.where(
            valid_aec,
            np.clip(cov_ij / np.where(valid_aec, std_i * std_j, 1.0), -1.0, 1.0),
            np.nan,
        )

        k_ppc = ppc_n_wins[ii_arr, jj_arr].astype(np.float64)
        valid_ppc = valid_sig_pair & (k_ppc >= 2.0)
        r2_ppc = np.abs(ppc_unit_sum[ii_arr, jj_arr]) ** 2
        ppc_denom = np.where(valid_ppc, k_ppc * (k_ppc - 1.0), 1.0)
        ppc_by_band[band] = np.where(valid_ppc, (r2_ppc - k_ppc) / ppc_denom, np.nan)

        U_ds = np.divide(Z_ds, np.maximum(E_ds, 1e-12), dtype=np.complex64)
        Zr = np.ascontiguousarray(Z_ds.real, dtype=np.float32)
        Zi = np.ascontiguousarray(Z_ds.imag, dtype=np.float32)
        Ur = np.ascontiguousarray(U_ds.real, dtype=np.float32)
        Ui = np.ascontiguousarray(U_ds.imag, dtype=np.float32)
        del Z_ds, U_ds

        oaec_v = np.full(n_pairs, np.nan, dtype=np.float64)
        blk_ds = max(1, min(512, 4_000_000 // max(1, int(E_ds.shape[0]))))
        for p0 in range(0, n_pairs, blk_ds):
            p1 = min(n_pairs, p0 + blk_ds)
            bi = ii_arr[p0:p1]
            bj = jj_arr[p0:p1]
            jm = M_ds[:, bi] & M_ds[:, bj]
            n_ds_p = np.sum(jm, axis=0, dtype=np.float64)
            has_ds = n_ds_p >= 2.0
            if not bool(np.any(has_ds)):
                continue
            jm_f = jm.astype(np.float32)
            inv_nds = np.where(has_ds, 1.0 / np.maximum(n_ds_p, 1.0), 0.0)

            ei = E_ds[:, bi] * jm_f
            ej = E_ds[:, bj] * jm_f
            ei_mean = np.sum(ei, axis=0, dtype=np.float64) * inv_nds
            ej_mean = np.sum(ej, axis=0, dtype=np.float64) * inv_nds
            ei_c = (ei - ei_mean.astype(np.float32)[None, :]) * jm_f
            ej_c = (ej - ej_mean.astype(np.float32)[None, :]) * jm_f
            ei_sd = np.sqrt(np.sum(ei_c ** 2, axis=0, dtype=np.float64) * inv_nds)
            ej_sd = np.sqrt(np.sum(ej_c ** 2, axis=0, dtype=np.float64) * inv_nds)
            ei_rms = np.sqrt(np.sum(ei.astype(np.float64) ** 2, axis=0) * inv_nds)
            ej_rms = np.sqrt(np.sum(ej.astype(np.float64) ** 2, axis=0) * inv_nds)
            del ei, ej

            valid_env = has_ds & (ei_sd > 1e-12) & (ej_sd > 1e-12)
            rel_floor_y = np.maximum(1e-12, 64.0 * eps32 * np.maximum(ej_sd, ej_rms))
            rel_floor_x = np.maximum(1e-12, 64.0 * eps32 * np.maximum(ei_sd, ei_rms))

            y_orth_i = np.abs(Zi[:, bj] * Ur[:, bi] - Zr[:, bj] * Ui[:, bi]) * jm_f
            yi_mean = np.sum(y_orth_i, axis=0, dtype=np.float64) * inv_nds
            yi_c = (y_orth_i - yi_mean.astype(np.float32)[None, :]) * jm_f
            del y_orth_i
            yi_sd = np.sqrt(np.sum(yi_c ** 2, axis=0, dtype=np.float64) * inv_nds)
            cov_1 = np.sum(ei_c * yi_c, axis=0, dtype=np.float64) * inv_nds
            del yi_c
            with np.errstate(divide="ignore", invalid="ignore"):
                c1 = np.where(
                    ~valid_env,
                    np.nan,
                    np.where(
                        yi_sd > rel_floor_y,
                        cov_1 / np.where(yi_sd > rel_floor_y, ei_sd * yi_sd, 1.0),
                        0.0,
                    ),
                )

            x_orth_j = np.abs(Zi[:, bi] * Ur[:, bj] - Zr[:, bi] * Ui[:, bj]) * jm_f
            xj_mean = np.sum(x_orth_j, axis=0, dtype=np.float64) * inv_nds
            xj_c = (x_orth_j - xj_mean.astype(np.float32)[None, :]) * jm_f
            del x_orth_j
            xj_sd = np.sqrt(np.sum(xj_c ** 2, axis=0, dtype=np.float64) * inv_nds)
            cov_2 = np.sum(ej_c * xj_c, axis=0, dtype=np.float64) * inv_nds
            del xj_c, ei_c, ej_c
            with np.errstate(divide="ignore", invalid="ignore"):
                c2 = np.where(
                    ~valid_env,
                    np.nan,
                    np.where(
                        xj_sd > rel_floor_x,
                        cov_2 / np.where(xj_sd > rel_floor_x, ej_sd * xj_sd, 1.0),
                        0.0,
                    ),
                )
            oaec_v[p0:p1] = np.where(valid_env, np.clip(0.5 * (c1 + c2), -1.0, 1.0), np.nan)
        oaec_by_band[band] = oaec_v
        del M_ds, E_ds, Zr, Zi, Ur, Ui

    rows: list[dict[str, Any]] = []
    ch_names_str = [str(c) for c in channel_names]
    for p_idx in range(n_pairs):
        ns_p = int(n_segs_pair[p_idx])
        if ns_p <= 0:
            continue
        ci = int(ii_arr[p_idx])
        cj = int(jj_arr[p_idx])
        cname_i = ch_names_str[ci]
        cname_j = ch_names_str[cj]
        for band, _, _, _ in covered_bands:
            rows.append(
                {
                    "channel_i": cname_i,
                    "channel_j": cname_j,
                    "band": band,
                    "n_welch_segments": ns_p,
                    "coherence": float(coh_by_band[band][p_idx]),
                    "imaginary_coherence": float(icoh_by_band[band][p_idx]),
                    "wpli_debiased": float(wpli_by_band[band][p_idx]),
                    "plv": float(plv_by_band[band][p_idx]),
                    "ppc": float(ppc_by_band[band][p_idx]),
                    "amplitude_envelope_correlation": float(aec_by_band[band][p_idx]),
                    "orth_amplitude_envelope_correlation": float(oaec_by_band[band][p_idx]),
                    "volume_conduction_risk": str(volume_conduction_risk),
                }
            )
    return rows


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
    return pairwise_coupling_by_band_multi_span(
        [lfp_2d],
        sf,
        channel_names,
        bands,
        nperseg_sec=nperseg_sec,
        edge_trim_sec=edge_trim_sec,
        volume_conduction_risk=volume_conduction_risk,
    )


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
    shuf_cache: dict[tuple[int, int], float] = {}
    ch_batch_sz = 16
    sos_lzc = (
        signal.butter(4, [max(lzc_lo, 1e-6) / nyq, min(lzc_hi, 0.99 * nyq) / nyq], btype="bandpass", output="sos")
        if lzc_covered
        else None
    )
    sos_ph = (
        signal.butter(4, [max(ph_lo, 1e-6) / nyq, min(ph_hi, 0.99 * nyq) / nyq], btype="bandpass", output="sos")
        if pac_covered
        else None
    )
    sos_am = (
        signal.butter(4, [max(amp_lo, 1e-6) / nyq, min(amp_hi, 0.99 * nyq) / nyq], btype="bandpass", output="sos")
        if pac_covered
        else None
    )
    for seg in clean_segments:
        data_raw = np.asarray(seg["data"])
        if data_raw.ndim == 1:
            data_raw = data_raw[:, None]
        n_samp, n_ch = data_raw.shape
        if n_samp <= 2 * trim + win:
            continue
        seg_start_s = float(seg["start_sec"])

        n_fft = int(sp_fft.next_fast_len(n_samp))
        n_inner = n_samp - 2 * trim
        sl = slice(trim, n_samp - trim) if trim > 0 else slice(None)
        offs = list(range(0, n_inner - win + 1, step))
        n_wins = len(offs)
        if n_wins == 0:
            continue

        # Process channels in bounded batches (<=16 ch) so 384-ch x 2h recordings stay <1.5 GiB RAM!
        win_raw_sum = np.zeros(n_wins, dtype=np.float64)
        win_raw_cnt = np.zeros(n_wins, dtype=np.int64)
        win_norm_sum = np.zeros(n_wins, dtype=np.float64)
        win_norm_cnt = np.zeros(n_wins, dtype=np.int64)
        win_pac_sum = np.zeros(n_wins, dtype=np.float64)
        win_pac_cnt = np.zeros(n_wins, dtype=np.int64)

        for c0 in range(0, n_ch, ch_batch_sz):
            c1 = min(n_ch, c0 + ch_batch_sz)
            b_data = np.array(data_raw[:, c0:c1], dtype=np.float64, copy=True)
            b_ch = int(b_data.shape[1])
            b_fin_all = np.all(np.isfinite(b_data), axis=0)
            if bool(np.any(b_fin_all)):
                b_data[:, b_fin_all] -= np.mean(b_data[:, b_fin_all], axis=0, keepdims=True)
                flat_b = np.zeros(b_ch, dtype=bool)
                flat_b[b_fin_all] = np.ptp(b_data[:, b_fin_all], axis=0) <= 1e-12
                if bool(np.any(flat_b)):
                    b_data[:, flat_b] = 0.0

            if sos_lzc is not None:
                bp_lzc = signal.sosfiltfilt(sos_lzc, b_data, axis=0)
                lzc_env = np.abs(signal.hilbert(bp_lzc, N=n_fft, axis=0)[:n_samp, :])[sl, :]
                del bp_lzc
                for wi, off in enumerate(offs):
                    w_env = lzc_env[off : off + win, :]
                    for ch in range(b_ch):
                        col_w = w_env[:, ch]
                        if not np.all(np.isfinite(col_w)):
                            continue
                        if float(np.ptp(col_w)) <= 1e-12:
                            win_raw_cnt[wi] += 1
                            win_norm_cnt[wi] += 1
                            continue
                        med_c = float(np.median(col_w))
                        bits_ch = (col_w > med_c)[::decim]
                        rc = lempel_ziv_complexity(bits_ch)
                        if rc == 0:
                            win_raw_cnt[wi] += 1
                            win_norm_cnt[wi] += 1
                            continue
                        n_bits = int(bits_ch.size)
                        n_ones = int(np.sum(bits_ch))
                        cache_key = (n_bits, n_ones)
                        m_shuf = shuf_cache.get(cache_key)
                        if m_shuf is None:
                            shuf = [lempel_ziv_complexity(rng.permutation(bits_ch)) for _ in range(int(n_shuffles))]
                            m_shuf = float(np.mean(shuf)) if shuf else np.nan
                            shuf_cache[cache_key] = m_shuf
                        win_raw_sum[wi] += float(rc)
                        win_raw_cnt[wi] += 1
                        if np.isfinite(m_shuf) and m_shuf > 0.0:
                            win_norm_sum[wi] += float(rc / m_shuf)
                            win_norm_cnt[wi] += 1
                del lzc_env

            if sos_ph is not None and sos_am is not None:
                bp_ph = signal.sosfiltfilt(sos_ph, b_data, axis=0)
                ana_ph = signal.hilbert(bp_ph, N=n_fft, axis=0)[:n_samp, :][sl, :]
                pac_ph = np.where(np.abs(ana_ph) > 1e-12, np.angle(ana_ph), np.nan)
                del bp_ph, ana_ph
                bp_am = signal.sosfiltfilt(sos_am, b_data, axis=0)
                pac_amp = np.abs(signal.hilbert(bp_am, N=n_fft, axis=0)[:n_samp, :])[sl, :]
                del bp_am
                for wi, off in enumerate(offs):
                    for ch in range(b_ch):
                        mi_v = modulation_index_from_profile(
                            phase_binned_amplitude(
                                pac_ph[off : off + win, ch], pac_amp[off : off + win, ch], n_bins=n_pac_bins
                            )
                        )
                        if np.isfinite(mi_v):
                            win_pac_sum[wi] += float(mi_v)
                            win_pac_cnt[wi] += 1
                del pac_ph, pac_amp
            del b_data

        inner_start_s = seg_start_s + trim / sf_f
        for wi, off in enumerate(offs):
            raw_c = float(win_raw_sum[wi] / win_raw_cnt[wi]) if (sos_lzc is not None and win_raw_cnt[wi] > 0) else np.nan
            lzc_norm = float(win_norm_sum[wi] / win_norm_cnt[wi]) if (sos_lzc is not None and win_norm_cnt[wi] > 0) else np.nan
            pac_val = float(win_pac_sum[wi] / win_pac_cnt[wi]) if (sos_ph is not None and win_pac_cnt[wi] > 0) else np.nan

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


@functools.lru_cache(maxsize=64)
def _cached_causal_phase_fir_taps(
    sf: float,
    lo: float,
    hi: float,
    filter_cycles: float,
    active_notches: tuple[float, ...],
) -> np.ndarray:
    """Cached linear-phase FIR bandpass (+ optional causal mains notch) kernel for pre-onset phase."""
    numtaps_bp = int(round(float(filter_cycles) * float(sf) / float(lo))) | 1
    taps = signal.firwin(numtaps_bp, [float(lo), float(hi)], pass_zero=False, fs=float(sf))
    for f0 in active_notches:
        n_nt = max(31, int(round(0.20 * float(sf)))) | 1
        lo_n = max(0.5, float(f0) - 2.0)
        hi_n = min(0.48 * float(sf), float(f0) + 2.0)
        if lo_n < hi_n:
            taps_nt = signal.firwin(n_nt, [lo_n, hi_n], pass_zero=True, fs=float(sf))
            taps = np.convolve(taps, taps_nt)
    taps_arr = np.asarray(taps, dtype=np.float64)
    taps_arr.setflags(write=False)
    return taps_arr


def _fit_ar_ridge(x: np.ndarray, order: int, ridge: float) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    design = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(x_arr[:-1], order)[:, ::-1])
    target = x_arr[order:]
    gram = design.T @ design
    scale = float(np.trace(gram)) / order if order else 1.0
    gram[np.diag_indices_from(gram)] += ridge * max(scale, 1e-12)
    return np.linalg.solve(gram, design.T @ target)


def _ar_forecast(x: np.ndarray, coef: np.ndarray, n_ahead: int) -> np.ndarray:
    order = int(coef.size)
    buf = np.empty(order + n_ahead, dtype=np.float64)
    buf[:order] = np.asarray(x[-order:], dtype=np.float64)
    coef_rev = np.ascontiguousarray(coef[::-1], dtype=np.float64)
    for i in range(n_ahead):
        buf[order + i] = float(np.dot(coef_rev, buf[i : i + order]))
    return buf[order:]


def _analytic_ar_tapered_hilbert(
    usable: np.ndarray,
    coef: np.ndarray,
    n_ahead_core: int,
    n_taper: int,
) -> np.ndarray:
    """Strictly causal AR-backcast/forecast cosine-tapered Hilbert transform (<= 0.05 deg edge bias).

    Extends `usable` forward by `n_ahead_core + n_taper` samples and backward by `n_taper` samples
    strictly from the pre-onset ridge-AR model (`coef`), tapers the outer `n_taper` flanks smoothly
    to zero via a half-cosine window so the padded vector has zero step/slope edge discontinuity,
    computes `scipy.signal.hilbert(..., N=next_fast_len(...))`, and returns the slice aligned to
    `[usable, forecast_core]`.
    """
    u = np.asarray(usable, dtype=np.float64)
    n_u = int(u.size)
    n_core = max(1, int(n_ahead_core))
    nt = max(32, int(n_taper))
    fc_full = _ar_forecast(u, coef, n_core + nt)
    bc = _ar_forecast(u[::-1], coef, nt)[::-1].copy()
    win_l = 0.5 * (1.0 - np.cos(np.pi * np.arange(nt, dtype=np.float64) / float(nt)))
    bc *= win_l
    fc_full[-nt:] *= win_l[::-1]
    padded = np.concatenate([bc, u, fc_full])
    n_fft = int(sp_fft.next_fast_len(int(padded.size)))
    return signal.hilbert(padded, N=n_fft)[nt : nt + n_u + n_core]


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
    arr = np.asarray(trace)
    sf = float(sf)
    lo_f, hi_f = float(lo), float(hi)
    if not (np.isfinite(sf) and sf > 0.0 and np.isfinite(lo_f) and np.isfinite(hi_f) and 0.0 < lo_f < hi_f < 0.495 * sf):
        return {
            "phase_rad": float("nan"),
            "phase_deg": float("nan"),
            "amplitude": float("nan"),
            "method": "band_exceeds_nyquist",
            "ar_order": 0,
        }
    onset = int(onset_index)
    numtaps = int(round(float(filter_cycles) * sf / lo_f)) | 1
    half = numtaps // 2
    n_pre = max(int(round(float(pre_cycles) * sf / lo_f)), 2 * half + 64)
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
    pre = np.asarray(arr[onset - n_pre : onset], dtype=np.float64)
    if not np.all(np.isfinite(pre)):
        return nan_out
    pre = pre - float(np.mean(pre))
    taps = _cached_causal_phase_fir_taps(float(sf), float(lo), float(hi), float(filter_cycles), ())
    if float(np.ptp(pre)) <= 1e-12:
        return {
            "phase_rad": float("nan"),
            "phase_deg": float("nan"),
            "amplitude": float("nan"),
            "method": "degenerate_zero_amplitude",
            "ar_order": 0,
        }
    usable = np.convolve(pre, taps, mode="valid")
    order = int(ar_order) if ar_order is not None else int(min(round(sf / float(lo)), usable.size // 4, 300))
    order = max(2, min(order, usable.size - 2))
    coef = _fit_ar_ridge(usable, order, float(ridge))
    n_ahead = half + max(1, int(round(float(forecast_cycles) * sf / float(lo))))
    n_taper = max(32, int(round(2.0 * sf / float(lo))))
    analytic = _analytic_ar_tapered_hilbert(usable, coef, n_ahead, n_taper)
    onset_at = usable.size + half
    amp = float(np.abs(analytic[onset_at]))
    if not np.isfinite(amp) or amp <= 1e-12:
        return {
            "phase_rad": float("nan"),
            "phase_deg": float("nan"),
            "amplitude": float("nan"),
            "method": "degenerate_zero_amplitude",
            "ar_order": order,
        }
    ph = float(np.angle(analytic[onset_at]))
    return {
        "phase_rad": ph,
        "phase_deg": float(wrap_deg(ph)),
        "amplitude": amp,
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

    # Overlap chunks by 0.25 s on each side when decimating to avoid chunk-boundary FIR transients,
    # while bounding per-chunk RAM (~128 MiB/buffer even on 384-ch x 30 kHz probes).
    pad_f = int(round(0.25 * sf)) if step > 1 else 0
    max_frames_mem = max(step * 64, 16_000_000 // max(1, len(ch_list)))
    chunk_f = max(step * 64, min(int(round(float(chunk_duration_sec) * sf)), max_frames_mem))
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
    return_nonfinite_mask: bool = False,
) -> tuple[Any, ...]:
    """Strictly causal anti-aliased decimated LFP extraction (zero lookahead across samples).

    Returns `(traces_f32, out_sf_hz, decimation_step, aa_delay_dec_samples)` by default, or a
    5-tuple appending boolean `causal_nonfinite_mask` (shape `(n_dec, n_ch)`) when
    `return_nonfinite_mask=True`.
    Sample `j` of the returned array (and mask) depends ONLY on raw frames `<= j * decimation_step`,
    guaranteeing zero post-onset leakage when persisted inside `lfp_trace_1khz.npz`.
    """
    from .io import get_traces_in_uV

    sf = float(recording.get_sampling_frequency())
    n_frames = int(recording.get_num_frames(segment_index=0))
    ch_list = [str(c) for c in channel_ids]
    if n_frames <= 0 or not ch_list:
        empty_tr = np.empty((0, len(ch_list)), dtype=np.float32)
        if return_nonfinite_mask:
            return empty_tr, sf, 1, 0, np.empty((0, len(ch_list)), dtype=bool)
        return empty_tr, sf, 1, 0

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

    fir_len = int(taps_aa.size) if taps_aa is not None else 1
    max_frames_mem = max(step * 64, 8_000_000 // max(1, len(ch_list)))
    chunk_f = max(step * 64, min(int(round(float(chunk_duration_sec) * sf)), max_frames_mem))
    chunk_f = (chunk_f // step) * step

    zi: np.ndarray | None = None
    parts: list[np.ndarray] = []
    nf_parts: list[np.ndarray] = []
    prev_last_nf = np.full(len(ch_list), -10**15, dtype=np.int64)
    for start in range(0, n_frames, chunk_f):
        stop = min(n_frames, start + chunk_f)
        tr = np.asarray(
            get_traces_in_uV(recording, segment_index=0, start_frame=start, end_frame=stop, channel_ids=ch_list),
            dtype=np.float64,
        )
        raw_nf = ~np.isfinite(tr)
        has_nf = bool(np.any(raw_nf))
        if return_nonfinite_mask:
            if step == 1 or taps_aa is None:
                nf_parts.append(raw_nf.copy())
            elif not has_nf and bool(np.all((start - prev_last_nf) >= fir_len)):
                n_dec_chunk = (stop - start + step - 1) // step
                nf_parts.append(np.zeros((n_dec_chunk, len(ch_list)), dtype=bool))
            else:
                frame_idx = np.arange(start, stop, dtype=np.int64)[:, None]
                nf_idx = np.where(raw_nf, frame_idx, -10**15)
                nf_idx[0] = np.maximum(nf_idx[0], prev_last_nf)
                last_nf = np.maximum.accumulate(nf_idx, axis=0)
                prev_last_nf = last_nf[-1].copy()
                dec_nf = (frame_idx[::step] - last_nf[::step]) < fir_len
                nf_parts.append(dec_nf)
                del frame_idx, nf_idx, last_nf
        if has_nf:
            tr = np.where(raw_nf, 0.0, tr)
        del raw_nf
        if step == 1 or taps_aa is None:
            parts.append(tr.astype(np.float32))
            del tr
            continue
        if zi is None:
            zi_1d = signal.lfilter_zi(taps_aa, [1.0])
            zi = zi_1d[:, None] * tr[0:1, :]
        y_chunk, zi = signal.lfilter(taps_aa, [1.0], tr, axis=0, zi=zi)
        parts.append(y_chunk[::step, :].astype(np.float32))
        del tr, y_chunk

    out = np.vstack(parts) if parts else np.empty((0, len(ch_list)), dtype=np.float32)
    if return_nonfinite_mask:
        nf_out = np.vstack(nf_parts) if nf_parts else np.empty((0, len(ch_list)), dtype=bool)
        return out, float(out_sf), int(step), int(aa_delay), nf_out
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
    arr = np.asarray(causal_trace_1d)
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
        active_notches = _detect_pre_onset_mains_hz(
            np.asarray(arr[ln_s:end_dec, None], dtype=np.float64), float(sf), auto_notch_candidates_hz
        )
    else:
        active_notches = ()

    taps = _cached_causal_phase_fir_taps(float(sf), lo, hi, float(filter_cycles), active_notches)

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

    pre = np.asarray(arr[start_dec:end_dec], dtype=np.float64)
    if not np.all(np.isfinite(pre)):
        return {"phase_rad": float("nan"), "phase_deg": float("nan"), "amplitude": float("nan"), "method": "insufficient_pre_samples", "ar_order": 0}

    pre = pre - float(np.mean(pre))
    if float(np.ptp(pre)) <= 1e-12:
        return {
            "phase_rad": float("nan"),
            "phase_deg": float("nan"),
            "amplitude": float("nan"),
            "method": "degenerate_zero_amplitude",
            "ar_order": 0,
        }
    usable = np.convolve(pre, taps, mode="valid")
    order = int(ar_order) if ar_order is not None else int(min(round(float(sf) / lo), usable.size // 4, 300))
    order = max(2, min(order, usable.size - 2))
    coef = _fit_ar_ridge(usable, order, float(ridge))

    delta_dec = rel_t0 * float(sf) - float(j_last - half - aa_del)
    n_forecast_extra = max(1, int(round(float(forecast_cycles) * float(sf) / lo)))
    n_forecast = max(1, int(math.ceil(delta_dec)) + 2 + n_forecast_extra)
    n_taper = max(32, int(round(2.0 * float(sf) / lo)))
    analytic = _analytic_ar_tapered_hilbert(usable, coef, n_forecast, n_taper)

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

    if not np.isfinite(amp) or amp <= 1e-12:
        return {
            "phase_rad": float("nan"),
            "phase_deg": float("nan"),
            "amplitude": float("nan"),
            "method": "degenerate_zero_amplitude",
            "ar_order": order,
        }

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
    causal_nonfinite_mask: np.ndarray | None = None,
) -> list[bool]:
    """Strictly causal pre-onset artifact check using ONLY `causal_traces_2d[:end_dec, :]` (< t_onset).

    Avoids post-onset leakage from whole-recording `bad_intervals.parquet` (whose two-sided
    `sosfiltfilt` highpass can ring backward from a massive post-onset stimulus artifact into `< t_onset`).
    """
    raw_arr = np.asarray(causal_traces_2d)
    if raw_arr.ndim != 2 or raw_arr.shape[1] == 0:
        return []
    n_ch = int(raw_arr.shape[1])
    if end_dec <= 0 or end_dec > raw_arr.shape[0] or req_start_dec < 0 or sf <= 0.0:
        return [False] * n_ch

    # Inspect STRICTLY pre-onset history ending at end_dec — zero post-onset sample access!
    lookback_f = int(math.ceil((float(pad_s) + float(merge_gap_ms) / 1000.0 + 0.25) * float(sf)))
    scan_s = max(0, int(req_start_dec) - lookback_f)
    max_hist_frames = max(int(round(60.0 * float(sf))), int(end_dec - scan_s))
    hist_start = max(0, int(end_dec) - max_hist_frames)
    hist = np.asarray(raw_arr[hist_start:end_dec, :], dtype=np.float64)
    if causal_nonfinite_mask is not None:
        nf_m = np.asarray(causal_nonfinite_mask)
        if nf_m.ndim == 2 and nf_m.shape[0] >= end_dec and nf_m.shape[1] == n_ch:
            hist = np.where(nf_m[hist_start:end_dec, :].astype(bool), np.nan, hist)
    hist_fin = np.isfinite(hist)
    hist_all_fin = bool(np.all(hist_fin))
    if hist_all_fin:
        med = np.median(hist, axis=0, keepdims=True)
        mad_sd = np.median(np.abs(hist - med), axis=0, keepdims=True) / 0.6744897501960817
    else:
        med = np.nanmedian(hist, axis=0, keepdims=True)
        med = np.where(np.isfinite(med), med, 0.0)
        mad_sd = np.nanmedian(np.abs(hist - med), axis=0, keepdims=True) / 0.6744897501960817
    sd = np.where(np.isfinite(mad_sd) & (mad_sd > 1e-6), mad_sd, 1.0)

    sub = hist[scan_s - hist_start :, :]
    n_sub = int(sub.shape[0])
    if n_sub == 0:
        return [False] * n_ch

    finite = np.isfinite(sub)
    rail = np.zeros_like(finite, dtype=bool)
    min_rail = max(8, int(round(0.008 * float(sf))))
    min_frozen_rail = max(32, int(round(0.025 * float(sf))))
    if n_sub >= min_rail:
        same = (sub[1:, :] == sub[:-1, :]) & finite[1:, :] & finite[:-1, :]
        for ci in range(n_ch):
            if same[:, ci].any():
                med_ci = float(med[0, ci])
                sd_ci = float(sd[0, ci])
                h_fin_c = hist_fin[:, ci]
                if int(np.count_nonzero(h_fin_c)) >= 16:
                    h_same = (hist[1:, ci] == hist[:-1, ci]) & h_fin_c[1:] & h_fin_c[:-1]
                    ch_stuck = float(np.mean(h_same))
                else:
                    ch_stuck = 0.0
                is_q_ci = ch_stuck >= 0.01
                d_s = np.diff(same[:, ci].astype(np.int8), prepend=0, append=0)
                for r0, r1 in zip(np.flatnonzero(d_s == 1), np.flatnonzero(d_s == -1)):
                    run_len = int(r1 - r0) + 1
                    if run_len >= min_rail and (
                        (not is_q_ci) or run_len >= min_frozen_rail or abs(float(sub[r0, ci]) - med_ci) >= 3.5 * sd_ci
                    ):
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
        loc_med = np.nanmedian(np.where(finite, loc, np.nan), axis=0)
        loc_med = np.where(np.isfinite(loc_med), loc_med, bb_med).astype(np.float64)
        rail = np.zeros_like(finite, dtype=bool)
        min_frozen_loc = max(32, int(round(0.025 * self.raw_sf)))
        if n_loc >= 8:
            same = (loc[1:, :] == loc[:-1, :]) & finite[1:, :] & finite[:-1, :]
            for ci in range(self.n_ch):
                if same[:, ci].any():
                    d_s = np.diff(same[:, ci].astype(np.int8), prepend=0, append=0)
                    sd_ref_r = max(float(bb_sd[ci] if self.dom == "WBC" else sd_vec[ci]), 1e-6)
                    ch_stuck = float(np.mean(same[:, ci])) if same.shape[0] >= 16 else 0.0
                    is_q_ci = ch_stuck >= 0.01
                    for r0, r1 in zip(np.flatnonzero(d_s == 1), np.flatnonzero(d_s == -1)):
                        run_len = int(r1 - r0) + 1
                        if run_len >= 8 and (
                            (not is_q_ci)
                            or run_len >= min_frozen_loc
                            or abs(float(loc[r0, ci]) - float(loc_med[ci])) >= 3.5 * sd_ref_r
                        ):
                            rail[r0 : min(n_loc, r1 + 1), ci] = True

        if self.dom == "WBC" and self.raw_sf > 700.0 and n_loc >= 64:
            det_loc = _highpass_chunk(loc.astype(np.float64), self.raw_sf, cutoff_hz=300.0)
        else:
            det_loc = loc.astype(np.float64) - loc_med[None, :]

        abs_z = np.abs(det_loc) / sd_vec[None, :]
        hard_bad = (~finite) | rail
        per_ch_bad = hard_bad | (abs_z >= self.z_thresh)

        if self.dom == "WBC":
            bb_raw = (np.abs(loc.astype(np.float64) - loc_med[None, :]) / bb_sd[None, :]) >= max(self.z_thresh, 12.0)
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
        tol_s = 0.5 / self.raw_sf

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
    regions_df: pd.DataFrame | None = None,
    allow_cross_region_reference: bool = False,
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
    _, ref_ch_list, constituents_by_ref_ch, _, _ = _plan_lfp_spatial_rereference(
        ch_list,
        mode=reref_norm,
        geometry_df=geometry_df,
        recording_id=str(recording_id),
        regions_df=regions_df,
        lfp_source_domain=causal_stream_domain,
        allow_cross_region_reference=allow_cross_region_reference,
    )
    if not ref_ch_list:
        return pd.DataFrame()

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
                recording_id=str(recording_id),
                regions_df=regions_df,
                lfp_source_domain=causal_stream_domain,
                allow_cross_region_reference=allow_cross_region_reference,
            )
            work_slice = np.asarray(ref_arr32, dtype=np.float64)

        for ci, ch in enumerate(ref_ch_list):
            constituents = constituents_by_ref_ch.get(ch, [ch])
            if clean_spans_by_channel is not None:
                if reref_norm != "none" and all(c_raw in clean_spans_by_channel for c_raw in constituents):
                    covered = all(
                        any(
                            (float(cs) <= t_req_start + tol) and (float(ce) >= t_req_end - tol)
                            for cs, ce in clean_spans_by_channel.get(c_raw, [])
                        )
                        for c_raw in constituents
                    )
                elif ch in clean_spans_by_channel:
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
                    if float(np.ptp(col_c)) <= 1e-12 or float(np.ptp(dec_pre)) <= 1e-12:
                        res = {
                            "phase_rad": float("nan"),
                            "phase_deg": float("nan"),
                            "amplitude": float("nan"),
                            "method": "degenerate_zero_amplitude",
                            "ar_order": 0,
                        }
                    else:
                        usable = np.convolve(dec_pre, taps, mode="valid")
                        order = int(ar_order) if ar_order is not None else int(min(round(out_sf / lo), usable.size // 4, 300))
                        order = max(2, min(order, usable.size - 2))
                        coef = _fit_ar_ridge(usable, order, float(ridge))
                        total_delay = half + m_aa
                        # Exact fractional offset from usable[-1] (centered at raw_onset - 1 - total_delay * step) to rel_t0
                        delta_dec = (rel_t0 - float(raw_onset - 1) / raw_sf) * out_sf + float(total_delay)
                        n_ahead_core = max(1, int(math.ceil(delta_dec)) + 2 + n_forecast_extra)
                        n_taper = max(32, int(round(2.0 * out_sf / lo)))
                        analytic = _analytic_ar_tapered_hilbert(usable, coef, n_ahead_core, n_taper)
                        idx_f = float(usable.size - 1) + delta_dec
                        i0 = int(math.floor(idx_f))
                        frac = idx_f - float(i0)
                        if i0 < 0 or i0 + 1 >= analytic.size:
                            res = {
                                "phase_rad": float("nan"),
                                "phase_deg": float("nan"),
                                "amplitude": float("nan"),
                                "method": "insufficient_pre_samples",
                                "ar_order": order,
                            }
                        else:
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
                            if not np.isfinite(amp) or amp <= 1e-12:
                                res = {
                                    "phase_rad": float("nan"),
                                    "phase_deg": float("nan"),
                                    "amplitude": float("nan"),
                                    "method": "degenerate_zero_amplitude",
                                    "ar_order": order,
                                }
                            else:
                                res = {
                                    "phase_rad": ph,
                                    "phase_deg": float(wrap_deg(ph)),
                                    "amplitude": amp,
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
        exposure: dict[str, Any] = {}
        f, pxx, psd_used = _psd_clean_spans_with_method(
            lfp_2d[:, ci],
            sf,
            clean_spans_by_channel.get(ch, []),
            exposure=exposure,
            nperseg_sec=nperseg_sec,
            psd_method=psd_method,
            dpss_window_sec=float(d_cfg.get("dpss_window_sec", 6.0)),
            dpss_step_sec=float(d_cfg.get("dpss_step_sec", 1.0)),
            dpss_nw=float(d_cfg.get("dpss_nw", 3.0)),
            dpss_ktap=int(d_cfg.get("dpss_ktap", 5)),
        )
        if f.size:
            for br in integrate_band_power(f, pxx, bands, sampling_rate_hz=sf):
                bp_rows.append({"recording_id": str(recording_id), "channel_id": ch, **br, **exposure, "psd_method_used": psd_used})
            ap = fit_aperiodic_1f(f, pxx, exclude_freqs_hz=notched_freqs_hz, sampling_rate_hz=sf)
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

        # Group channels by identical clean span sets so even when a subset of contacts have local artifacts,
        # coupling runs in O(G^2) vectorized calls over unique span groups instead of O(C^2) pairwise calls!
        groups_by_spans: dict[tuple[tuple[float, float], ...], list[int]] = {}
        for ci in cpl_idx:
            groups_by_spans.setdefault(norm_spans_by_ci[ci], []).append(ci)
        span_groups = list(groups_by_spans.items())
        ci_rank = {ci: rk for rk, ci in enumerate(cpl_idx)}

        if len(span_groups) > 4:
            sub_names_all = [ch_list[ci] for ci in cpl_idx]
            sub_spans_all = [norm_spans_by_ci[ci] for ci in cpl_idx]
            for row in _pairwise_coupling_by_band_per_channel_spans(
                lfp_2d[:, cpl_idx],
                sf,
                sub_names_all,
                sub_spans_all,
                bands,
                nperseg_sec=nperseg_sec,
                edge_trim_sec=edge_trim_sec,
                volume_conduction_risk=volume_conduction_risk,
            ):
                cpl_rows.append({"recording_id": str(recording_id), **row})
        else:
            def _extract_valid_segs(spans_seq: Sequence[tuple[float, float]], cols_idx: list[int]) -> list[np.ndarray]:
                out_segs: list[np.ndarray] = []
                for s_sp, e_sp in spans_seq:
                    i0 = max(0, int(round(s_sp * sf)))
                    i1 = min(lfp_2d.shape[0], int(round(e_sp * sf)))
                    if (i1 - i0) < min_pair_frames:
                        continue
                    seg = lfp_2d[i0:i1, cols_idx]
                    if np.all(np.isfinite(seg)):
                        out_segs.append(seg)
                return out_segs

            # 1) Within each identical-span group (covers 100% of pairs when all clean channels share common spans)
            for grp_spans, grp_cis in span_groups:
                if len(grp_cis) < 2:
                    continue
                seg_list = _extract_valid_segs(grp_spans, grp_cis)
                if seg_list:
                    sub_names = [ch_list[ci] for ci in grp_cis]
                    for row in pairwise_coupling_by_band_multi_span(
                        seg_list,
                        sf,
                        sub_names,
                        bands,
                        nperseg_sec=nperseg_sec,
                        edge_trim_sec=edge_trim_sec,
                        volume_conduction_risk=volume_conduction_risk,
                    ):
                        cpl_rows.append({"recording_id": str(recording_id), **row})

            # 2) Across distinct span groups (bipartite cross-pair mask skips all redundant within-group pairs!)
            for ga_idx in range(len(span_groups)):
                spans_a, cis_a = span_groups[ga_idx]
                set_a = set(cis_a)
                for gb_idx in range(ga_idx + 1, len(span_groups)):
                    spans_b, cis_b = span_groups[gb_idx]
                    set_b = set(cis_b)
                    joint_spans = intersect_intervals(spans_a, spans_b)
                    if not joint_spans:
                        continue
                    comb_cis = sorted([*cis_a, *cis_b], key=lambda c: ci_rank[c])
                    seg_list = _extract_valid_segs(joint_spans, comb_cis)
                    if not seg_list:
                        continue
                    sub_names = [ch_list[ci] for ci in comb_cis]
                    cross_i: list[int] = []
                    cross_j: list[int] = []
                    for li in range(len(comb_cis)):
                        in_a_i = comb_cis[li] in set_a
                        for lj in range(li + 1, len(comb_cis)):
                            if in_a_i != (comb_cis[lj] in set_a):
                                cross_i.append(li)
                                cross_j.append(lj)
                    if not cross_i:
                        continue
                    for row in pairwise_coupling_by_band_multi_span(
                        seg_list,
                        sf,
                        sub_names,
                        bands,
                        nperseg_sec=nperseg_sec,
                        edge_trim_sec=edge_trim_sec,
                        volume_conduction_risk=volume_conduction_risk,
                        pair_indices=(np.asarray(cross_i, dtype=np.intp), np.asarray(cross_j, dtype=np.intp)),
                    ):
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
                    (float(a), float(b))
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
        "band_lo_hz", "band_hi_hz", "nyquist_hz", "spectrum_max_hz", "band_fully_covered",
        "total_range_fully_covered", "band_power", "band_power_fraction",
        "covered_band_power_fraction", "total_power_1_100", "valid_duration_s",
        "psd_span_duration_s", "n_psd_windows",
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
            exposure = {}
            f, pxx, psd_used = _psd_clean_spans_with_method(
                lfp_2d[:, ci],
                sf,
                ep_spans,
                exposure=exposure,
                nperseg_sec=nperseg_sec,
                psd_method=psd_method,
                dpss_window_sec=float(d_cfg.get("dpss_window_sec", 6.0)),
                dpss_step_sec=float(d_cfg.get("dpss_step_sec", 1.0)),
                dpss_nw=float(d_cfg.get("dpss_nw", 3.0)),
                dpss_ktap=int(d_cfg.get("dpss_ktap", 5)),
            )
            if f.size:
                for br in integrate_band_power(f, pxx, bands, sampling_rate_hz=sf):
                    rows.append(
                        {
                            "recording_id": str(recording_id),
                            "epoch_id": ep_id,
                            "phase": phase,
                            "channel_id": ch,
                            **br,
                            "valid_duration_s": float(val_dur),
                            **exposure,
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
    geometry_df: pd.DataFrame | None = None,
    clean_spans_by_channel: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    unit_clean_spans_by_key: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    bands: Mapping[str, tuple[float, float]] | None = None,
    edge_trim_sec: float = 2.0,
    stream_start_time_s: float = 0.0,
    min_spikes: int = 10,
    prefer_other_channel_in_region: bool = True,
    lfp_source_domain: str = "WBC",
    tetrode_groups: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Section B: Unbiased Vinck et al. (2010) Spike-Field Pairwise Phase Consistency from locked LFP traces.

    Pairs each unit to a SINGLE nearest deterministic LFP channel (preventing laminar 180-deg dipole
    phase cancellation) hierarchically: same-region other channel -> same channel (including bipolar
    constituents) -> same brain region -> recording-wide fallback. Slices strictly to paired channels
    and streams one band at a time so 384-ch x 2h recordings use <3 GiB RAM instead of >140 GiB.

    For wideband-derived LFP, compare distances within a declared tetrode only.
    Local wire coordinates can be identical on physically separate tetrodes.
    """
    from .intervals import intersect_intervals, mask_times_to_intervals

    cols = [
        "recording_id", "unit_key", "channel_id", "lfp_pairing_scope", "band",
        "n_spikes_clean", "spike_field_ppc", "mean_phase_rad", "mean_phase_deg", "resultant_length",
    ]
    raw_lfp = np.asarray(lfp_2d)
    if raw_lfp.size == 0 or raw_lfp.ndim != 2 or not channel_ids or not unit_spike_trains:
        return pd.DataFrame(columns=cols)
    n_samples, _ = raw_lfp.shape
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
            "high_gamma_55_90": (55.0, 90.0),
        }
    )
    nyq = float(sf) / 2.0
    valid_bands = {b: (float(lo), float(hi)) for b, (lo, hi) in use_bands.items() if 0.0 < float(lo) < float(hi) < 0.95 * nyq}
    if not valid_bands:
        return pd.DataFrame(columns=cols)

    lfp_dom_norm = str(lfp_source_domain or "WBC").strip().upper()
    wbc_ch_reg: dict[str, str] = {}
    lfp_unipolar_reg: dict[str, str] = {}
    if regions_df is not None and not regions_df.empty and {"channel_id", "region"} <= set(regions_df.columns):
        r_all = regions_df.copy()
        if "recording_id" in r_all.columns:
            r_glob = r_all.loc[r_all["recording_id"].fillna("").astype(str).str.strip() == ""]
            r_rec = r_all.loc[r_all["recording_id"].astype(str).str.strip() == str(recording_id)]
            src_dfs = (r_glob, r_rec)
        else:
            src_dfs = (r_all,)
        has_stream_col = "stream_id" in r_all.columns
        for src_df in src_dfs:
            for r in src_df.itertuples(index=False):
                cid = str(getattr(r, "channel_id", "") or "").strip()
                reg_s = str(getattr(r, "region", "") or "").strip()
                if not cid or not reg_s:
                    continue
                if has_stream_col:
                    st_raw = getattr(r, "stream_id", "")
                    st_s = "" if (st_raw is None or (isinstance(st_raw, float) and np.isnan(st_raw))) else str(st_raw).strip().upper()
                else:
                    st_s = ""
                if st_s in {"", "WBC"}:
                    wbc_ch_reg[cid] = reg_s
                if lfp_dom_norm == "LFP":
                    if st_s in {"", "LFP"}:
                        lfp_unipolar_reg[cid] = reg_s
                else:
                    if st_s in {"", "WBC"}:
                        lfp_unipolar_reg[cid] = reg_s

    def _split_lfp_constituents(ch_s: str, known: set[str]) -> list[str]:
        if "-" not in ch_s or ch_s in known:
            return [ch_s]
        for idx_c, char in enumerate(ch_s):
            if char == "-":
                left = ch_s[:idx_c].strip()
                right = ch_s[idx_c + 1 :].strip()
                if left and right and (left in known and right in known):
                    return [left, right]
        for idx_c, char in enumerate(ch_s):
            if char == "-":
                left = ch_s[:idx_c].strip()
                right = ch_s[idx_c + 1 :].strip()
                if left and right and (left in known or right in known):
                    return [left, right]
        parts = [p.strip() for p in ch_s.split("-") if p.strip()]
        return parts or [ch_s]

    geom_xy: dict[str, tuple[float, float]] = {}
    if geometry_df is not None and not geometry_df.empty and {"channel_id", "x_um", "y_um"} <= set(geometry_df.columns):
        g_all = geometry_df.copy()
        if "recording_id" in g_all.columns:
            g_glob = g_all.loc[g_all["recording_id"].astype(object).where(g_all["recording_id"].notna(), "").astype(str).str.strip() == ""]
            g_rec = g_all.loc[g_all["recording_id"].astype(str).str.strip() == str(recording_id)]
            g_srcs = (g_glob, g_rec)
        else:
            g_srcs = (g_all,)
        for g_src in g_srcs:
            for r_g in g_src.itertuples(index=False):
                cid_g = str(getattr(r_g, "channel_id", "") or "").strip()
                xv = float(getattr(r_g, "x_um", np.nan))
                yv = float(getattr(r_g, "y_um", np.nan))
                if cid_g and np.isfinite(xv) and np.isfinite(yv):
                    geom_xy[cid_g] = (xv, yv)

    unit_ch_map: dict[str, str] = {}
    if curated_units_df is not None and not curated_units_df.empty and "unit_key" in curated_units_df.columns:
        for r in curated_units_df.itertuples(index=False):
            uk_s = str(getattr(r, "unit_key", "")).strip()
            pk_c = str(getattr(r, "peak_channel_id", "") or getattr(r, "channel_id", "") or "").strip()
            if uk_s and pk_c:
                unit_ch_map[uk_s] = pk_c

    known_unipolar = set(lfp_unipolar_reg.keys()) | set(wbc_ch_reg.keys()) | set(geom_xy.keys()) | set(unit_ch_map.values())
    constituents_by_lfp: dict[str, list[str]] = {c: _split_lfp_constituents(c, known_unipolar) for c in ch_list}
    lfp_ch_reg: dict[str, str] = {}
    for c in ch_list:
        if c in lfp_unipolar_reg:
            lfp_ch_reg[c] = lfp_unipolar_reg[c]
            continue
        parts = constituents_by_lfp[c]
        part_regs = [lfp_unipolar_reg.get(p, "") for p in parts]
        if part_regs and all(part_regs) and len(set(part_regs)) == 1:
            lfp_ch_reg[c] = part_regs[0]

    def _ch_xy(ch_s: str) -> tuple[float, float] | None:
        if ch_s in geom_xy:
            return geom_xy[ch_s]
        pts = [geom_xy[p] for p in constituents_by_lfp.get(ch_s, [ch_s]) if p in geom_xy]
        if pts:
            return (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])))
        return None

    wire_group: dict[str, str] = {}
    if lfp_dom_norm == "WBC" and tetrode_groups:
        for group, wires in tetrode_groups.items():
            for wire in wires:
                cid = str(wire).strip()
                if cid in wire_group:
                    raise ValueError(f"Ambiguous tetrode membership for channel {cid!r}")
                wire_group[cid] = str(group)

    def _select_nearest_single(candidates: list[str], anchor_ch: str, anchor_idx: int | None) -> str:
        if anchor_ch in wire_group:
            group = wire_group[anchor_ch]
            local = [
                c for c in candidates
                if all(wire_group.get(part) == group for part in constituents_by_lfp[c])
            ]
            # Preserve the pairing hierarchy when no candidate in this tier is
            # local. Stream order breaks ties without comparing unrelated frames.
            if not local:
                return candidates[0]
            candidates = local
        if len(candidates) == 1:
            return candidates[0]
        anchor_xy = _ch_xy(anchor_ch) if anchor_ch else None
        if anchor_xy is not None:
            cand_xy = [(c, _ch_xy(c)) for c in candidates]
            if all(xy is not None for _, xy in cand_xy):
                ranked = sorted(
                    cand_xy,
                    key=lambda item: (math.hypot(item[1][0] - anchor_xy[0], item[1][1] - anchor_xy[1]), ch_to_idx[item[0]]),  # type: ignore[index]
                )
                return ranked[0][0]
        if anchor_idx is not None:
            ranked_i = sorted(candidates, key=lambda c: (abs(ch_to_idx[c] - anchor_idx), ch_to_idx[c]))
            return ranked_i[0]
        return candidates[0]

    trim_s = max(0.0, float(edge_trim_sec))
    unit_plan: list[tuple[str, str, str, int, np.ndarray]] = []
    used_ch_set: set[int] = set()
    for uk, raw_sp in unit_spike_trains.items():
        uk_s = str(uk)
        u_ch = unit_ch_map.get(uk_s, "")
        u_reg = wbc_ch_reg.get(u_ch, "")
        same_ch_matches = [
            c
            for c in ch_list
            if u_ch
            and (
                _is_same_physical_wire(c, u_ch)
                or any(_is_same_physical_wire(p, u_ch) for p in constituents_by_lfp[c])
            )
        ]
        exact_wire_matches = [c for c in same_ch_matches if _is_same_physical_wire(c, u_ch)]
        anchor_ch_hit = exact_wire_matches[0] if exact_wire_matches else (same_ch_matches[0] if same_ch_matches else None)
        anchor_idx: int | None = ch_to_idx[anchor_ch_hit] if anchor_ch_hit is not None else None
        other_same_reg = (
            [
                c
                for c in ch_list
                if lfp_ch_reg.get(c) == u_reg
                and not _is_same_physical_wire(c, u_ch)
                and not any(_is_same_physical_wire(p, u_ch) for p in constituents_by_lfp[c])
            ]
            if (prefer_other_channel_in_region and u_reg)
            else []
        )
        if other_same_reg:
            target_ch = _select_nearest_single(other_same_reg, u_ch, anchor_idx)
            scope = "same_region_other_channel"
        elif same_ch_matches:
            target_ch = anchor_ch_hit if anchor_ch_hit is not None else same_ch_matches[0]
            scope = "same_channel"
        elif u_reg and any(lfp_ch_reg.get(c) == u_reg for c in ch_list):
            same_reg_chs = [c for c in ch_list if lfp_ch_reg.get(c) == u_reg]
            target_ch = _select_nearest_single(same_reg_chs, u_ch, anchor_idx)
            scope = "same_region"
        else:
            target_ch = _select_nearest_single(ch_list, u_ch, anchor_idx)
            scope = "recording_fallback"
        target_idx = ch_to_idx[target_ch]

        u_spans = (
            list(unit_clean_spans_by_key.get(uk_s, [(t0_off, t0_off + dur_s)]))
            if unit_clean_spans_by_key is not None
            else [(t0_off, t0_off + dur_s)]
        )
        joint_spans = list(u_spans)
        if clean_spans_by_channel is not None:
            c_sp = clean_spans_by_channel.get(target_ch, [(t0_off, t0_off + dur_s)])
            joint_spans = intersect_intervals(joint_spans, c_sp)
        trimmed_spans = [(a + trim_s, b - trim_s) for a, b in joint_spans if (b - a) > 2.0 * trim_s]

        sp_times = np.sort(np.asarray(raw_sp, dtype=float))
        if sp_times.size and trimmed_spans:
            clean_sp = sp_times[mask_times_to_intervals(sp_times, trimmed_spans)]
        else:
            clean_sp = np.empty(0, dtype=float)
        sp_idx = np.round((clean_sp - t0_off) * float(sf)).astype(int)
        sp_idx = sp_idx[(sp_idx >= 0) & (sp_idx < n_samples)]
        unit_plan.append((uk_s, target_ch, scope, target_idx, sp_idx))
        if sp_idx.size >= int(min_spikes):
            used_ch_set.add(target_idx)

    used_indices = sorted(used_ch_set)
    units_by_target: dict[int, list[tuple[str, str, str, int, np.ndarray]]] = {}
    insufficient_units: list[tuple[str, str, str, int, np.ndarray]] = []
    for item_u in unit_plan:
        if item_u[4].size >= int(min_spikes):
            units_by_target.setdefault(item_u[3], []).append(item_u)
        else:
            insufficient_units.append(item_u)

    n_fft = int(sp_fft.next_fast_len(n_samples))
    rows_by_unit: dict[str, list[dict[str, Any]]] = {uk_s: [] for uk_s, _, _, _, _ in unit_plan}
    for uk_s, target_ch, scope, _, sp_idx in insufficient_units:
        n_clean = int(sp_idx.size)
        for bname in valid_bands:
            rows_by_unit[uk_s].append(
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

    # Stream in channel batches (<=16 channels at a time) so 384-ch x 2h stays <2 GiB RAM!
    ppc_ch_batch = 16
    idx_axis = np.arange(n_samples, dtype=np.float64) if (used_indices and clean_spans_by_channel is not None) else None
    sos_by_band = {
        bname: signal.butter(4, [max(lo, 1e-6) / nyq, min(hi, 0.99 * nyq) / nyq], btype="bandpass", output="sos")
        for bname, (lo, hi) in valid_bands.items()
    }
    for b0 in range(0, len(used_indices), ppc_ch_batch):
        batch_orig = used_indices[b0 : b0 + ppc_ch_batch]
        work_batch = np.asarray(raw_lfp[:, batch_orig], dtype=np.float64)
        work_batch = np.where(np.isfinite(work_batch), work_batch, np.nan)
        invalid_cols = np.zeros(len(batch_orig), dtype=bool)
        for loc_i, orig_i in enumerate(batch_orig):
            fin_col = np.isfinite(work_batch[:, loc_i])
            if not fin_col.any() or float(np.max(work_batch[fin_col, loc_i]) - np.min(work_batch[fin_col, loc_i])) <= 1e-12:
                invalid_cols[loc_i] = True
        if clean_spans_by_channel is not None and idx_axis is not None:
            for loc_i, orig_i in enumerate(batch_orig):
                ch = ch_list[orig_i]
                c_spans = clean_spans_by_channel.get(ch)
                if c_spans is None:
                    continue
                good_mask = np.zeros(n_samples, dtype=bool)
                for cs, ce in c_spans:
                    i0 = max(0, int(math.floor((float(cs) - t0_off) * float(sf))))
                    i1 = min(n_samples, int(math.ceil((float(ce) - t0_off) * float(sf))))
                    if i1 > i0:
                        good_mask[i0:i1] = True
                good_mask &= np.isfinite(work_batch[:, loc_i])
                if not good_mask.all():
                    if good_mask.any():
                        work_batch[~good_mask, loc_i] = np.interp(
                            idx_axis[~good_mask], idx_axis[good_mask], work_batch[good_mask, loc_i]
                        )
                    else:
                        work_batch[:, loc_i] = 0.0
                        invalid_cols[loc_i] = True
        if not np.isfinite(work_batch).all():
            work_batch = np.where(np.isfinite(work_batch), work_batch, 0.0)
        for loc_i in range(len(batch_orig)):
            if not invalid_cols[loc_i] and float(np.ptp(work_batch[:, loc_i])) <= 1e-12:
                invalid_cols[loc_i] = True
        work_batch -= np.mean(work_batch, axis=0, keepdims=True)
        if invalid_cols.any():
            work_batch[:, invalid_cols] = 0.0

        for bname, sos in sos_by_band.items():
            bp = signal.sosfiltfilt(sos, work_batch, axis=0)
            ana = signal.hilbert(bp, N=n_fft, axis=0)[:n_samples, :]
            band_phase = np.where(np.abs(ana) > 1e-12, np.angle(ana), np.nan).astype(np.float32)
            if invalid_cols.any():
                band_phase[:, invalid_cols] = np.nan
            del bp, ana
            for loc_i, orig_i in enumerate(batch_orig):
                for uk_s, target_ch, scope, _, sp_idx in units_by_target.get(orig_i, ()):
                    ph_vec = band_phase[sp_idx, loc_i].astype(np.float64)
                    ph_vec = ph_vec[np.isfinite(ph_vec)]
                    if ph_vec.size < int(min_spikes):
                        ppc_v = mean_ph = mean_deg = r_len = np.nan
                    else:
                        ppc_v = pairwise_phase_consistency(ph_vec)
                        z_mean = np.mean(np.exp(1j * ph_vec))
                        r_len = float(np.abs(z_mean))
                        mean_ph = float(np.angle(z_mean)) if r_len >= 1e-9 else np.nan
                        mean_deg = float(wrap_deg(mean_ph)) if np.isfinite(mean_ph) else np.nan
                    rows_by_unit[uk_s].append(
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
            del band_phase
        del work_batch

    rows: list[dict[str, Any]] = []
    for uk_s, _, _, _, _ in unit_plan:
        rows.extend(rows_by_unit[uk_s])
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
