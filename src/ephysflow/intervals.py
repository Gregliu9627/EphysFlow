"""Domain- and channel-aware interval algebra for artifact masks and valid exposure."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def merge_intervals(
    intervals: Iterable[tuple[float, float]],
    *,
    min_gap_s: float = 0.0,
) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent half-open intervals `[start_s, stop_s)`."""
    gap = float(min_gap_s)
    if not math.isfinite(gap) or gap < 0.0:
        raise ValueError(f"min_gap_s must be finite and >= 0, got {min_gap_s!r}")
    cleaned: list[tuple[float, float]] = []
    for start, stop in intervals:
        s, e = float(start), float(stop)
        if not (math.isfinite(s) and math.isfinite(e)):
            raise ValueError(f"Non-finite interval bound encountered in merge_intervals: {(start, stop)!r}")
        if e > s:
            cleaned.append((s, e))
    if not cleaned:
        return []
    cleaned.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + gap:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def pad_and_clip_intervals(
    intervals: Iterable[tuple[float, float]],
    *,
    pad_s: float = 0.0,
    clip_start_s: float = 0.0,
    clip_stop_s: float | None = None,
) -> list[tuple[float, float]]:
    """Expand intervals by `pad_s` on both sides, clip to bounds, and merge."""
    pad = float(pad_s)
    c_start = float(clip_start_s)
    c_stop = float(clip_stop_s) if clip_stop_s is not None else None
    if not math.isfinite(pad) or pad < 0.0:
        raise ValueError(f"pad_s must be finite and >= 0, got {pad_s!r}")
    if not math.isfinite(c_start):
        raise ValueError(f"clip_start_s must be finite, got {clip_start_s!r}")
    if c_stop is not None and not math.isfinite(c_stop):
        raise ValueError(f"clip_stop_s must be finite, got {clip_stop_s!r}")

    padded: list[tuple[float, float]] = []
    for start, stop in intervals:
        sf, ef = float(start), float(stop)
        if not (math.isfinite(sf) and math.isfinite(ef)):
            raise ValueError(
                f"Non-finite interval bound encountered in pad_and_clip_intervals: {(start, stop)!r}"
            )
        if ef <= sf:
            continue
        s = max(c_start, sf - pad)
        e = ef + pad
        if c_stop is not None:
            e = min(c_stop, e)
        if e > s:
            padded.append((s, e))
    return merge_intervals(padded)


def subtract_intervals(
    start_s: float,
    stop_s: float,
    excluded: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Subtract merged `excluded` spans from `[start_s, stop_s)`."""
    s0, e0 = float(start_s), float(stop_s)
    if not (np.isfinite(s0) and np.isfinite(e0) and e0 > s0):
        return []
    merged = merge_intervals(excluded)
    clean: list[tuple[float, float]] = []
    cursor = s0
    for ex_s, ex_e in merged:
        if ex_e <= cursor:
            continue
        if ex_s >= e0:
            break
        if ex_s > cursor:
            clean.append((cursor, min(ex_s, e0)))
        cursor = max(cursor, ex_e)
        if cursor >= e0:
            break
    if cursor < e0:
        clean.append((cursor, e0))
    return clean


def intersect_intervals(
    spans_a: Sequence[tuple[float, float]],
    spans_b: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Exact intersection of two interval lists."""
    a = merge_intervals(spans_a)
    b = merge_intervals(spans_b)
    i = j = 0
    out: list[tuple[float, float]] = []
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def total_interval_duration(intervals: Sequence[tuple[float, float]]) -> float:
    merged = merge_intervals(intervals)
    return float(sum(max(0.0, float(e) - float(s)) for s, e in merged))


def mask_times_to_intervals(times_s: np.ndarray, spans: Sequence[tuple[float, float]]) -> np.ndarray:
    """Vectorized O((N+M) log M) boolean mask selecting timestamps falling inside any half-open `[s, e)` span."""
    t = np.asarray(times_s, dtype=float)
    if t.size == 0 or not spans:
        return np.zeros(t.shape, dtype=bool)
    merged = merge_intervals(spans)
    if not merged:
        return np.zeros(t.shape, dtype=bool)
    starts = np.asarray([s for s, _ in merged], dtype=float)
    stops = np.asarray([e for _, e in merged], dtype=float)
    flat_t = t.ravel()
    fin = np.isfinite(flat_t)
    keep = np.zeros(flat_t.shape, dtype=bool)
    if bool(fin.any()):
        tf = flat_t[fin]
        idx = np.searchsorted(starts, tf, side="right") - 1
        valid_idx = idx >= 0
        in_span = np.zeros(tf.shape, dtype=bool)
        if bool(valid_idx.any()):
            in_span[valid_idx] = tf[valid_idx] < stops[idx[valid_idx]]
        keep[fin] = in_span
    return keep.reshape(t.shape)


def domain_masks_for_recording(
    bad_intervals: pd.DataFrame | None,
    recording_id: str,
    *,
    domain: str = "WBC",
    channel_ids: Sequence[str] | None = None,
    pad_s: float = 0.0,
    total_duration_s: float | None = None,
    clip_start_s: float = 0.0,
) -> list[tuple[float, float]]:
    """Resolve merged excluded intervals for a recording, domain, and optional contact set.

    Domain rules:
    - ``"WBC"`` (spike domain): includes ``GLOBAL`` + ``WBC`` rows.
    - ``"LFP"`` (LFP domain): includes ``GLOBAL`` + ``LFP`` rows.
    - ``"ALL"`` / ``"JOINT"`` (spike-field coupling): includes ``GLOBAL`` + ``WBC`` + ``LFP`` rows.
    Within a domain, rows with blank/NaN ``channel_id`` (or ``channel_name``) apply
    stream-wide; rows naming a channel apply only when ``channel_ids`` is ``None`` or
    contains that channel.
    """
    if bad_intervals is None or bad_intervals.empty:
        return []
    df = bad_intervals.copy()
    if "recording_id" in df.columns:
        rid_s = df["recording_id"]
        rid_vals = rid_s.astype(object).where(rid_s.notna(), "").astype(str).str.strip()
        df = df.loc[rid_vals == str(recording_id).strip()]
    if df.empty:
        return []

    dom = str(domain).strip().upper()
    allowed_streams = {
        "WBC": {"GLOBAL", "WBC", "SPIKE"},
        "SPIKE": {"GLOBAL", "WBC", "SPIKE"},
        "LFP": {"GLOBAL", "LFP"},
        "ALL": {"GLOBAL", "WBC", "SPIKE", "LFP"},
        "JOINT": {"GLOBAL", "WBC", "SPIKE", "LFP"},
    }.get(dom)
    if allowed_streams is None:
        raise ValueError(f"Unsupported mask domain {domain!r}; expected WBC, LFP, or JOINT")

    if "stream_id" in df.columns:
        st_s = df["stream_id"]
        streams = st_s.astype(object).where(st_s.notna(), "").astype(str).str.strip().str.upper()
        streams = streams.replace({"": "GLOBAL", "NAN": "GLOBAL", "NONE": "GLOBAL"})
        df = df.loc[streams.isin(allowed_streams)]
    if df.empty:
        return []

    ch_col = "channel_id" if "channel_id" in df.columns else ("channel_name" if "channel_name" in df.columns else None)
    if ch_col is not None and channel_ids is not None:
        wanted = {str(c).strip() for c in channel_ids}
        ch_s = df[ch_col]
        ch_vals = ch_s.astype(object).where(ch_s.notna(), "").astype(str).str.strip()
        df = df.loc[ch_vals.eq("") | ch_vals.isin(wanted)]
    if df.empty:
        return []

    s_col = "start_s" if "start_s" in df.columns else "segment_start_sec"
    e_col = "stop_s" if "stop_s" in df.columns else "segment_stop_sec"
    s_arr = pd.to_numeric(df[s_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    e_arr = pd.to_numeric(df[e_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(s_arr).all() and np.isfinite(e_arr).all()):
        raise ValueError(
            f"bad_intervals for recording {recording_id!r} contains non-finite {s_col}/{e_col} values."
        )
    pairs = list(zip(s_arr, e_arr))
    return pad_and_clip_intervals(pairs, pad_s=pad_s, clip_start_s=float(clip_start_s), clip_stop_s=total_duration_s)
