"""Response-blind, recording-wide coincidence screen for simultaneous units."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .sorting_benchmark import count_matches

MIN_COUNT = 50
TOLERANCE_S = 0.0005
SHIFT_MS = (-80, -60, -40, -20, 20, 40, 60, 80)
WIRE_SHIFTS_MS = (-79.5, -61.75, -37.25, -20.5, 20.5, 37.25, 61.75, 79.5)
WIRE_TOLERANCE_S = 0.0001
WIRE_MIN_SPAN_S = 0.2
WIRE_SHIFT_RATIO = 2
PAIR_COLUMNS = [
    "recording_id",
    "unit_key_a",
    "unit_key_b",
    "n_a",
    "n_b",
    "hits",
    "fraction_a",
    "fraction_b",
    "shift_median",
    "shift_max",
    "common_duration_s",
]


def _candidates(keys, trains, minimum, same_mask):
    """Upper bound by counting all spike pairs in same/adjacent 1 ms bins.

    Exact matches are a subset. Work in 30 s blocks with a forward bin at each
    join. Counts across gaps only loosen the bound. Never use binned hits to grade.
    """
    if len(keys) < 16:
        yield from combinations(keys, 2)
        return
    n = len(keys)
    bound = np.zeros((n, n), dtype=np.int64)
    arrays = [trains[k] for k in keys]
    first = int(min(a[0] for a in arrays) * 1000)
    last = int(max(a[-1] for a in arrays) * 1000)
    for start in range(first, last + 1, 30000):
        # Floor absolute times, never subtract a block origin before binning.
        offsets = []
        for a in arrays:
            lo, hi = np.searchsorted(a, [(start - 1) / 1000, (start + 30002) / 1000])
            idx = np.floor(a[lo:hi] * 1000).astype(np.int64) - start
            offsets.append(idx[(idx >= 0) & (idx <= 30000)])
        bins = np.concatenate(offsets)
        matrix = csr_matrix(
            (np.ones(len(bins), dtype=np.int64), bins, np.cumsum([0, *map(len, offsets)])), shape=(n, 30001)
        )
        now = matrix[:, :-1]
        adjacent = (now @ matrix[:, 1:].T).toarray()
        bound += (now @ now.T).toarray() + adjacent + adjacent.T
    for i, j in combinations(range(n), 2):
        required = min(len(arrays[i]), len(arrays[j])) if same_mask else minimum
        if 2 * bound[i, j] >= required:
            yield keys[i], keys[j]


def _common(a, b):
    """Intersect half-open spans without joining even touching segment boundaries."""
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            yield lo, hi
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1


def _within(t, lo, hi):
    return t[t.searchsorted(lo) : t.searchsorted(hi)]


def _circular_control(x, y, lo, hi, ms, eps):
    # Preserve both counts and each segment's exposure, without wrapping a gap.
    shifted = lo + np.remainder((y - lo) + ms / 1000, hi - lo)
    return count_matches(x, np.sort(shifted), eps)


def screen_pairs(recording_id, trains, spans, *, minimum=MIN_COUNT, wire_contacts=None):
    """All pairs on shared clean exposure. Use full unit keys, never cluster IDs across jobs."""
    if minimum < 2:
        raise ValueError("At least two spikes are required for the overlap screen")
    wire = wire_contacts is not None
    data = {}
    intervals = {}
    for key, values in trains.items():
        t = np.asarray(values, dtype=float)
        iv = tuple((float(a), float(b)) for a, b in spans[key])
        if (
            t.ndim != 1
            or not np.isfinite(t).all()
            or np.any(t[1:] < t[:-1])
            or any(not np.isfinite([a, b]).all() or a < 0 or a >= b for a, b in iv)
            or any(a[1] > b[0] for a, b in zip(iv, iv[1:]))
        ):
            raise ValueError(f"Invalid clean spike train or spans for {key}")
        if len(t) >= minimum:
            data[key] = t
            # Prune on the eligible denominator even when all masks are the same.
            intervals[key] = tuple((a, b) for a, b in iv if b - a >= WIRE_MIN_SPAN_S) if wire else iv
    # Filter outside-span events before using train sizes for the sparse pruning bound.
    same = len(set(intervals.values())) == 1
    if same:
        for key, t in data.items():
            iv = intervals[key]
            pieces = [_within(t, lo, hi) for lo, hi in iv]
            if sum(map(len, pieces)) != len(t):
                data[key] = np.concatenate(pieces) if pieces else np.empty(0)
    keys = sorted(k for k, v in data.items() if len(v) >= minimum)
    rows = []
    for a, b in _candidates(keys, data, minimum, same):
        if wire and wire_contacts[a] == wire_contacts[b]:
            continue
        common = list(_common(intervals[a], intervals[b]))
        if wire:
            # Do not grade coincidences in fragments shorter than two control lags.
            common = [(lo, hi) for lo, hi in common if hi - lo >= WIRE_MIN_SPAN_S]
        segments = [(_within(data[a], lo, hi), _within(data[b], lo, hi), lo, hi) for lo, hi in common]
        n = sum(len(x) for x, _, _, _ in segments)
        m = sum(len(y) for _, y, _, _ in segments)
        if min(n, m) < minimum:
            continue
        # Include exactly-on-boundary integer samples.
        eps = (WIRE_TOLERANCE_S if wire else TOLERANCE_S) + max(1e-12, 4 * np.spacing(common[-1][1]))
        hits = sum(count_matches(x, y, eps) for x, y, _, _ in segments)
        if 2 * hits < min(n, m):
            continue
        if wire:
            shifts = [
                sum(_circular_control(x, y, lo, hi, ms, eps) for x, y, lo, hi in segments)
                for ms in WIRE_SHIFTS_MS
            ]
        else:
            shifts = [
                sum(count_matches(x, _within(y + ms / 1000, lo, hi), eps) for x, y, lo, hi in segments)
                for ms in SHIFT_MS
            ]
        rows.append(
            (
                recording_id,
                a,
                b,
                n,
                m,
                hits,
                hits / n,
                hits / m,
                float(np.median(shifts)),
                max(shifts),
                sum(hi - lo for lo, hi in common),
            )
        )
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def screen_inputs(metrics, spikes, intervals):
    """Validate exposure and unit identity before comparing independent sorting jobs."""
    if metrics.recording_id.nunique(dropna=False) != 1 or not metrics.unit_key.is_unique:
        raise ValueError("Expected one recording with unique unit keys")
    rid = metrics.recording_id.iloc[0]
    if (
        not set(spikes.recording_id) <= {rid}
        or not set(intervals.recording_id) <= {rid}
        or not set(spikes.unit_key) <= set(metrics.unit_key)
    ):
        raise ValueError("Mismatched recording or unit roster")
    masks = metrics.set_index("unit_key").mask_key
    if not spikes.mask_key.eq(spikes.unit_key.map(masks)).all():
        raise ValueError("Mismatched spike masks")
    clean = {
        mask: list(zip(g.analysis_start_s, g.analysis_stop_s))
        for mask, g in intervals.sort_values("analysis_start_s").groupby("mask_key")
    }
    if not set(masks) <= clean.keys():
        raise ValueError("Missing clean intervals for a sorted unit")
    spans = {k: clean[mask] for k, mask in masks.items()}
    trains = {k: np.sort(g.time_s.to_numpy(float)) for k, g in spikes.groupby("unit_key")}
    rows = {row["unit_key"]: row for row in metrics.to_dict("records")}
    for k, row in rows.items():
        train = trains.setdefault(k, np.empty(0))
        count = sum(train.searchsorted(b) - train.searchsorted(a) for a, b in spans[k])
        duration = sum(b - a for a, b in spans[k])
        if (
            not np.isfinite(train).all()
            or count != row["num_spikes"]
            or count != len(train)
            or not np.isclose(duration, row["clean_duration_s"], rtol=0, atol=1e-7)
        ):
            raise ValueError(f"Invalid clean exposure or spike count for {k}")
    return rid, rows, trains, spans
