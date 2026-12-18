"""Response-blind screen for complementary clusters. Never a merge classifier."""

from __future__ import annotations

from itertools import combinations
import json

import numpy as np

from .sua_quality import _segments, lag_histogram

# Explicit review heuristics, not p-values. A flat global-rate null alone is
# unsafe for alternating units. Require local activity. Report low information in the flanks separately.
POLICY = dict(
    version=1,
    min_spikes=50,
    min_cosine=0.85,
    min_footprint=0.85,
    max_alignment_ms=0.10,
    center_ms=2.0,
    flank_ms=[4.0, 24.0],
    local_bin_s=1.0,
    min_expected=8.0,
    max_fraction=0.20,
    max_pooled_isi_fraction=0.01,
    duplicate_ms=0.5,
)


def _cosine(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip((a * b).sum() / denom, -1, 1)) if denom else -1.0


def _wave(row):
    data = json.loads(row.review_evidence_json)
    ids = list(map(str, data.get("channel_ids", [])))
    x = np.asarray(data.get("wave", []), float)
    if not ids or str(row.peak_channel_id) not in ids:
        return None
    if (
        len(set(ids)) != len(ids)
        or x.ndim != 2
        or x.shape[0] != len(ids)
        or x.shape[1] < 4
        or not np.isfinite(x).all()
    ):
        raise ValueError("Malformed spatial waveforms for split review")
    left, right = map(float, data["t_ms"])
    if not np.isfinite([left, right]).all() or left >= right:
        raise ValueError("Invalid waveform time axis")
    return dict(zip(ids, x)), (left, right)


def _similarity(a, b, peaks):
    x, tx = a
    y, ty = b
    shared = sorted(x.keys() & y.keys())
    if tx != ty or not peaks.issubset(shared) or len(shared) < min(2, max(len(x), len(y))):
        return None
    u = np.stack([x[k] for k in shared])
    v = np.stack([y[k] for k in shared])
    if u.shape != v.shape:
        return None
    footprint = _cosine(np.ptp(u, axis=1), np.ptp(v, axis=1))
    if footprint < POLICY["min_footprint"]:
        return None
    dt = (tx[1] - tx[0]) / (u.shape[1] - 1)
    limit = min(int(POLICY["max_alignment_ms"] / dt + 0.001), u.shape[1] // 4)
    # Trim without circular wrapping. Never shift actual spike times.
    n = u.shape[1]
    score, lag = max(
        (
            (_cosine(u[:, max(0, -k) : min(n, n - k)], v[:, max(0, k) : min(n, n + k)]), k)
            for k in range(-limit, limit + 1)
        ),
        key=lambda z: (z[0], -abs(z[1])),
    )
    if score < POLICY["min_cosine"]:
        return None
    return dict(
        cosine=round(score, 6), alignment_ms=round(lag * dt, 6), footprint=round(footprint, 6), shared=shared
    )


def _timing(x, y, spans):
    center = POLICY["center_ms"] / 1000
    # At long absolute times a nominal 2 ms lag can round below 2 ms. Use a
    # small clock-scaled roundoff bound, far below one acquisition sample.
    eps = 8 * np.spacing(max(1.0, max(stop for _, stop in spans)))
    local = 0.0
    short = total = 0
    # For two uniform trains in a bin of duration d, P(|dt| < h)=2h/d-(h/d)^2.
    for (start, stop), a, b in zip(spans, _segments(x, spans), _segments(y, spans)):
        width = POLICY["local_bin_s"]
        bins = max(1, int(np.ceil((stop - start) / width)))
        # Only occupied bins matter. Avoid allocating a dense array for long gaps.
        ia, na = np.unique(np.minimum(((a - start) / width).astype(int), bins - 1), return_counts=True)
        ib, nb = np.unique(np.minimum(((b - start) / width).astype(int), bins - 1), return_counts=True)
        ix, ii, jj = np.intersect1d(ia, ib, assume_unique=True, return_indices=True)
        duration = np.minimum(width, (stop - start) - ix * width)
        f = np.minimum(1, center / duration)
        local += float(np.sum(na[ii] * nb[jj] * (2 * f - f * f)))
        isi = np.diff(np.sort(np.r_[a, b]))
        short += int((isi < center - eps).sum())
        total += len(isi)
        tol = POLICY["duplicate_ms"] / 1000 + eps
        if np.any(np.searchsorted(b, a - tol) != np.searchsorted(b, a + tol, side="right")):
            return None
    if not total or local < POLICY["min_expected"] or short / total > POLICY["max_pooled_isi_fraction"]:
        return None

    # Use the same symmetric, open boundary for the central window in both directions.
    def nclose(h):
        h -= eps
        return sum(
            int((np.searchsorted(b, a + h) - np.searchsorted(b, a - h, side="right")).sum())
            for a, b in zip(_segments(x, spans), _segments(y, spans))
        )

    lo, hi = np.asarray(POLICY["flank_ms"]) / 1000
    observed = nclose(center)
    flanks = (nclose(hi) - nclose(lo)) * center / (hi - lo)
    expected = min(local, flanks)
    # A broad trough can suppress both the center and the 4–24 ms bins.
    # With weak flanks, only display an advisory if the entire pooled train
    # has zero short ISIs. Do not label that as a measured narrow trough.
    weak = flanks < POLICY["min_expected"]
    if (weak and (observed or short)) or observed > expected * POLICY["max_fraction"]:
        return None
    return dict(
        weak_flanks=bool(weak),
        observed=observed,
        expected_local=round(local, 4),
        expected_flank=round(float(flanks), 4),
        pooled_short=short,
        pooled_isi=total,
        ccg=lag_histogram(x, y, spans),
    )


def screen(metrics, spikes, intervals):
    """Work only within one recording and one sorting job, in its disjoint clean spans."""
    if metrics.empty or not {"review_evidence_json", "quality_grade"} <= set(metrics):
        return []
    if not metrics.unit_key.is_unique or metrics.recording_id.nunique(dropna=False) != 1:
        raise ValueError("Split review requires a single recording and unique unit keys")
    rid = str(metrics.recording_id.iat[0])
    use = metrics.loc[metrics.quality_grade.isin(["A", "B"]) & (metrics.num_spikes >= POLICY["min_spikes"])]
    if len(use) < 2:
        return []
    if (
        not intervals.recording_id.astype(str).eq(rid).all()
        or not spikes.recording_id.astype(str).eq(rid).all()
    ):
        raise ValueError("Cross-recording split evidence")
    by_key = {str(k): g for k, g in spikes.groupby("unit_key", sort=False)}
    found = []
    for mask, group in use.groupby("mask_key", sort=False):
        if len(group) < 2:
            continue
        iv = intervals[intervals.mask_key == mask].sort_values("analysis_start_s")
        spans = list(zip(iv.analysis_start_s, iv.analysis_stop_s))
        if (
            not spans
            or not np.isfinite(spans).all()
            or any(a >= b for a, b in spans)
            or any(v[1] > w[0] for v, w in zip(spans, spans[1:]))
        ):
            raise ValueError("Invalid clean spans for split review")
        rows = {str(r.unit_key): r for r in group.itertuples()}
        waves = {}
        trains = {}
        for key, row in rows.items():
            g = by_key.get(key)
            if g is None or not g.mask_key.eq(mask).all():
                raise ValueError("Wrong spike mask in split review")
            t = np.sort(g.time_s.to_numpy(float))
            if len(t) != row.num_spikes or sum(map(len, _segments(t, spans))) != len(t):
                raise ValueError("Invalid spike exposure for split review")
            trains[key] = t
            waves[key] = _wave(row)
        for ka, kb in combinations(sorted(rows), 2):
            if not waves[ka] or not waves[kb]:
                continue
            peaks = {str(rows[k].peak_channel_id) for k in (ka, kb)}
            sim = _similarity(waves[ka], waves[kb], peaks)
            if sim:
                timing = _timing(trains[ka], trains[kb], spans)
                if timing:
                    found.append(
                        dict(
                            recording_id=rid,
                            mask_key=str(mask),
                            unit_key_a=ka,
                            unit_key_b=kb,
                            **sim,
                            **timing,
                        )
                    )
    return sorted(found, key=lambda d: (d["unit_key_a"], d["unit_key_b"]))
