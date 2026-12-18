"""Benchmarks on complete or partial ground truth. No curation or biological inference."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def count_matches(a, b, tolerance):
    """Maximum-cardinality, one-to-one timing matches for ordered timestamps."""
    i = j = n = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j] - tolerance:
            i += 1
        elif b[j] < a[i] - tolerance:
            j += 1
        else:
            n += 1
            i += 1
            j += 1
    return n


def compare_trains(reference, sorted_trains, clean_spans, tolerance_s=0.0005, overlap=0.20):
    """Assign by Jaccard on common spans. Do not count unrelated units as false positives.

    A possible split means >=2 clusters recover >=overlap of one reference each.
    A possible merge means one assigned cluster recovers >=overlap of multiple references.
    Partial labels necessarily miss some merges.
    """
    spans = sorted(clean_spans)
    if (
        not spans
        or any(not np.isfinite([s, e]).all() or e <= s for s, e in spans)
        or any(a[1] > b[0] for a, b in zip(spans, spans[1:]))
    ):
        raise ValueError("Supply disjoint observable spans.")
    if not np.isfinite(tolerance_s) or tolerance_s <= 0 or not 0 < overlap <= 1 or not reference:
        raise ValueError("Invalid benchmark inputs.")

    def split(times):
        t = np.sort(np.asarray(times, dtype=float))
        if t.ndim != 1 or not np.isfinite(t).all():
            raise ValueError("Nonfinite or invalid timestamps")
        return [t[np.searchsorted(t, s) : np.searchsorted(t, e)] for s, e in spans]

    refs = [split(t) for t in reference.values()]
    outs = [split(t) for t in sorted_trains.values()]
    n = np.array([sum(map(len, x)) for x in refs])
    if (n == 0).any():
        raise ValueError("Reference has no observable spikes.")
    m = np.array([sum(map(len, y)) for y in outs])
    matches = np.zeros((len(refs), len(outs)), dtype=int)
    for i, x in enumerate(refs):
        for j, y in enumerate(outs):
            matches[i, j] = sum(count_matches(a, b, tolerance_s) for a, b in zip(x, y))
    jaccard = matches / (n[:, None] + m[None, :] - matches)
    assignment = dict(zip(*linear_sum_assignment(-jaccard)))
    substantial = matches >= n[:, None] * overlap
    rows = []
    keys = list(sorted_trains)
    for i, k in enumerate(reference):
        j = assignment.get(i)
        matched = j is not None and matches[i, j] > 0
        tp = int(matches[i, j]) if matched else 0
        nt = int(m[j]) if matched else 0
        rows.append(
            dict(
                reference_id=k,
                unit_id=keys[j] if matched else None,
                true_spikes=n[i],
                cluster_spikes=nt,
                matched=tp,
                false_positive=nt - tp,
                missed=n[i] - tp,
                precision=tp / nt if nt else np.nan,
                recall=tp / n[i],
                f1=2 * tp / (nt + n[i]),
                contamination=1 - tp / nt if nt else np.nan,
                miss_rate=1 - tp / n[i],
                possible_split=bool(substantial[i].sum() >= 2),
                possible_merge=bool(substantial[:, j].sum() >= 2) if matched and len(refs) > 1 else None,
                tolerance_ms=tolerance_s * 1000,
            )
        )
    return pd.DataFrame(rows)
