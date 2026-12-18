"""Hardware-specific, response-blind SUA triage and evidence on observable spans."""

from __future__ import annotations

import json
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import gammaincinv

POLICY_VERSION = 2
NEUROPIXELS_VERSION = 4
DEFAULTS = dict(
    profile="hardware",
    contamination_limit=0.10,
    confidence=0.90,
    min_local_separation=0.90,
    min_active_fraction=0.80,
    max_amplitude_fold=2.0,
)


def quality_policy(electrode_type: str, config: Mapping[str, Any]) -> dict:
    q = {**DEFAULTS, **config}
    profile = q["profile"]
    if profile not in ("hardware", "neuropixels") or (
        profile == "neuropixels" and electrode_type != "silicon_probe"
    ):
        raise ValueError("Neuropixels quality profile requires declared silicon_probe hardware.")
    q["profile"] = electrode_type if profile == "hardware" else profile
    for key in (
        "contamination_limit",
        "confidence",
        "min_local_separation",
        "min_active_fraction",
        "max_amplitude_fold",
    ):
        x = float(q[key])
        if not np.isfinite(x) or not (x > 1 if key == "max_amplitude_fold" else 0 < x < 1):
            raise ValueError(f"Invalid quality.{key}")
        q[key] = x
    from .neuropixels_qc import adc_mode
    mode = adc_mode(q)
    if mode:
        return dict(q, version=NEUROPIXELS_VERSION, neuropixels_adc_mode=mode)
    q.pop("neuropixels_adc_mode", None)
    if q["profile"] == "microwire":
        from .microwire import VERSION, screen_policy
        return dict(q, version=VERSION, wire_screen=screen_policy())
    return dict(q, version=3 if q["profile"] == "single" else POLICY_VERSION)


def _segments(times, spans):
    for start, stop in spans:
        lo, hi = np.searchsorted(times, (start, stop))
        yield times[lo:hi]


def lag_histogram(times, other, spans, *, autocorrelation=False, bin_s=0.0005):
    """Ordered pairs in 100 bins around zero (default ±25 ms). Exclude only the diagonal."""
    if not np.isfinite(bin_s) or bin_s <= 0:
        raise ValueError("Expected a finite positive lag bin size")
    edges = np.arange(-50, 51) * bin_s
    result = np.zeros(100, dtype=np.int64)
    for x, y in zip(_segments(times, spans), _segments(other, spans)):
        if not len(x) or not len(y):
            continue
        for start in range(0, len(x), 4096):
            a = x[start : start + 4096]
            lo, hi = np.searchsorted(y, [a + edges[0], a + edges[-1]])
            counts = hi - lo
            # Bound memory for exceptionally dense runs.
            if counts.sum() > 500_000:
                for t in a:
                    result += np.diff(np.searchsorted(y, t + edges))
            else:
                idx = np.repeat(lo - np.cumsum(counts) + counts, counts) + np.arange(counts.sum())
                result += np.histogram(y[idx] - np.repeat(a, counts), bins=edges)[0]
        if autocorrelation:
            result[50] -= len(x)
    return result.tolist()


def refractory_evidence(times, spans, censored_ms, policy):
    """Sliding Poisson screen, with a union bound across four predeclared windows.

    All within-span forward pairs count (including simultaneous spikes).
    Subtract configured dead time from exposure only. A confidence limit is
    model-based and is not a posterior probability of single-unit identity.
    """
    periods = np.array([1.0, 1.5, 2.0, 2.5]) / 1000
    dead = max(0.0, censored_ms / 1000)
    periods = periods[periods > dead]
    counts = np.zeros(len(periods), dtype=np.int64)
    n = 0
    duration = sum(e - b for b, e in spans)
    for seg in _segments(times, spans):
        n += len(seg)
        for j, window in enumerate(periods):
            counts[j] += (np.searchsorted(seg, seg + window) - np.arange(len(seg)) - 1).sum()
    result = dict(
        rp_status="insufficient",
        rp_upper=np.nan,
        rp_window_ms=np.nan,
        rp_pairs=None,
        rp_confidence=policy["confidence"],
        rp_limit=policy["contamination_limit"],
    )
    result.update(rp_censored_ms=float(dead*1000), rp_min_spikes=None, rp_min_rate_hz=np.nan)
    if duration <= 0 or not len(periods):
        return result
    # Integrate the triangular opportunity function within each clean segment.
    opportunity = sum(
        np.maximum(0.0, (e - b) - dead) ** 2 - np.maximum(0.0, (e - b) - periods) ** 2 for b, e in spans
    )
    if not np.any(opportunity > 0):
        return result
    alpha = (1.0 - policy["confidence"]) / len(periods)
    # Minimum sample size if every window had zero pairs. Use actual disjoint spans.
    needed = -np.log(alpha) * duration**2 / (opportunity.max() * policy["contamination_limit"])
    minimum = int(np.ceil((1 + np.sqrt(1 + 4 * needed)) / 2))
    result.update(rp_min_spikes=minimum, rp_min_rate_hz=float(minimum/duration))
    if n < 2:
        return result
    exposure = opportunity * n * (n - 1) / duration**2
    p = 1.0 - alpha
    upper = np.divide(
        gammaincinv(counts + 1, p), exposure, out=np.full(len(periods), np.inf), where=exposure > 0
    )
    j = int(np.argmin(upper))
    if upper[j] <= policy["contamination_limit"]:
        result["rp_status"] = "supported"
    elif n >= minimum:
        result["rp_status"] = "not_supported"
    result.update(rp_upper=float(upper[j]), rp_window_ms=float(periods[j] * 1000), rp_pairs=int(counts[j]))
    return result


def _sample(x, n):
    return x[np.linspace(0, len(x) - 1, min(n, len(x)), dtype=int)]


def local_competition(uid, waveforms):
    """Worst balanced leave-one-out 5-neighbor purity among three closest mean templates."""
    target = waveforms[uid]
    if len(target) < 20:
        return {}
    mu = target.mean(axis=0)
    others = sorted(
        (float(np.linalg.norm(v.mean(axis=0) - mu)), str(k), k)
        for k, v in waveforms.items()
        if k != uid and len(v) >= 20
    )
    worst = {}
    for _, _, other in others[:3]:
        n = min(128, len(target), len(waveforms[other]))
        x = np.vstack([_sample(target, n), _sample(waveforms[other], n)]).astype(float)
        x -= x.mean(axis=0)
        if not np.isfinite(x).all():
            continue
        values, vectors = np.linalg.eigh(x @ x.T)
        scores = vectors[:, -6:] * np.sqrt(np.maximum(0, values[-6:]))
        d = cdist(scores, scores)
        np.fill_diagonal(d, np.inf)
        nearest = np.argpartition(d, 4, axis=1)[:, :5]
        same = (nearest < n) == (np.arange(2 * n)[:, None] < n)
        purity = float(same.mean())
        if not worst or purity < worst["score"]:
            worst = dict(score=purity, other=str(other), pc=scores[:, -1:-3:-1].round(3).tolist())
    return worst


def temporal_evidence(times, spans, snippet_s, amplitudes):
    """Ten equal bins on the recording clock, with exact clean exposure per bin."""
    edges = np.linspace(0, max(e for _, e in spans), 11)
    exposure = sum(np.maximum(0, np.minimum(e, edges[1:]) - np.maximum(b, edges[:-1])) for b, e in spans)
    counts = np.histogram(times, bins=edges)[0]
    valid = exposure > 0
    rates = [float(n / t) if t > 0 else None for n, t in zip(counts, exposure)]
    groups = np.searchsorted(edges[1:], snippet_s, side="right")
    medians = [
        float(np.median(amplitudes[groups == i])) if np.sum(groups == i) >= 3 else None for i in range(10)
    ]
    good = [v for v in medians if v is not None]
    fold = max(good) / min(good) if len(good) >= 4 and min(good) > 0 else np.nan
    active = float(np.mean(counts[valid] > 0)) if valid.any() else np.nan
    return active, fold, dict(rates=rates, amplitudes=medians, duration=float(edges[-1]))


def duplicate_evidence(times, other, spans):
    """Distinguish a largely redundant target from a much smaller coincident neighbor."""
    from .sorting_benchmark import count_matches

    n = sum(count_matches(a, b, .0005) for a, b in zip(_segments(times, spans), _segments(other, spans)))
    f = n / len(times) if len(times) else 0.
    g = n / len(other) if len(other) else 0.
    return dict(duplicate_alert=f >= .5, peer_overlap_alert=g >= .5, overlap_target=f, overlap_peer=g)


def grade(row, policy, curation):
    """A is eligible for primary analyses only after review. B is sensitivity-only."""
    if row["auto_tier"] == "excluded":
        return "D", "below eligibility floor"
    reasons = []
    if row.get("kilosort_label") in {"mua", "noise"}:
        reasons.append("sorter flag")
    if row["isi_violation_fraction"] > 0.02 or row["isi_violations_ratio"] > 0.5:
        reasons.append("refractory warning")
    if row.get("wire_target_alert", False):
        reasons.append("cross-contact coincidence")
    if row.get("duplicate_alert", False):
        reasons.append("near-coincident cluster")
    if reasons:
        return "C", ", ".join(reasons)
    if row.get("wire_peer_alert", False):
        reasons.append("smaller cross-contact peer")
    if row.get("peer_overlap_alert", False):
        reasons.append("smaller coincident neighbor")
    if row["rp_status"] != "supported":
        reasons.append("RP " + row["rp_status"])
    if not row["snr"] >= curation.get("strict_min_snr", 3.0):
        reasons.append("SNR")
    if not row["amplitude_cutoff"] <= curation.get("strict_max_amplitude_cutoff", 0.10):
        reasons.append("amplitude cutoff")
    if (
        not row["active_fraction"] >= policy["min_active_fraction"]
        or not row["amplitude_fold"] <= policy["max_amplitude_fold"]
    ):
        reasons.append("stability")
    if not row["waveform_metric_valid"]:
        reasons.append("waveform QC")
    if not row["isi_violations_ratio"] <= curation.get("strict_max_isi_violation_ratio", 0.2):
        reasons.append("ISI ratio")
    profile = policy["profile"]
    if profile in {"silicon_probe", "neuropixels", "tetrode"}:
        if not row["local_separation"] >= policy["min_local_separation"]:
            reasons.append("local separation")
        if profile == "tetrode" and row["n_spatial_contacts"] != 4:
            reasons.append("incomplete tetrode")
        if profile != "tetrode" and (not row["physical_geometry"] or row["n_spatial_contacts"] < 2):
            reasons.append("spatial evidence")
        if profile == "neuropixels":
            if row["sorter_name"] == "kilosort4" and row.get("kilosort_label") != "good":
                reasons.append("KS label unavailable")
            if not row["footprint_similarity"] >= 0.90:
                reasons.append("spatial stability")
    else:
        multiple = row["n_spatial_contacts"] > 1
        if (multiple or profile not in {"single", "microwire"}) and row["auto_tier"] != "strict_sua":
            reasons.append("legacy isolation")
        if profile in {"single", "microwire"}:
            score = row["local_separation"]
            if (multiple or np.isfinite(score)) and not score >= policy["min_local_separation"]:
                reasons.append("competing waveform" if np.isfinite(score) else "local separation unavailable")
    return ("B", ", ".join(reasons)) if reasons else ("A", "passes profile checks")


def enrich(metrics, evidence, trains, spans, policy, curation, dead_ms, labels, physical, *, defer_screen=False):
    rows = []
    for row in metrics.to_dict("records"):
        uid = str(row["unit_id"])
        t = trains[uid]
        info = dict(evidence.get(uid, {}))
        pair = info.pop("pair", {})
        peer = pair.get("other", "")
        row.update(
            quality_profile=policy["profile"],
            quality_version=policy["version"],
            kilosort_label=labels.get(uid, ""),
            local_separation=pair.get("score", np.nan),
            competing_unit=peer,
            physical_geometry=physical,
            n_spatial_contacts=len(info.get("wave", [])),
            footprint_similarity=info.pop("similarity", np.nan),
            active_fraction=info.pop("active", np.nan),
            amplitude_fold=info.pop("fold", np.nan),
        )
        if policy["profile"] != "neuropixels":
            row.update(refractory_evidence(t, spans, dead_ms, policy))
        row.update(duplicate_alert=False, peer_overlap_alert=False, overlap_target=np.nan, overlap_peer=np.nan)
        if row["auto_tier"] != "excluded":
            info["acg"] = lag_histogram(t, t, spans, autocorrelation=True)
            if peer:
                info["ccg"] = lag_histogram(t, trains[peer], spans)
                info["pc"] = pair["pc"]
                row.update(duplicate_evidence(t, trains[peer], spans))
        if policy["profile"] != "neuropixels":
            row["quality_grade"], row["grade_reason"] = grade(row, policy, curation)
        row["review_evidence_json"] = json.dumps(info, separators=(",", ":"), allow_nan=False)
        rows.append(row)
    if rows and policy["profile"] == "neuropixels" and not defer_screen:
        from .neuropixels import apply_screen

        by_key = {r["unit_key"]: r for r in rows}
        return apply_screen(rows[0]["recording_id"], by_key,
                            {k: trains[str(r["unit_id"])] for k, r in by_key.items()},
                            dict.fromkeys(by_key, spans), policy, curation, dead_ms)[0]
    return pd.DataFrame(rows)
