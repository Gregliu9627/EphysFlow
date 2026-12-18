"""Response-blind cross-contact evidence for conventional microwire recordings.

The raw spectrum and phase-transfer preview are advisory. Only conservative,
one-to-one timing overlaps can change eligibility. All waveforms, event times
and sorter outputs remain on their original clock and reference.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import fft
from scipy.signal import find_peaks

from .io import get_traces_in_uV
from .provenance import canonical_json_sha256
from .unit_overlap import (
    MIN_COUNT,
    WIRE_MIN_SPAN_S,
    WIRE_SHIFT_RATIO,
    WIRE_SHIFTS_MS,
    WIRE_TOLERANCE_S,
    screen_inputs,
    screen_pairs,
)

VERSION = 5
MIN_WINDOWS = 12
MIN_DB = 15.0
MIN_COHERENCE = 0.8
MIN_HZ = 2000.0
MAX_HZ = 8000.0
MIN_SNIPPETS = 20
PAIR_STEM = "microwire_overlaps"
SPECTRUM_STEM = "microwire_spectrum"
SPECTRUM_COLUMNS = [
    "recording_id",
    "start_s",
    "stop_s",
    "peak_hz",
    "prominence_db",
    "median_coherence",
    "band_start_hz",
    "band_stop_hz",
    "median_band_rms_uV",
]


def screen_policy():
    return dict(
        min_spikes=MIN_COUNT,
        tolerance_ms=WIRE_TOLERANCE_S * 1000,
        shifts_ms=list(WIRE_SHIFTS_MS),
        min_fraction=0.5,
        min_shift_ratio=WIRE_SHIFT_RATIO,
        min_segment_s=WIRE_MIN_SPAN_S,
        min_windows=MIN_WINDOWS,
        min_db=MIN_DB,
        min_coherence=MIN_COHERENCE,
        scan_hz=[MIN_HZ, MAX_HZ],
        min_preview_snippets=MIN_SNIPPETS,
        min_spatial_similarity=0.9,
    )


def _starts(intervals, masks, sf, frames, size, limit):
    """Stratify disjoint windows over joint clean time without stitching seams."""
    grid = np.arange(0, frames - size + 1, size, dtype=np.int64)
    spans = {m: g for m, g in intervals.groupby("mask_key")} if len(intervals) else {}
    for mask in set(masks):
        if mask not in spans:
            return grid[:0]
        inside = np.zeros(len(grid), bool)
        for iv in spans[mask].itertuples():
            inside |= (grid >= iv.analysis_start_s * sf - 1e-6) & (
                grid + size <= iv.analysis_stop_s * sf + 1e-6
            )
        grid = grid[inside]
    if len(grid) > limit:
        grid = grid[np.linspace(0, len(grid) - 1, limit, dtype=int)]
    return grid


def _peaks(z, hz, lo, hi):
    """Require both local spectral prominence and phase consistency across contacts."""
    power = np.median(np.mean(np.abs(z) ** 2, axis=0), axis=0)
    peaks = find_peaks(power)[0]
    i, j = np.triu_indices(z.shape[1], 1)
    found = []
    for k in peaks[np.argsort(-power[peaks], kind="stable")]:
        if not lo <= hz[k] <= hi or any(abs(hz[k] - p["hz"]) < 75 for p in found):
            continue
        distance = abs(hz - hz[k])
        bg = power[(distance >= 50) & (distance <= 200)]
        if not len(bg) or not power[k] > 0:
            continue
        db = 10 * np.log10(float(power[k]) / max(float(np.median(bg)), 1e-24))
        if db < MIN_DB:
            continue
        x = z[:, :, k].astype(complex)
        cov = x.T @ x.conj()
        norms = cov.diagonal().real
        denom = norms[i] * norms[j]
        c = np.divide(abs(cov[i, j]) ** 2, denom, out=np.zeros(len(i)), where=denom > 0)
        coherence = min(1.0, float(np.median(c)))
        if coherence >= MIN_COHERENCE:
            found.append(
                dict(hz=float(hz[k]), db=float(db), coherence=coherence, vector=np.linalg.eigh(cov)[1][:, -1])
            )
            if len(found) == 5:
                break
    return found


def _amplitude(y, time, hz):
    # Descriptive short-window amplitude, away from the central trough.
    estimates = []
    for a, b in [(-1, -0.4), (0.6, 1.8)]:
        mask = (time >= a) & (time < b)
        t = time[mask]
        angle = 2 * np.pi * t * hz / 1000
        model = np.column_stack([np.ones(len(t)), t, t * t, np.sin(angle), np.cos(angle)])
        estimates.append(np.linalg.norm(np.linalg.lstsq(model, y[mask], rcond=None)[0][-2:]))
    return round(float(np.mean(estimates)), 3)


def _previews(starts, folds, peaks, channels, waves, sf, trains, rows, size, center, lo, hi):
    """Estimate a shared waveform using only other contacts at prediction time.

    Each half gets complex gains from the opposite half. A random time-offset
    control uses the same clean second, the same gains and the same sample count.
    Accumulate short triggered averages before the linear Fourier projection.
    """
    pad = int(round(0.0125 * sf))
    offsets = np.arange(-int(round(0.001 * sf)), int(round(0.002 * sf)) + 1)
    t = offsets * 1000 / sf
    freq = fft.rfftfreq(2 * pad, 1 / sf)
    rng = np.random.default_rng(725)
    out = {}
    nchan = len(channels)
    frames = {
        k: np.rint(trains[k] * sf).astype(np.int64) for k, r in rows.items() if r["quality_grade"] != "D"
    }
    totals = defaultdict(lambda: np.zeros((3, len(t))))
    counts = defaultdict(int)
    for fold, trained in enumerate(peaks[::-1]):
        v = trained["vector"]
        # Constant gain is an approximation within this narrow band.
        dist = abs(freq - trained["hz"])
        filt = np.sin(np.pi / 2 * np.clip((350 - dist) / 150, 0, 1)) ** 2
        filt[(freq < lo) | (freq > hi)] = 0
        for start in starts[folds == fold]:
            end = start + size
            wave = None
            for key, ts in frames.items():
                i = channels.index(rows[key]["peak_channel_id"])
                if abs(v[i]) < 1e-6 or abs(v[i]) ** 2 > 0.8:
                    continue
                at = ts[ts.searchsorted(start + pad) : ts.searchsorted(end - pad, side="right")] - start
                if not len(at):
                    continue
                if wave is None:
                    wave = np.stack(
                        [
                            get_traces_in_uV(
                                waves[c], start_frame=int(start), end_frame=int(end), channel_ids=[c]
                            ).reshape(-1)
                            for c in channels
                        ]
                    )
                    if not np.isfinite(wave).all():
                        raise ValueError("Non-finite waveform in joint clean exposure")
                peers = np.arange(nchan) != i
                coeff = v[i] * np.conj(v[peers]) / np.sum(abs(v[peers]) ** 2)
                # Limit temporary arrays even for multi-unit bursts.
                for chunk in np.array_split(at, (len(at) + 31) // 32):
                    counts[key] += len(chunk)
                    totals[key][0] += wave[i, chunk[:, None] + offsets].sum(axis=0, dtype=float)
                    delta = rng.integers(round(0.1 * sf), round(0.4 * sf) + 1, len(chunk))
                    control = chunk + np.where(chunk < size // 2, delta, -delta)
                    for j, a in enumerate([chunk, control], 1):
                        idx = a[:, None] + np.arange(-pad, pad)
                        summ = np.stack(
                            [wave[k, idx].sum(axis=0, dtype=float) for k in np.flatnonzero(peers)]
                        )
                        pred = fft.irfft((coeff @ fft.rfft(summ)) * filt, n=2 * pad)
                        totals[key][j] += pred[pad + offsets]
    for k, total in totals.items():
        if counts[k] < MIN_SNIPPETS:
            continue
        target, pred, control = total / counts[k]
        residual = target - pred
        out[k] = dict(
            n=counts[k],
            start_ms=float(t[0]),
            stop_ms=float(t[-1]),
            original=np.round(target, 3).tolist(),
            predicted=np.round(pred, 3).tolist(),
            residual=np.round(residual, 3).tolist(),
            original_uV=_amplitude(target, t, center),
            residual_uV=_amplitude(residual, t, center),
            shifted_uV=_amplitude(target - control, t, center),
        )
    return out


def scan(rid, raw, waves, masks, intervals, trains, rows, band, native):
    channels = list(masks)
    sf = float(raw.get_sampling_frequency())
    size = int(round(sf))
    lo, hi = max(MIN_HZ, float(band[0])), min(MAX_HZ, float(band[1]), 0.45 * sf)
    info = dict(status="too few contacts", n_contacts=len(channels), windows=0, peaks=[])
    timeline = []
    if len(channels) < 3:
        return info, timeline, {}
    if len(channels) > 64 or hi - lo < 300 or sf < 10000:
        info["status"] = "outside scan limits"
        return info, timeline, {}
    frames = raw.get_num_frames(segment_index=0)
    starts = _starts(intervals, masks.values(), sf, frames, size, min(240, 3072 // len(channels)))
    info.update(windows=len(starts), scan_hz=[lo, hi])
    if len(starts) < MIN_WINDOWS:
        info["status"] = "insufficient joint clean time"
        return info, timeline, {}
    all_hz = fft.rfftfreq(size, 1 / sf)
    keep = (all_hz >= lo - 205) & (all_hz <= hi + 205)
    hz = all_hz[keep]
    taper = np.hanning(size + 1)[:-1]
    scale = np.sqrt(2 / (size * (taper @ taper)))
    z = np.empty((len(starts), len(channels), len(hz)), np.complex64)
    for j, start in enumerate(starts):
        x = get_traces_in_uV(raw, start_frame=int(start), end_frame=int(start + size), channel_ids=channels).T
        if not np.isfinite(x).all():
            raise ValueError("Non-finite raw samples in joint clean exposure")
        z[j] = fft.rfft((x - x.mean(axis=1, keepdims=True)) * taper)[:, keep] * scale
    peaks = _peaks(z, hz, lo, hi)
    if not peaks:
        info["status"] = "no shared peak detected"
        return info, timeline, {}
    info["peaks"] = [{k: p[k] for k in ("hz", "db", "coherence")} for p in peaks]
    for p in peaks:
        inside = abs(hz - p["hz"]) <= 100
        rms = np.median(np.sqrt(np.sum(abs(z[:, :, inside]) ** 2, axis=2)), axis=1)
        for start, val in zip(starts, rms):
            timeline.append(
                (
                    rid,
                    start / sf,
                    (start + size) / sf,
                    p["hz"],
                    p["db"],
                    p["coherence"],
                    hz[inside][0],
                    hz[inside][-1],
                    float(val),
                )
            )
    center = peaks[0]["hz"]
    # Preserve real positions of sampled windows. Missing time must not be interpolated.
    info["sampled_s"] = [round(float(x / sf), 3) for x in starts]
    for j, peak in enumerate(info["peaks"]):
        peak["rms"] = [round(r[-1], 3) for r in timeline[j * len(starts) : (j + 1) * len(starts)]]
    if not native:
        info["status"] = "shared peak, offline reference"
        return info, timeline, {}
    info["status"] = "shared peak, unstable halves"
    # Exclude windows straddling the split. Neither fold supplies its own gains.
    folds = np.where(starts + size <= frames / 2, 0, np.where(starts >= frames / 2, 1, -1))
    if min(np.sum(folds == f) for f in (0, 1)) < MIN_WINDOWS // 2:
        return info, timeline, {}
    halves = [_peaks(z[folds == f], hz, lo, hi) for f in (0, 1)]
    if any(not h or abs(h[0]["hz"] - center) > 150 for h in halves):
        return info, timeline, {}
    strongest = [h[0] for h in halves]
    # Consistent frequency alone cannot establish a stable spatial transfer.
    similarity = float(abs(np.vdot(strongest[0]["vector"], strongest[1]["vector"])))
    info["spatial_similarity"] = min(similarity, 1.0)
    if similarity < 0.9:
        return info, timeline, {}
    info.update(status="shared peak", training_hz=[p["hz"] for p in strongest])
    return (
        info,
        timeline,
        _previews(starts, folds, strongest, channels, waves, sf, trains, rows, size, center, lo, hi),
    )


def calibrate(metrics, spikes, intervals, policy, curation, *, raw, waves, masks, band, native):
    """Run once after all jobs, including peers absent from the human review roster."""
    from .sua_quality import grade

    if (
        policy.get("profile") != "microwire"
        or policy.get("version") != VERSION
        or policy.get("wire_screen") != screen_policy()
    ):
        raise ValueError("Invalid microwire policy")
    if metrics.empty:
        if len(spikes):
            raise ValueError("Microwire spikes without units")
        rid = intervals.recording_id.iat[0] if len(intervals) else ""
        rows, trains, spans = {}, {}, {}
    else:
        rid, rows, trains, spans = screen_inputs(metrics, spikes, intervals)
    contacts = {k: r["peak_channel_id"] for k, r in rows.items()}
    if any(masks.get(c) != rows[k]["mask_key"] for k, c in contacts.items()):
        raise ValueError("Wrong contact mask for microwire evidence")
    pairs = screen_pairs(rid, trains, spans, wire_contacts=contacts)
    pairs["above_shifts"] = (pairs.hits >= WIRE_SHIFT_RATIO * pairs.shift_max).astype(bool)
    peers = defaultdict(list)
    for p in pairs.itertuples():
        for a, b, n, m in (
            (p.unit_key_a, p.unit_key_b, p.n_a, p.n_b),
            (p.unit_key_b, p.unit_key_a, p.n_b, p.n_a),
        ):
            peers[a].append(
                dict(
                    key=b,
                    peak=str(contacts[b]),
                    unit_id=str(rows[b]["unit_id"]),
                    n=n,
                    n_peer=m,
                    hits=p.hits,
                    shift_median=p.shift_median,
                    shift_max=p.shift_max,
                    above_shifts=p.above_shifts,
                    duration=p.common_duration_s,
                )
            )
    info, timeline, previews = scan(rid, raw, waves, masks, intervals, trains, rows, band, native)
    digest = canonical_json_sha256(policy)
    for k, r in rows.items():
        evidence = json.loads(r["review_evidence_json"])
        evidence["wire"] = dict(**info, overlaps=peers[k], preview=previews.get(k))
        r.update(
            quality_policy_sha256=digest,
            quality_version=VERSION,
            wire_target_alert=any(d["above_shifts"] and 2 * d["hits"] >= d["n"] for d in peers[k]),
            wire_peer_alert=any(d["above_shifts"] and 2 * d["hits"] >= d["n_peer"] for d in peers[k]),
            wire_shared_peak=bool(info["peaks"]),
            wire_scan_status=info["status"],
            review_evidence_json=json.dumps(evidence, separators=(",", ":"), allow_nan=False),
        )
        r["quality_grade"], r["grade_reason"] = grade(r, policy, curation)
    result = pd.DataFrame(list(rows.values())) if rows else metrics.copy()
    return result, pairs, pd.DataFrame(timeline, columns=SPECTRUM_COLUMNS), info


def write_diagnostics(folder, pairs, spectrum, info):
    from .contracts import write_table_pair
    from .provenance import full_sha256

    paths = []
    for stem, frame in [(PAIR_STEM, pairs), (SPECTRUM_STEM, spectrum)]:
        paths.extend(write_table_pair(folder, stem, frame))
    paths.extend(
        folder / (stem + ".parquet")
        for stem in (
            "quality_metrics_automatic",
            "sorted_spikes_raw",
            "clean_interval_map",
            "waveform_templates",
        )
    )
    summary = {k: v for k, v in info.items() if k not in ("sampled_s", "peaks")}
    summary["peaks"] = [{k: v for k, v in peak.items() if k != "rms"} for peak in info["peaks"]]
    return dict(
        quality_outputs_sha256={p.name: full_sha256(p) for p in paths},
        wire_pairs=len(pairs),
        wire_above_shifts=int(pairs.above_shifts.sum()),
        wire_scan=summary,
    )
