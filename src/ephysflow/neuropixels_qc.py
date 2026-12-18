"""Sampled Neuropixels AP diagnostics. Only raw integer ADC evidence can relax the repeat gate."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch


def adc_mode(quality):
    mode = quality.get("neuropixels_adc_mode", "audit")
    if mode not in ("audit", "guarded"):
        raise ValueError("quality.neuropixels_adc_mode must be audit or guarded")
    if quality.get("profile") != "neuropixels":
        if mode != "audit":
            raise ValueError("Guarded ADC selection requires quality.profile=neuropixels")
        return None
    return mode


def effective_qc(cfg):
    """Include profile-dependent processing in cache keys without changing other profiles."""
    out = dict(cfg.get("qc") or {})
    mode = adc_mode(cfg.get("quality") or {})
    if mode:
        out.update(neuropixels_adc_mode=mode, neuropixels_qc_version=1)
    return out


def contact_geometry(frame, rid):
    """Resolve AP geometry with optional shank IDs. No local estimate for ambiguous coordinates."""
    if frame is None or frame.empty or not {"channel_id", "x_um", "y_um"} <= set(frame):
        return {}
    xy = {}
    priorities = {}
    for row in frame.astype(object).where(frame.notna(), "").to_dict("records"):
        rec = str(row.get("recording_id", "")).strip()
        stream = str(row.get("stream_id", "")).strip().upper()
        if rec not in ("", str(rid)) or stream not in ("", "WBC"):
            continue
        key = str(row["channel_id"]).strip()
        rank = (bool(rec), bool(stream))
        if priorities.get(key, ()) > rank:
            continue
        try:
            coords = (float(row["x_um"]), float(row["y_um"]))
        except (ValueError, TypeError):
            continue
        if not np.isfinite(coords).all():
            continue
        point = (*coords, str(row.get("shank_id", "")).strip())
        if priorities.get(key) == rank and xy.get(key) != point:
            point = None
        xy[key] = point
        priorities[key] = rank
    return {k: v for k, v in xy.items() if v is not None}


def sample_contacts(raw_windows, scaled_windows, sf):
    """Keep digital transitions within each window. Never infer integer resolution from rounded µV."""
    powers = []
    for window in scaled_windows:
        if len(window) >= 64 and sf >= 20000:
            freq, psd = welch(window, fs=sf, nperseg=min(len(window), int(0.010 * sf)), axis=0)
            powers.append(psd[freq > 0.4 * sf].mean(axis=0))
    hf = np.median(powers, axis=0) if powers else np.full(scaled_windows[0].shape[1], np.nan)
    native = all(a.dtype.kind in "iu" and a.dtype.itemsize <= 4 for a in raw_windows)
    for i, power in enumerate(hf):
        row = dict(
            hf_psd_uv2_hz=float(power),
            adc_native=native,
            adc_step_counts=np.nan,
            adc_equal_fraction=np.nan,
            adc_zero_ratio=np.nan,
            adc_max_hold_ms=np.nan,
            adc_one_step_count=0,
            adc_transitions=0,
        )
        if native:
            codes = np.stack([a[:, i] for a in raw_windows]).astype(np.int64)
            diff = np.abs(np.diff(codes, axis=1))
            nonzero = diff[diff > 0]
            step = int(np.percentile(nonzero, 1, method="lower")) if len(nonzero) else 0
            near = int(np.count_nonzero((diff >= step * 0.5) & (diff < step * 1.5)))
            zeros = diff.size - len(nonzero)
            longest = max(np.diff(np.r_[-1, np.flatnonzero(d), len(d)]).max() for d in diff)
            row.update(
                adc_step_counts=step,
                adc_equal_fraction=zeros / max(1, diff.size),
                adc_zero_ratio=2 * zeros / max(1, near),
                adc_max_hold_ms=1000 * longest / sf,
                adc_one_step_count=near,
                adc_transitions=diff.size,
            )
        yield row


def annotate(rows, ids, geometry, mode, sf):
    """Flag spectral extremes relative to probe and to nearest physical contacts on the same shank."""
    if mode not in ("audit", "guarded"):
        raise ValueError("Unknown Neuropixels ADC mode")
    psd = np.array([r["hf_psd_uv2_hz"] for r in rows])
    valid = np.isfinite(psd) & (psd > 0)
    baseline = np.median(psd[valid]) if valid.sum() >= 4 else np.nan
    for i, (cid, row) in enumerate(zip(ids, rows)):
        neighbors = []
        if cid in geometry:
            x, y, shank = geometry[cid]
            for j, key in enumerate(ids):
                if i != j and key in geometry and valid[j]:
                    a, b, other = geometry[key]
                    if other == shank:
                        neighbors.append((np.hypot(x - a, y - b), j))
        local = [psd[j] for dist, j in sorted(neighbors)[:10] if dist <= 200]
        probe_ratio = psd[i] / baseline
        local_ratio = psd[i] / np.median(local) if len(local) >= 3 else np.nan
        warnings = []
        if not row["adc_native"]:
            warnings.append("no_integer_adc")
        elif sf < 20000 or row["adc_transitions"] < 20000:
            warnings.append("limited_adc_evidence")
        if row["adc_max_hold_ms"] >= 0.5:
            warnings.append("digital_hold")
        if row["adc_equal_fraction"] >= 0.05 and (
            row["adc_zero_ratio"] > 1.5 or row["adc_one_step_count"] < 100
        ):
            warnings.append("excess_zero_steps")
        if probe_ratio >= 4 or local_ratio >= 4:
            warnings.append("high_frequency_noise")
        row.update(
            adc_mode=mode,
            hf_probe_ratio=probe_ratio,
            hf_neighbor_ratio=local_ratio,
            hf_neighbor_count=len(local),
            channel_warning=";".join(warnings),
        )


def decide(row, repeated, p25, relative, threshold):
    """A narrow opt-in exception only for the stock 10% limit with corroborating evidence."""
    eligible = (
        threshold == 0.10
        and 0.10 <= repeated < 0.15
        and 0.01 <= p25 < 0.15
        and not relative
        and not row["channel_warning"]
        and row["adc_native"]
        and row["adc_one_step_count"] >= 100
        and 0.10 <= row["adc_equal_fraction"] < 0.15
        and np.isfinite(row["hf_probe_ratio"])
        and np.isfinite(row["hf_neighbor_ratio"])
    )
    allow = eligible and row["adc_mode"] == "guarded"
    row.update(adc_exception_candidate=bool(eligible), adc_exception_applied=bool(allow))
    return allow
