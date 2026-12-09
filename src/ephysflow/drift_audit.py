"""Longitudinal MUA, background MAD, and spike-amplitude drift diagnostics.

Tracks bin-by-bin spike-band noise floor `MAD(t)`, offline `-4σ / -5σ / -6σ` MUA,
and detected spike amplitude `p90` across the recording so researchers can distinguish:
- `STABLE`: stable noise floor, spike amplitude, and firing rate;
- `AMPLITUDE_DRIFT_OR_MICROMOTION`: spike amplitude p90 dropped >=14% alongside
  fixed-threshold MUA decline (probe micromotion / tissue relaxation);
- `THRESHOLD_NOISE_DRIFT`: background MAD shifted >=25%;
- `TRUE_ACTIVITY_RUNDOWN_OR_MODULATION`: noise and amplitude stayed stable while
  firing rate changed across thresholds alike.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import signal

from .contracts import write_table_pair
from .intervals import domain_masks_for_recording, subtract_intervals, total_interval_duration
from .io import get_traces_in_uV
from .qc import _highpass_chunk


def audit_recording_drift(
    recording: Any,
    *,
    recording_id: str,
    usable_channel_ids: Sequence[str],
    bad_intervals: pd.DataFrame | None = None,
    drift_cfg: dict[str, Any] | None = None,
    max_channels: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cfg = dict(drift_cfg or {})
    bin_sec = float(cfg.get("bin_duration_sec", 60.0))
    amp_warn = float(cfg.get("amplitude_drop_warn_fraction", 0.14))
    noise_warn = float(cfg.get("noise_drift_warn_fraction", 0.25))
    max_ch = int(max_channels if max_channels is not None else cfg.get("max_channels", 32))

    sf = float(recording.get_sampling_frequency())
    n_frames = int(recording.get_num_frames(segment_index=0))
    dur_s = n_frames / sf if sf > 0 else 0.0
    usable_list = [str(c) for c in usable_channel_ids]
    if len(usable_list) <= max(1, max_ch):
        ch_ids = usable_list
    else:
        # Uniform depth/contact sampling across the entire probe (never biased to the first 16 tip contacts!)
        pick_idx = np.linspace(0, len(usable_list) - 1, num=max(1, max_ch), dtype=int)
        ch_ids = [usable_list[i] for i in dict.fromkeys(pick_idx.tolist())]

    if dur_s <= 0 or not ch_ids:
        empty = pd.DataFrame(
            columns=[
                "recording_id", "bin_index", "start_s", "stop_s", "valid_duration_s",
                "noise_mad", "mua_4sigma_hz", "mua_5sigma_hz", "mua_6sigma_hz", "spike_amp_p90",
            ]
        )
        return empty, {"recording_id": str(recording_id), "primary_status": "INSUFFICIENT_DATA", "n_bins": 0}

    # Adapt bin width for short recordings so we always have at least 3 bins when dur_s >= 6 s
    eff_bin_s = min(bin_sec, max(2.0, dur_s / 4.0)) if dur_s < 3.0 * bin_sec else bin_sec
    excluded = domain_masks_for_recording(
        bad_intervals, recording_id, domain="WBC", channel_ids=ch_ids, total_duration_s=dur_s
    )

    # Establish t=0 reference noise MAD from the first valid bin
    ref_sd: np.ndarray | None = None
    rows: list[dict[str, Any]] = []
    bin_idx = 0
    cursor = 0.0
    while cursor < dur_s - 1e-6:
        stop_s = min(dur_s, cursor + eff_bin_s)
        if stop_s - cursor < 1.0:
            break
        bin_idx += 1
        spans = subtract_intervals(cursor, stop_s, excluded)
        val_dur = total_interval_duration(spans)
        if val_dur <= 0.2:
            rows.append(
                {
                    "recording_id": str(recording_id),
                    "bin_index": bin_idx,
                    "start_s": cursor,
                    "stop_s": stop_s,
                    "valid_duration_s": val_dur,
                    "noise_mad": np.nan,
                    "mua_4sigma_hz": np.nan,
                    "mua_5sigma_hz": np.nan,
                    "mua_6sigma_hz": np.nan,
                    "spike_amp_p90": np.nan,
                }
            )
            cursor = stop_s
            continue

        # Read up to 15 s inside the longest clean span of this bin for fast streaming diagnostics
        longest = max(spans, key=lambda pair: pair[1] - pair[0])
        seg_s = longest[0]
        seg_e = min(longest[1], seg_s + 15.0)
        f0 = max(0, int(round(seg_s * sf)))
        f1 = min(n_frames, int(round(seg_e * sf)))
        sample_dur = (f1 - f0) / sf
        tr = np.asarray(
            get_traces_in_uV(recording, segment_index=0, start_frame=f0, end_frame=f1, channel_ids=ch_ids),
            dtype=np.float32,
        )
        hp = _highpass_chunk(tr, sf, cutoff_hz=300.0) if sf > 700.0 and tr.shape[0] >= 64 else (tr - np.nanmedian(tr, axis=0, keepdims=True))
        local_sd = np.nanmedian(np.abs(hp), axis=0) / 0.6744897501960817
        local_sd = np.where(np.isfinite(local_sd) & (local_sd > 1e-9), local_sd, np.nan)
        if ref_sd is None:
            ref_sd = local_sd.copy()
        else:
            # Fill per-channel reference noise SD from the first valid bin (never hardcode 1.0 uV!)
            missing_ref = ~np.isfinite(ref_sd)
            if np.any(missing_ref):
                ref_sd = np.where(missing_ref, local_sd, ref_sd)

        # Negative local trough peak detection with 1 ms refractory guard (true spike peak amplitude, not threshold crossing!)
        refrac = max(1, int(round(0.001 * sf)))
        c4 = c5 = c6 = 0
        amps: list[np.ndarray] = []
        for ci in range(hp.shape[1]):
            sd0 = float(ref_sd[ci])
            if not np.isfinite(sd0) or sd0 <= 0:
                continue
            v = hp[:, ci]
            neg = -np.where(np.isfinite(v), v, 0.0)
            p4, _ = signal.find_peaks(neg, height=4.0 * sd0, distance=refrac)
            if p4.size:
                peak_vals = neg[p4]
                c4 += int(p4.size)
                m5 = peak_vals >= 5.0 * sd0
                n5 = int(np.count_nonzero(m5))
                if n5:
                    c5 += n5
                    amps.append(peak_vals[m5])
                    c6 += int(np.count_nonzero(peak_vals >= 6.0 * sd0))

        denom = max(1e-9, sample_dur * len(ch_ids))
        amp_all = np.concatenate(amps) if amps else np.empty(0, dtype=float)
        rows.append(
            {
                "recording_id": str(recording_id),
                "bin_index": bin_idx,
                "start_s": cursor,
                "stop_s": stop_s,
                "valid_duration_s": val_dur,
                "noise_mad": float(np.nanmedian(local_sd)) if np.isfinite(local_sd).any() else np.nan,
                "mua_4sigma_hz": float(c4 / denom),
                "mua_5sigma_hz": float(c5 / denom),
                "mua_6sigma_hz": float(c6 / denom),
                "spike_amp_p90": float(np.percentile(amp_all, 90)) if amp_all.size >= 5 else np.nan,
            }
        )
        cursor = stop_s

    df = pd.DataFrame(rows)
    valid_bins = df.dropna(subset=["noise_mad"])
    status = "STABLE"
    mad_change = 0.0
    amp_change = 0.0
    mua5_change = 0.0
    if len(valid_bins) >= 2:
        k = max(1, len(valid_bins) // 3)
        early = valid_bins.iloc[:k]
        late = valid_bins.iloc[-k:]
        mad0 = float(early["noise_mad"].median())
        mad1 = float(late["noise_mad"].median())
        mad_change = (mad1 - mad0) / mad0 if mad0 > 0 else 0.0

        amp0 = float(early["spike_amp_p90"].median()) if early["spike_amp_p90"].notna().any() else np.nan
        amp1 = float(late["spike_amp_p90"].median()) if late["spike_amp_p90"].notna().any() else np.nan
        amp_change = (amp1 - amp0) / amp0 if (np.isfinite(amp0) and np.isfinite(amp1) and amp0 > 0) else 0.0

        m0 = float(early["mua_5sigma_hz"].median())
        m1 = float(late["mua_5sigma_hz"].median())
        mua5_change = (m1 - m0) / m0 if m0 > 0.05 else 0.0

        if abs(mad_change) >= noise_warn:
            status = "THRESHOLD_NOISE_DRIFT"
        elif amp_change <= -amp_warn and mua5_change <= -0.20:
            status = "AMPLITUDE_DRIFT_OR_MICROMOTION"
        elif mua5_change <= -0.25:
            status = "TRUE_ACTIVITY_RUNDOWN_OR_MODULATION"

    summary = {
        "recording_id": str(recording_id),
        "primary_status": status,
        "n_bins": int(len(df)),
        "noise_mad_relative_change": round(float(mad_change), 4),
        "spike_amp_p90_relative_change": round(float(amp_change), 4),
        "mua_5sigma_relative_change": round(float(mua5_change), 4),
    }
    return df, summary


def save_drift_audit(out_dir: Path, df: pd.DataFrame, summary: dict[str, Any]) -> None:
    write_table_pair(out_dir, "recording_drift_audit", df)
    (out_dir / "drift_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
