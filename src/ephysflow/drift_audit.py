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
import math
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
    bin_sec = float(cfg.get("bin_duration_sec", cfg.get("bin_sec", 60.0)))
    amp_warn = float(cfg.get("amplitude_drop_warn_fraction", 0.14))
    noise_warn = float(cfg.get("noise_drift_warn_fraction", 0.25))
    max_ch = int(max_channels if max_channels is not None else cfg.get("max_channels", 32))
    spike_low_raw = cfg.get("spike_low_hz")
    spike_low_hz = float(300.0 if spike_low_raw is None else spike_low_raw)
    pad_raw = cfg.get("mask_padding_sec")
    pad_s = float(0.5 if pad_raw is None else pad_raw)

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
    # Use stream-wide shared WBC masks for bin span selection, and also pre-resolve per-channel
    # contact-local masks so known local glitches never contaminate per-channel SD/amplitude drift!
    excluded = domain_masks_for_recording(
        bad_intervals, recording_id, domain="WBC", channel_ids=(), pad_s=pad_s, total_duration_s=dur_s
    )
    local_masks_by_ci: list[list[tuple[float, float]]] = [
        domain_masks_for_recording(
            bad_intervals, recording_id, domain="WBC", channel_ids=[cid], pad_s=pad_s, total_duration_s=dur_s
        )
        for cid in ch_ids
    ]

    # Establish t=0 reference noise MAD from the first valid bin
    ref_sd: np.ndarray | None = None
    ch_amp_bins: list[np.ndarray] = []
    ch_amp4_bins: list[np.ndarray] = []
    ch_r5_bins: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    bin_idx = 0
    cursor = 0.0
    min_span_frames = 64 if sf > 2.2 * spike_low_hz else 16
    while cursor < dur_s - 1e-6:
        stop_s = min(dur_s, cursor + eff_bin_s)
        if stop_s - cursor < 1.0:
            break
        bin_idx += 1
        spans = subtract_intervals(cursor, stop_s, excluded)
        val_dur = total_interval_duration(spans)
        longest = max(spans, key=lambda pair: pair[1] - pair[0]) if spans else (0.0, 0.0)
        long_dur = float(longest[1] - longest[0])
        seg_s = longest[0]
        seg_e = min(longest[1], seg_s + 15.0)
        f0 = max(0, int(round(seg_s * sf)))
        f1 = min(n_frames, int(round(seg_e * sf)))
        if val_dur <= 0.2 or long_dur < 0.2 or (f1 - f0) < min_span_frames:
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

        sample_dur = (f1 - f0) / sf
        tr = np.asarray(
            get_traces_in_uV(recording, segment_index=0, start_frame=f0, end_frame=f1, channel_ids=ch_ids),
            dtype=np.float32,
        )
        if tr.ndim == 1:
            tr = tr[:, None]
        hp = (
            _highpass_chunk(tr, sf, cutoff_hz=spike_low_hz)
            if sf > 2.2 * spike_low_hz and tr.shape[0] >= 64
            else (tr - np.nanmedian(tr, axis=0, keepdims=True))
        )
        n_seg_f = int(hp.shape[0])
        ch_clean_masks: list[np.ndarray] = []
        ch_clean_durs = np.zeros(hp.shape[1], dtype=float)
        local_sd = np.full(hp.shape[1], np.nan, dtype=float)
        for ci in range(hp.shape[1]):
            cm = np.isfinite(hp[:, ci])
            for ms_a, ms_b in local_masks_by_ci[ci]:
                if ms_b <= seg_s or ms_a >= seg_e:
                    continue
                i0 = max(0, int(math.floor((ms_a - seg_s) * sf)))
                i1 = min(n_seg_f, int(math.ceil((ms_b - seg_s) * sf)))
                if i1 > i0:
                    cm[i0:i1] = False
            ch_clean_masks.append(cm)
            c_dur = float(np.count_nonzero(cm)) / sf
            ch_clean_durs[ci] = c_dur
            if c_dur >= 0.2:
                sd_ci = float(np.median(np.abs(hp[cm, ci]))) / 0.6744897501960817
                if np.isfinite(sd_ci) and sd_ci > 1e-9:
                    local_sd[ci] = sd_ci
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
        eval_ch_dur_s = 0.0
        amps: list[np.ndarray] = []
        ch_p90_bin = np.full(hp.shape[1], np.nan, dtype=float)
        ch_p90_4_bin = np.full(hp.shape[1], np.nan, dtype=float)
        ch_r5_bin = np.full(hp.shape[1], np.nan, dtype=float)
        for ci in range(hp.shape[1]):
            sd0 = float(ref_sd[ci])
            c_dur_ci = float(ch_clean_durs[ci])
            if not np.isfinite(sd0) or sd0 <= 0 or c_dur_ci < 0.2:
                continue
            eval_ch_dur_s += c_dur_ci
            v = hp[:, ci]
            cm = ch_clean_masks[ci]
            neg = -np.where(cm, v, 0.0)
            p4, _ = signal.find_peaks(neg, height=4.0 * sd0, distance=refrac)
            if p4.size:
                p4 = p4[cm[p4]]
            if p4.size:
                peak_vals = neg[p4]
                c4 += int(p4.size)
                if p4.size >= 5:
                    ch_p90_4_bin[ci] = float(np.percentile(peak_vals, 90))
                m5 = peak_vals >= 5.0 * sd0
                n5 = int(np.count_nonzero(m5))
                ch_r5_bin[ci] = float(n5) / c_dur_ci
                if n5:
                    c5 += n5
                    v5 = peak_vals[m5]
                    amps.append(v5)
                    if n5 >= 5:
                        ch_p90_bin[ci] = float(np.percentile(v5, 90))
                    c6 += int(np.count_nonzero(peak_vals >= 6.0 * sd0))
            else:
                ch_r5_bin[ci] = 0.0
        bin_noise_mad = float(np.nanmedian(local_sd)) if np.isfinite(local_sd).any() else np.nan
        if np.isfinite(bin_noise_mad):
            ch_amp_bins.append(ch_p90_bin)
            ch_amp4_bins.append(ch_p90_4_bin)
            ch_r5_bins.append(ch_r5_bin)

        amp_all = np.concatenate(amps) if amps else np.empty(0, dtype=float)
        rows.append(
            {
                "recording_id": str(recording_id),
                "bin_index": bin_idx,
                "start_s": cursor,
                "stop_s": stop_s,
                "valid_duration_s": val_dur,
                "noise_mad": bin_noise_mad,
                "mua_4sigma_hz": float(c4 / eval_ch_dur_s) if eval_ch_dur_s > 0.0 else np.nan,
                "mua_5sigma_hz": float(c5 / eval_ch_dur_s) if eval_ch_dur_s > 0.0 else np.nan,
                "mua_6sigma_hz": float(c6 / eval_ch_dur_s) if eval_ch_dur_s > 0.0 else np.nan,
                "spike_amp_p90": float(np.percentile(amp_all, 90)) if amp_all.size >= 5 else np.nan,
            }
        )
        cursor = stop_s

    df = pd.DataFrame(
        rows,
        columns=[
            "recording_id",
            "bin_index",
            "start_s",
            "stop_s",
            "valid_duration_s",
            "noise_mad",
            "mua_4sigma_hz",
            "mua_5sigma_hz",
            "mua_6sigma_hz",
            "spike_amp_p90",
        ],
    )
    valid_bins = df.dropna(subset=["noise_mad"])
    status = "STABLE" if len(valid_bins) >= 2 else "INSUFFICIENT_DATA"
    mad_change = 0.0
    amp_change = 0.0
    abs_amp_change = 0.0
    mua5_change = 0.0
    active_channel_loss_frac = 0.0
    if len(valid_bins) >= 2:
        k = max(1, len(valid_bins) // 3)
        early = valid_bins.iloc[:k]
        late = valid_bins.iloc[-k:]
        mad0 = float(early["noise_mad"].median())
        mad1 = float(late["noise_mad"].median())
        mad_change = (mad1 - mad0) / mad0 if mad0 > 0 else 0.0

        # Prefer median within-channel relative p90 amplitude change (prevents multi-channel Simpson's paradox!)
        per_ch_rel: list[float] = []
        per_ch_rel4: list[float] = []
        if len(ch_amp_bins) >= 2:
            amp_mat = np.vstack(ch_amp_bins)
            amp4_mat = np.vstack(ch_amp4_bins)
            r5_mat = np.vstack(ch_r5_bins)
            k_a = max(1, amp_mat.shape[0] // 3)
            e_mat = amp_mat[:k_a, :]
            l_mat = amp_mat[-k_a:, :]
            e4_mat = amp4_mat[:k_a, :]
            l4_mat = amp4_mat[-k_a:, :]
            e_r5 = np.nanmedian(r5_mat[:k_a, :], axis=0)
            l_r5 = np.nanmedian(r5_mat[-k_a:, :], axis=0)
            early_active = np.isfinite(e_r5) & np.isfinite(l_r5) & (e_r5 >= (5.0 / 15.0))
            if np.any(early_active):
                active_channel_loss_frac = float(np.mean(l_r5[early_active] < (1.0 / 15.0)))
            for ci in range(amp_mat.shape[1]):
                ev_c = e_mat[:, ci]
                lv_c = l_mat[:, ci]
                ev_c = ev_c[np.isfinite(ev_c)]
                lv_c = lv_c[np.isfinite(lv_c)]
                if ev_c.size > 0 and lv_c.size > 0:
                    a0_c = float(np.median(ev_c))
                    a1_c = float(np.median(lv_c))
                    if a0_c > 0.0:
                        per_ch_rel.append((a1_c - a0_c) / a0_c)
                ev4_c = e4_mat[:, ci]
                lv4_c = l4_mat[:, ci]
                ev4_c = ev4_c[np.isfinite(ev4_c)]
                lv4_c = lv4_c[np.isfinite(lv4_c)]
                if ev4_c.size > 0 and lv4_c.size > 0:
                    a0_4 = float(np.median(ev4_c))
                    a1_4 = float(np.median(lv4_c))
                    if a0_4 > 0.0:
                        per_ch_rel4.append((a1_4 - a0_4) / a0_4)
        if per_ch_rel:
            amp_change = float(np.median(per_ch_rel))
            abs_amp_change = float(np.median(np.abs(per_ch_rel)))
        elif per_ch_rel4:
            amp_change = float(np.median(per_ch_rel4))
            abs_amp_change = float(np.median(np.abs(per_ch_rel4)))
        else:
            amp0 = float(early["spike_amp_p90"].median()) if early["spike_amp_p90"].notna().any() else np.nan
            amp1 = float(late["spike_amp_p90"].median()) if late["spike_amp_p90"].notna().any() else np.nan
            amp_change = (amp1 - amp0) / amp0 if (np.isfinite(amp0) and np.isfinite(amp1) and amp0 > 0) else 0.0
            abs_amp_change = abs(amp_change)
        amp4_change = float(np.median(per_ch_rel4)) if per_ch_rel4 else amp_change

        m0 = float(early["mua_5sigma_hz"].median())
        m1 = float(late["mua_5sigma_hz"].median())
        mua5_change = (m1 - m0) / m0 if m0 > 0.05 else 0.0

        axial_translation = (
            len(per_ch_rel) >= 4
            and abs_amp_change >= 1.5 * amp_warn
            and float(np.min(per_ch_rel)) <= -amp_warn
            and float(np.max(per_ch_rel)) >= amp_warn
        )
        survivorship_drift = (
            mua5_change <= -0.25
            and active_channel_loss_frac >= 0.50
            and amp4_change <= -amp_warn
        )
        if abs(mad_change) >= noise_warn:
            status = "THRESHOLD_NOISE_DRIFT"
        elif (
            (amp_change <= -amp_warn and mua5_change <= -0.20)
            or (amp_change >= amp_warn and mua5_change >= 0.25)
            or abs(amp_change) >= 2.0 * amp_warn
            or axial_translation
            or survivorship_drift
        ):
            status = "AMPLITUDE_DRIFT_OR_MICROMOTION"
        elif abs(mua5_change) >= 0.25:
            status = "TRUE_ACTIVITY_RUNDOWN_OR_MODULATION"

    summary = {
        "recording_id": str(recording_id),
        "primary_status": status,
        "n_bins": int(len(df)),
        "noise_mad_relative_change": round(float(mad_change), 4),
        "spike_amp_p90_relative_change": round(float(amp_change), 4),
        "spike_amp_p90_abs_relative_change": round(float(abs_amp_change), 4),
        "mua_5sigma_relative_change": round(float(mua5_change), 4),
        "active_channel_loss_fraction": round(float(active_channel_loss_frac), 4),
    }
    return df, summary


def save_drift_audit(out_dir: Path, df: pd.DataFrame, summary: dict[str, Any]) -> None:
    write_table_pair(out_dir, "recording_drift_audit", df)
    (out_dir / "drift_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
