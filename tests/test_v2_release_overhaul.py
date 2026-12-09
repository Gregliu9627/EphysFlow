"""Comprehensive v2 release overhaul tests covering Section A (Scientific, Accuracy,
Engineering/384-ch Scalability, Provenance, UX) and Section B (Persisted 1 kHz LFP,
Zero-Fork custom-band causal phase, Epoch LFP, Spike-Field PPC, LFP Re-referencing +
unbiased coupling, LOAO-ARI + quality sentinel exclusion, and Channel MUA fallback).
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
import spikeinterface as si
from typer.testing import CliRunner

from ephysflow.cli import app
from ephysflow.cli_human.excel_sheet import (
    compile_experiment_sheet,
    init_ephys_project,
    parse_flexible_time_spec,
    read_excel_workbook,
    write_excel_workbook,
)
from ephysflow.config import load_config
from ephysflow.core.bundle import load_canonical_bundle, verify_bundle_lock_status
from ephysflow.downstream import (
    CustomAnalysisWriter,
    EventEpochEngine,
    ExposureClock,
    PhenotypeTaxonomyEngine,
    SubjectInferenceEngine,
)
from ephysflow.drift_audit import audit_recording_drift
from ephysflow.intervals import (
    domain_masks_for_recording,
    merge_intervals,
    total_interval_duration,
)
from ephysflow.io import _check_1d_timestamp_array_continuity, detect_file_format
from ephysflow.lfp import (
    apply_lfp_rereference,
    compute_causal_event_pre_onset_phases_from_recording,
    compute_epoch_lfp_band_power,
    compute_spike_field_ppc,
    fit_aperiodic_1f,
    pairwise_coupling_by_band,
    window_lzc_pac_states,
)
from ephysflow.paths import RecordingLayout
from ephysflow.qc import compute_channel_qc
from ephysflow.reference import ExactLocalReferenceRecording, _leave_one_out_group_median
from ephysflow.sorting import _compute_amplitude_cutoff, _compute_unit_metrics_and_templates


# ===========================================================================
# 1. Intervals, Config, Path Safety & Zero-SpikeInterface Downstream Import
# ===========================================================================
def test_intervals_finite_validation_overlap_merge_and_blank_stream_id() -> None:
    with pytest.raises(ValueError, match="finite"):
        merge_intervals([(0.0, float("nan"))])
    with pytest.raises(ValueError, match="finite"):
        merge_intervals([(0.0, float("inf"))])
    assert np.isclose(total_interval_duration([(0.0, 4.0), (2.0, 6.0)]), 6.0)

    bad_df = pd.DataFrame(
        [
            {"recording_id": "R1", "stream_id": "", "channel_id": "", "start_s": 1.0, "stop_s": 2.0},
            {"recording_id": "R1", "stream_id": np.nan, "channel_id": "", "start_s": 4.0, "stop_s": 5.0},
        ]
    )
    masks_wbc = domain_masks_for_recording(bad_df, "R1", domain="WBC", channel_ids=["WB01"], total_duration_s=10.0)
    masks_lfp = domain_masks_for_recording(bad_df, "R1", domain="LFP", channel_ids=["LFP01"], total_duration_s=10.0)
    assert masks_wbc == [(1.0, 2.0), (4.0, 5.0)]
    assert masks_lfp == [(1.0, 2.0), (4.0, 5.0)]


def test_config_rejects_unknown_keys_and_replaces_lfp_bands_cleanly(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "typo.yaml"
    bad_cfg.write_text("lfp:\n  notch_mdoe: 'on'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown configuration key"):
        load_config(bad_cfg)

    band_cfg = tmp_path / "custom_bands.yaml"
    band_cfg.write_text("lfp:\n  bands:\n    my_theta: [5.0, 9.0]\n", encoding="utf-8")
    loaded = load_config(band_cfg)
    assert list(loaded["lfp"]["bands"].keys()) == ["my_theta"]


def test_path_traversal_rejected_in_recording_layout(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _ = RecordingLayout(tmp_path, "../escape", sorting_mode="per_channel", sorter="mock_threshold").root
    with pytest.raises(ValueError):
        _ = RecordingLayout(tmp_path, "sub/dir", sorting_mode="per_channel", sorter="mock_threshold").root


def test_downstream_imports_without_spikeinterface() -> None:
    code = (
        "import sys; sys.modules['spikeinterface'] = None; "
        "from ephysflow.downstream import load_canonical_bundle, ExposureClock, EventEpochEngine, "
        "SubjectInferenceEngine, PhenotypeTaxonomyEngine, CustomAnalysisWriter; "
        "print('ZERO_SI_OK')"
    )
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    prev_pp = os.environ.get("PYTHONPATH", "")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([src_dir, prev_pp]).strip(os.pathsep)}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "ZERO_SI_OK" in proc.stdout, proc.stderr


# ===========================================================================
# 2. 384-Ch Vectorized Reference Benchmark, Gain Scaling, QC, Drift & Sorting
# ===========================================================================
def test_vectorized_384ch_cmr_exactness_gain_scaling_and_speed() -> None:
    rng = np.random.default_rng(7)
    # Continuous + heavy-tie exactness check (even and odd M)
    for m in (4, 5, 16, 17):
        x = rng.integers(-3, 4, size=(400, m)).astype(np.float32)
        fast = _leave_one_out_group_median(x)
        naive = np.empty_like(fast)
        for c in range(m):
            other = np.delete(x, c, axis=1)
            naive[:, c] = np.median(other, axis=1)
        assert np.allclose(fast, naive, atol=1e-6)

    # Gain/offset physical uV scaling inside ExactLocalReferenceRecording
    raw_i16 = rng.integers(-500, 500, size=(2000, 4), dtype=np.int16)
    rec = si.NumpyRecording([raw_i16], sampling_frequency=10000.0, channel_ids=["c0", "c1", "c2", "c3"])
    rec.set_channel_gains(0.25)
    rec.set_channel_offsets(10.0)
    ref_rec = ExactLocalReferenceRecording(
        rec,
        operator="average",
        neighbors_by_channel={f"c{i}": [f"c{j}" for j in range(4) if j != i] for i in range(4)},
    )
    out_tr = ref_rec.get_traces(segment_index=0, return_in_uV=True)
    phys = raw_i16.astype(np.float32) * 0.25 + 10.0
    exp_0 = phys[:, 0] - np.mean(phys[:, 1:], axis=1)
    assert np.allclose(out_tr[:, 0], exp_0, atol=1e-3)

    # 384-channel 1-second 30 kHz CMR speed benchmark (< 5.0 s; typically ~1.1 s vs ~86 s naive)
    x384 = rng.normal(0.0, 20.0, size=(30000, 384)).astype(np.float32)
    cids384 = [f"p{i:03d}" for i in range(384)]
    rec384 = si.NumpyRecording([x384], sampling_frequency=30000.0, channel_ids=cids384)
    nbrs = {c: [o for o in cids384 if o != c] for c in cids384}
    cmr384 = ExactLocalReferenceRecording(rec384, operator="median", neighbors_by_channel=nbrs)
    t0 = time.perf_counter()
    res384 = cmr384.get_traces(segment_index=0, start_frame=0, end_frame=30000)
    dt_s = time.perf_counter() - t0
    assert res384.shape == (30000, 384) and np.isfinite(res384).all()
    assert dt_s < 5.0, f"384-ch CMR too slow: {dt_s:.3f}s"


def test_standard_qc_rejects_hum_short_nan_and_drift_measures_true_amplitude_drop() -> None:
    rng = np.random.default_rng(11)
    sf = 10000.0
    n = int(12.0 * sf)
    t = np.arange(n) / sf
    sig = rng.normal(0.0, 15.0, size=(n, 6)).astype(np.float32)
    sig[:, 4] += (2000.0 * np.sin(2 * np.pi * 50.0 * t)).astype(np.float32)  # broken hum wire
    sig[:, 5] = rng.normal(0.0, 0.05, size=n).astype(np.float32)  # shorted wire
    sig[:5000, 3] = np.nan  # >0.1% NaN
    rec = si.NumpyRecording([sig], sampling_frequency=sf, channel_ids=[f"WB{i+1:02d}" for i in range(6)])
    qc_df, _ = compute_channel_qc(rec, recording_id="Q1", stream_domain="WBC", qc_cfg={"profile": "standard"})
    usable = dict(zip(qc_df["channel_id"], qc_df["is_usable"]))
    assert usable["WB01"] and usable["WB02"] and usable["WB03"]
    assert not usable["WB04"], "NaN channel must fail finite_fraction >= 0.999"
    assert not usable["WB05"], "2000 uV hum wire must fail stationary MAD ratio"
    assert not usable["WB06"], "0.05 uV shorted wire must fail stationary MAD ratio"

    # Drift audit: synthetic -30% spike trough amplitude drop must measure real ~ -0.25..-0.30 drop!
    n_d = int(60.0 * sf)
    sig_d = rng.normal(0.0, 8.0, size=(n_d, 1)).astype(np.float32)
    wf_t = np.linspace(-0.4, 0.8, 13)
    wf = (-120.0 * np.exp(-0.5 * (wf_t / 0.12) ** 2)).astype(np.float32)
    for st in np.arange(0.5, 59.5, 0.20):
        k = int(st * sf)
        scale = 1.0 if st < 30.0 else 0.70
        sig_d[k : k + len(wf), 0] += wf * scale
    rec_d = si.NumpyRecording([sig_d], sampling_frequency=sf, channel_ids=["WB01"])
    _, dr_sum = audit_recording_drift(
        rec_d, recording_id="D1", usable_channel_ids=["WB01"], bad_intervals=pd.DataFrame(),
        drift_cfg={"bin_duration_sec": 10.0, "threshold_sigma": 5.0},
    )
    assert dr_sum["spike_amp_p90_relative_change"] < -0.15, dr_sum


def test_sorting_isi_censored_period_and_monotonic_amplitude_cutoff() -> None:
    rng = np.random.default_rng(13)
    # Truncated Gaussian amps at threshold -50 uV should yield non-zero cutoff; complete Gaussian near 0
    full_amps = rng.normal(120.0, 12.0, size=1000)
    cut_amps = full_amps[full_amps >= 115.0]
    assert _compute_amplitude_cutoff(full_amps) < 0.05
    assert _compute_amplitude_cutoff(cut_amps) > 0.15

    # ISI violations ratio subtracts censored_period_ms (0.5 ms) from refractory_ms (2.0 ms)
    sf = 10000.0
    sig = rng.normal(0.0, 5.0, size=(int(20.0 * sf), 1)).astype(np.float32)
    rec = si.NumpyRecording([sig], sampling_frequency=sf, channel_ids=["WB01"])
    # 200 spikes spaced 100 ms apart + 2 violations at 1.2 ms
    sp = np.sort(np.concatenate([np.arange(0.5, 19.5, 0.10), np.array([1.0012, 5.0012])]))
    q_df, _, _ = _compute_unit_metrics_and_templates(
        recording_id="S1",
        sorting_mode="per_channel",
        sorter_name="mock_threshold",
        mask_key="WB01",
        channel_ids=["WB01"],
        wave_recording=rec,
        unit_spikes_s={"u1": sp},
        analysis_spans=[(0.0, 20.0)],
        curation_cfg={"isi_threshold_ms": 2.0},
        censored_period_ms=0.5,
    )
    assert "isi_hist_0_25ms_json" in q_df.columns
    assert "waveform_asymmetry" in q_df.columns
    hist = json.loads(str(q_df.loc[0, "isi_hist_0_25ms_json"]))
    assert len(hist) == 25 and hist[1] == 2


# ===========================================================================
# 3. Multi-Format IO, Open Ephys Decimated Step, Excel Time Trap & Binary END
# ===========================================================================
def test_multiformat_detection_spikeglx_pairing_openephys_step_and_excel_time_trap(tmp_path: Path) -> None:
    for fname, exp_fmt in (
        ("a.nwb", "nwb"),
        ("b.rhd", "intan"),
        ("c.ns5", "blackrock"),
        ("d.ncs", "neuralynx"),
        ("e.edf", "edf"),
        ("f.rec", "spikegadgets"),
    ):
        p = tmp_path / fname
        p.write_bytes(b"")
        assert detect_file_format(p) == exp_fmt

    # SpikeGLX ap + lf auto-pairing in init_ephys_project
    sglx_dir = tmp_path / "sglx"
    sglx_dir.mkdir()
    for fn in ("probe0_t0.imec0.ap.bin", "probe0_t0.imec0.ap.meta", "probe0_t0.imec0.lf.bin", "probe0_t0.imec0.lf.meta"):
        (sglx_dir / fn).write_bytes(b"\x00" * 16)
    assert detect_file_format(sglx_dir / "probe0_t0.imec0.ap.bin") == "spikeglx"
    meta_sglx = init_ephys_project(sglx_dir, tmp_path / "proj_sglx")
    assert meta_sglx["n_recordings_discovered"] == 1
    assert meta_sglx["config_path"] == "default.yaml"
    sh_sglx = read_excel_workbook(tmp_path / "proj_sglx" / "experiment_sheet.xlsx")
    assert str(sh_sglx["Recordings"].loc[0, "file_format"]) == "spikeglx"
    assert str(sh_sglx["Recordings"].loc[0, "lfp_file_format"]) == "spikeglx"

    # Open Ephys decimated constant-step (step=30) sample_numbers PASSES; gap FAILS
    dec_sn = np.arange(0, 30000, 30, dtype=np.int64)
    _check_1d_timestamp_array_continuity(dec_sn, sf=1000.0, expected_frames=len(dec_sn), label="sample_numbers.npy", path=tmp_path / "oe")
    gapped_sn = dec_sn.copy()
    gapped_sn[500:] += 60
    with pytest.raises(ValueError, match="gap/discontinuity"):
        _check_1d_timestamp_array_continuity(gapped_sn, sf=1000.0, expected_frames=len(gapped_sn), label="sample_numbers.npy", path=tmp_path / "oe")

    # Excel datetime.time rejection vs valid Text "05:00"
    assert parse_flexible_time_spec("05:00") == 300.0
    assert parse_flexible_time_spec("5m") == 300.0
    assert parse_flexible_time_spec(300) == 300.0
    with pytest.raises(ValueError, match="Excel date/time-formatted cell"):
        parse_flexible_time_spec(dt.time(5, 0))

    # Openpyxl native datetime.time cell inside experiment_sheet.xlsx must fail closed!
    import openpyxl

    wb = openpyxl.Workbook()
    ws_ev = wb.active
    ws_ev.title = "Events"
    ws_ev.append(["recording_id", "event_id", "event_name", "event_time_s"])
    ws_ev.append(["R1", "e1", "stim", dt.time(5, 0)])
    bad_xlsx = tmp_path / "excel_time_trap.xlsx"
    wb.save(bad_xlsx)
    sh_trap = read_excel_workbook(bad_xlsx)
    with pytest.raises(ValueError, match="Excel date/time-formatted cell"):
        parse_flexible_time_spec(sh_trap["Events"].loc[0, "event_time_s"])

    # Headerless .bin END resolution in compile_experiment_sheet
    bin_p = tmp_path / "raw_hdrless.bin"
    # 2 channels x int16 (2 bytes) x 10000 Hz x 20 s = 800,000 bytes
    bin_p.write_bytes(np.zeros((200000, 2), dtype=np.int16).tobytes())
    hdr_xlsx = tmp_path / "hdrless.xlsx"
    write_excel_workbook(
        hdr_xlsx,
        {
            "Recordings": pd.DataFrame(
                [
                    {
                        "recording_id": "B1",
                        "file_path": str(bin_p),
                        "file_format": "binary",
                        "sampling_rate_hz": 10000,
                        "dtype": "int16",
                        "num_channels": 2,
                        "duration_s": np.nan,
                        "group": "Ctrl",
                        "animal_id": "M1",
                        "wb_input_reference": "hardware_native",
                        "lfp_input_reference": "hardware_native",
                    }
                ]
            ),
            "Hardware": pd.DataFrame(
                [
                    {"key": "experimental_design", "value": "independent"},
                    {"key": "electrode_type", "value": "microwire"},
                    {"key": "sorting_mode", "value": "per_channel"},
                    {"key": "sorter_name", "value": "mock_threshold"},
                    {"key": "spike_reference", "value": "none"},
                    {"key": "lfp_rereference_mode", "value": "cmr"},
                    {"key": "enable_channel_mua", "value": "true"},
                ]
            ),
            "Epochs": pd.DataFrame(
                [{"recording_id": "B1", "epoch_id": "ep1", "phase": "base", "start_time": "0", "stop_time": "END"}]
            ),
        },
    )
    comp = compile_experiment_sheet(hdr_xlsx, tmp_path / "meta_bin")
    assert comp["hardware"]["lfp_rereference_mode"] == "cmr"
    assert comp["hardware"]["enable_channel_mua"] is True
    ep_out = pd.read_csv(tmp_path / "meta_bin" / "epochs.csv")
    assert np.isclose(float(ep_out.loc[0, "stop_s"]), 20.0)


# ===========================================================================
# 4. Section B1–B3: LFP Re-referencing, 64-ch Coupling, LZC/PAC, Causal Phase,
#    LOAO-ARI, Quality Sentinel Exclusion & Inference Power Diagnostics
# ===========================================================================
def test_lfp_reref_64ch_coupling_lzc_pac_and_aperiodic_notch() -> None:
    rng = np.random.default_rng(42)
    bands = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 12.0), "beta": (12.0, 30.0), "low_gamma": (30.0, 50.0), "high_gamma": (50.0, 80.0)}

    x8 = rng.normal(0, 5, size=(2000, 8)).astype(np.float32) + np.sin(2 * np.pi * 10 * np.arange(2000) / 1000.0)[:, None].astype(np.float32) * 30.0
    for mode in ("none", "car", "cmr", "bipolar_adjacent", "local_laplacian_1d"):
        y, ids, meta = apply_lfp_rereference(x8, [f"c{i}" for i in range(8)], mode=mode)
        assert y.dtype == np.float32 and y.shape[0] == 2000
        assert meta["volume_conduction_risk"] == ("high" if mode == "none" else "mitigated")

    x64 = rng.normal(0, 1, size=(10000, 64)).astype(np.float32)
    t0 = time.perf_counter()
    dfc = pd.DataFrame(pairwise_coupling_by_band(x64, 1000.0, [f"c{i}" for i in range(64)], bands))
    dt_s = time.perf_counter() - t0
    assert dt_s < 5.0, f"64-ch coupling too slow: {dt_s:.3f}s"
    for col in ("coherence", "wpli_debiased", "ppc", "plv", "amplitude_envelope_correlation", "orth_amplitude_envelope_correlation"):
        assert col in dfc.columns and np.isfinite(dfc[col].to_numpy(float)).all()

    # Flat-signal LZC=0, channel-count invariance, and narrow-band PAC rejection
    flat = np.zeros((12000, 4), dtype=np.float32)
    st_flat = window_lzc_pac_states([{"start_sec": 0.0, "data": flat}], 1000.0, window_sec=4.0, step_sec=4.0, edge_trim_sec=1.0, n_shuffles=5, seed=0)
    assert (st_flat["lzc_norm_shuffle"] == 0.0).all()
    s1 = rng.normal(0, 1, size=(12000, 1)).astype(np.float32)
    st1 = window_lzc_pac_states([{"start_sec": 0.0, "data": s1}], 1000.0, window_sec=4.0, step_sec=4.0, edge_trim_sec=1.0, n_shuffles=5, seed=0)
    st4 = window_lzc_pac_states([{"start_sec": 0.0, "data": np.repeat(s1, 4, axis=1)}], 1000.0, window_sec=4.0, step_sec=4.0, edge_trim_sec=1.0, n_shuffles=5, seed=0)
    assert np.allclose(st1["lzc_raw"], st4["lzc_raw"], atol=1e-6)
    st_nb = window_lzc_pac_states([{"start_sec": 0.0, "data": s1}], 1000.0, window_sec=4.0, step_sec=4.0, edge_trim_sec=1.0, pac_phase_band=(6.0, 10.0), pac_amp_band=(30.0, 35.0), n_shuffles=5, seed=0)
    assert (~st_nb["pac_sideband_valid"]).all() and st_nb["pac_mi"].isna().all()

    # 1/f notch exclusion prevents 50 Hz notch dip from biasing slope
    f_ax = np.linspace(1.0, 80.0, 160)
    psd_clean = 10.0 ** (2.0 - 1.5 * np.log10(f_ax))
    psd_notched = psd_clean.copy()
    psd_notched[(f_ax >= 48.5) & (f_ax <= 51.5)] *= 1e-4
    ap_fit = fit_aperiodic_1f(f_ax, psd_notched, lo_hz=1.0, hi_hz=80.0, exclude_freqs_hz=(50.0,))
    assert abs(ap_fit["aperiodic_exponent"] - 1.5) < 0.05

    # Causal 70 Hz phase accuracy at 30 kHz -> 1 kHz (< 2 deg)
    fs_hi = 30000.0
    t_hi = np.arange(int(10 * fs_hi)) / fs_hi
    rec_hi = si.NumpyRecording([np.cos(2 * np.pi * 70.0 * t_hi)[:, None].astype(np.float32)], sampling_frequency=fs_hi, channel_ids=["ch0"])
    ev_df = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "event_name": "stim", "event_time_s": 5.0}])
    ph_res = compute_causal_event_pre_onset_phases_from_recording(
        rec_hi, ["ch0"], recording_id="r1", clean_spans_by_channel={"ch0": [(0.0, 10.0)]},
        events_df=ev_df, phase_band=(60.0, 80.0), target_sf_hz=1000.0,
    )
    err_deg = abs(np.degrees(np.angle(np.exp(1j * (float(ph_res.loc[0, "phase_rad"]) - 0.0)))))
    assert err_deg < 2.0


def test_taxonomy_loao_ari_row_order_invariance_and_sentinel_exclusion() -> None:
    rng = np.random.default_rng(99)
    recs = pd.DataFrame([{"recording_id": f"R{i}", "animal_id": f"A{i}", "group": "G1" if i < 4 else "G2"} for i in range(8)])
    rows = []
    for i in range(8):
        for j in range(10):
            narrow = j < 5
            rows.append(
                {
                    "recording_id": f"R{i}",
                    "unit_key": f"R{i}_u{j:02d}",
                    "trough_to_peak_ms_upsampled": float(rng.normal(0.28 if narrow else 0.72, 0.025)),
                    "negative_half_width_ms_upsampled": float(rng.normal(0.14 if narrow else 0.34, 0.015)),
                    "peak_to_trough_ratio_upsampled": float(rng.normal(0.85 if narrow else 0.30, 0.04)),
                }
            )
    units_df = pd.DataFrame(rows)
    tax = PhenotypeTaxonomyEngine(random_seed=1729)
    a1, diag1, _ = tax.fit_waveform_strata(units_df, recordings_df=recs)
    a2, _, _ = tax.fit_waveform_strata(units_df.sample(frac=1.0, random_state=7).reset_index(drop=True), recordings_df=recs)
    m1 = dict(zip(a1["unit_key"], a1["waveform_cluster"]))
    m2 = dict(zip(a2["unit_key"], a2["waveform_cluster"]))
    assert m1 == m2, "Taxonomy must be strictly row-order invariant"
    assert "leave_one_animal_out_ari" in diag1.columns
    k2_row = diag1.loc[diag1["k"] == 2].iloc[0]
    assert float(k2_row["leave_one_animal_out_ari"]) >= 0.70

    # Sentinel exclusion from composition denominators
    a_with_bad = a1.copy()
    a_with_bad.loc[0, "waveform_cluster"] = "waveform_invalid"
    a_with_bad.loc[1, "waveform_cluster"] = "waveform_ambiguous"
    inf = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)
    comp = inf.aggregate_composition(a_with_bad, cluster_column="waveform_cluster")
    assert not set(comp["analysis_label"]) & {"waveform_invalid", "waveform_ambiguous"}
    # Remaining biological cluster fractions per animal sum to 1.0
    sums = comp.groupby("inference_unit_id")["cluster_fraction"].sum()
    assert np.allclose(sums.to_numpy(float), 1.0, atol=1e-6)


def test_inference_paired_means_power_diagnostics_and_gee_f() -> None:
    recs_3v3 = pd.DataFrame([{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "A" if i < 3 else "B"} for i in range(6)])
    anim_3v3 = pd.DataFrame([{"inference_unit_id": f"M{i}", "group": "A" if i < 3 else "B", "analysis_label": "all", "val": float(i)} for i in range(6)])
    eng_3v3 = SubjectInferenceEngine(recs_3v3, experimental_design="independent", minimum_n_for_test=6)
    st_3v3 = eng_3v3.compare_groups(anim_3v3, value_column="val")
    assert np.isclose(float(st_3v3.loc[0, "rank_test_min_achievable_p_value"]), 0.10, atol=1e-6)
    for c in ("sd_A", "sem_A", "iqr_A", "ci95_low", "ci95_high"):
        assert c in st_3v3.columns
    st_3v3_mwu = eng_3v3.compare_groups(anim_3v3, value_column="val", primary_test="mannwhitney_u")
    assert np.isclose(float(st_3v3_mwu.loc[0, "min_achievable_p_value"]), 0.10, atol=1e-6)
    assert bool(st_3v3_mwu.loc[0, "alpha_0p05_achievable"]) is False

    # Paired 2-group: shared-cohort means MUST satisfy mean_B - mean_A == effect_size
    recs_p = pd.DataFrame(
        [{"recording_id": f"R_{a}_{g}", "animal_id": a, "group": g} for a in ("A1", "A2", "A3", "A4", "A5", "A6", "A7") for g in ("Pre", "Post")]
    )
    anim_p = pd.DataFrame(
        [
            {"inference_unit_id": a, "group": g, "analysis_label": "all", "val": (10.0 if g == "Pre" else 13.0) + i}
            for i, a in enumerate(("A1", "A2", "A3", "A4", "A5", "A6"))
            for g in ("Pre", "Post")
        ]
        + [{"inference_unit_id": "A7", "group": "Pre", "analysis_label": "all", "val": 999.0}]  # unpaired outlier
    )
    st_p = SubjectInferenceEngine(recs_p, experimental_design="paired", minimum_n_for_test=6).compare_groups(anim_p, value_column="val", group_order=["Pre", "Post"])
    assert np.isclose(float(st_p.loc[0, "mean_Post"]) - float(st_p.loc[0, "mean_Pre"]), float(st_p.loc[0, "effect_size"]), atol=1e-9)


# ===========================================================================
# 5. End-to-End Section B1–B4 Lifecycle: Persisted 1 kHz LFP, Custom-Band Phase,
#    Epoch LFP, Spike-Field PPC, Channel MUA Fallback, Cohort Review HTML,
#    Workbook Provenance Guard, and Transactional CustomAnalysisWriter
# ===========================================================================
def test_end_to_end_section_b_persisted_lfp_ppc_mua_cohort_review_and_writer(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study_v2"
    sf = 10000.0
    dur_s = 24.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    wf_t = np.linspace(-0.4, 0.8, 13)
    wf = (-130.0 * np.exp(-0.5 * (wf_t / 0.13) ** 2) + 40.0 * np.exp(-0.5 * ((wf_t - 0.32) / 0.17) ** 2)).astype(np.float32)

    for idx in range(2):
        rng = np.random.default_rng(700 + idx)
        sig = rng.normal(0.0, 6.0, size=(n, 2)).astype(np.float32)
        sig[:, 0] += (35.0 * np.cos(2 * np.pi * 8.0 * t)).astype(np.float32)
        sig[:, 1] += (30.0 * np.sin(2 * np.pi * 8.0 * t)).astype(np.float32)
        # Phase-locked spikes at 8 Hz cosine peaks on ch0
        for st in np.arange(0.5, dur_s - 0.5, 0.25):
            k = int(round(st * sf))
            sig[k : k + len(wf), 0] += wf
        np.save(raw_dir / f"M0{idx + 1}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_p = proj_dir / "experiment_sheet.xlsx"
    sh = read_excel_workbook(sheet_p)
    sh["Recordings"]["group"] = ["Control", "Drug"]
    sh["Recordings"]["animal_id"] = ["M01", "M02"]
    sh["Recordings"]["wb_input_reference"] = "hardware_native"
    sh["Recordings"]["lfp_input_reference"] = "hardware_native"
    hw = sh["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    hw.loc["enable_channel_mua", "value"] = "true"
    sh["Hardware"] = hw.reset_index()
    sh["Events"] = pd.DataFrame(
        [
            {"recording_id": "M01", "event_id": "e1", "event_name": "stim", "event_time_s": "8.0"},
            {"recording_id": "M01", "event_id": "e2", "event_name": "stim", "event_time_s": "16.0"},
            {"recording_id": "M02", "event_id": "e1", "event_name": "stim", "event_time_s": "8.0"},
            {"recording_id": "M02", "event_id": "e2", "event_name": "stim", "event_time_s": "16.0"},
        ]
    )
    sh["Epochs"] = pd.DataFrame(
        [
            {"recording_id": rid, "epoch_id": "ep1", "phase": "baseline", "start_time": "0", "stop_time": "12"}
            for rid in ("M01", "M02")
        ]
        + [
            {"recording_id": rid, "epoch_id": "ep2", "phase": "treatment", "start_time": "12", "stop_time": "END"}
            for rid in ("M01", "M02")
        ]
    )
    write_excel_workbook(sheet_p, sh)

    r_pre = runner.invoke(app, ["precheck", str(proj_dir)])
    assert r_pre.exit_code == 0, r_pre.output

    r_up = runner.invoke(app, ["upstream", str(proj_dir)])
    assert r_up.exit_code == 0, r_up.output
    deriv = proj_dir / "derivatives"
    cohort_html_p = deriv / "cohort_unit_review.html"
    assert cohort_html_p.is_file()
    cohort_html = cohort_html_p.read_text(encoding="utf-8")
    assert "µV" in cohort_html and "ISI 0 ms" in cohort_html

    # Build combined cohort review CSV (retaining all units) and lock bundle
    ov_parts = []
    for rid in ("M01", "M02"):
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
        tpl["reviewer"] = "DrOverhaul"
        ov_parts.append(tpl)
    combined_csv = tmp_path / "cohort_curation.csv"
    pd.concat(ov_parts, ignore_index=True).to_csv(combined_csv, index=False)

    r_res = runner.invoke(app, ["resume", str(proj_dir), "--review-csv", str(combined_csv)])
    assert r_res.exit_code == 0, r_res.output

    bnd = load_canonical_bundle(deriv, verify_hashes=True)
    # Section B1: Persisted 1 kHz LFP, epoch band power, Spike-Field PPC & Zero-Fork custom-band phase
    tr_lfp = bnd.lfp_traces("M01")
    assert tr_lfp is not None and tr_lfp["traces_uV"].dtype == np.float32 and np.isclose(tr_lfp["fs_hz"], 1000.0)
    ep_bp = bnd.lfp_epoch_band_power("M01")
    assert ep_bp is not None and not ep_bp.empty and {"baseline", "treatment"} <= set(ep_bp["phase"])
    sf_ppc = bnd.spike_field_ppc("M01")
    assert sf_ppc is not None and not sf_ppc.empty and "spike_field_ppc" in sf_ppc.columns
    cust_ph = bnd.compute_event_pre_onset_phases("M01", band_hz=(6.0, 10.0), event_name="stim")
    assert not cust_ph.empty and cust_ph["phase_rad"].notna().any()
    cust_ppc = bnd.compute_spike_field_ppc("M01", bands={"theta_6_10": (6.0, 10.0)})
    assert not cust_ppc.empty and float(cust_ppc["spike_field_ppc"].dropna().max()) > 0.85

    # Section B4: Channel MUA locked in bundle
    mua_sum = bnd.channel_mua_summary("M01")
    mua_tr = bnd.channel_mua_spike_trains("M01")
    assert mua_sum is not None and not mua_sum.empty and len(mua_tr) >= 1

    # Accurate Methods draft (spike_reference == none -> does NOT falsely claim spatial cross-channel referencing!)
    assert runner.invoke(app, ["report", str(proj_dir)]).exit_code == 0
    md_txt = (deriv / "methods_draft.md").read_text(encoding="utf-8")
    assert "No spatial cross-channel re-referencing was applied" in md_txt

    # CustomAnalysisWriter atomic commit + rollback on exception
    custom_ok = tmp_path / "custom_writer_ok"
    with CustomAnalysisWriter(bnd, custom_ok, command="custom:demo", config={"alpha": 1}) as w:
        w.write_table("demo_tbl", pd.DataFrame([{"a": 1, "b": 2.0}]))
    assert (custom_ok / "demo_tbl.parquet").is_file() and (custom_ok / "run_manifest.json").is_file()

    custom_fail = tmp_path / "custom_writer_fail"
    with pytest.raises(RuntimeError, match="boom"):
        with CustomAnalysisWriter(bnd, custom_fail, command="custom:fail") as w:
            w.write_table("partial", pd.DataFrame([{"a": 1}]))
            raise RuntimeError("boom")
    assert not (custom_fail / "partial.parquet").exists()

    # Modifying experiment_sheet.xlsx after precheck/resume MUST flag pending_relock!
    sh2 = read_excel_workbook(sheet_p)
    sh2["Recordings"].loc[0, "group"] = "EditedGroup"
    write_excel_workbook(sheet_p, sh2)
    lock_ok, lock_state, _, _ = verify_bundle_lock_status(deriv)
    assert not lock_ok and lock_state == "pending_relock"
    # And `ephys upstream` MUST refuse stale workbook until `ephys precheck` is re-run!
    r_up_stale = runner.invoke(app, ["upstream", str(proj_dir)])
    assert r_up_stale.exit_code != 0
