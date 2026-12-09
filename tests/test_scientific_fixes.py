"""Unit & regression tests verifying every P0/P1 scientific fix in EphysFlow v2.0.0."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import spikeinterface as si

from ephysflow.contracts import validate_hardware_sorting_contract, validate_input_reference_status
from ephysflow.downstream.exposure import ExposureClock
from ephysflow.downstream.inference import SubjectInferenceEngine
from ephysflow.lfp import (
    apply_per_channel_notch,
    modulation_index_from_profile,
    pairwise_coupling_by_band,
    pre_onset_phase,
    window_lzc_pac_states,
)
from ephysflow.qc import compute_channel_qc, scan_artifacts_closed_loop
from ephysflow.reference import audit_cross_region_reference, build_annulus_neighbors
from ephysflow.sorting import TaperedMaskRecording


def test_p0_two_stage_recording_equal_weight_aggregation() -> None:
    """Units must aggregate within recording first, then equal-weight recordings within animal."""
    recordings = pd.DataFrame(
        [
            {"recording_id": "R1", "animal_id": "M1", "group": "Ctrl"},
            {"recording_id": "R2", "animal_id": "M1", "group": "Ctrl"},
        ]
    )
    # R1 has 2 units at 10 Hz; R2 has 20 units at 0 Hz.
    # Correct equal-recording animal mean = (10 + 0) / 2 = 5.0 Hz (NOT 20/22 = 0.91 Hz).
    units = pd.DataFrame(
        [{"recording_id": "R1", "unit_key": f"R1_u{i}", "phase": "stim", "delta_rate_hz": 10.0} for i in range(2)]
        + [{"recording_id": "R2", "unit_key": f"R2_u{i}", "phase": "stim", "delta_rate_hz": 0.0} for i in range(20)]
    )
    eng = SubjectInferenceEngine(recordings, experimental_design="independent")
    animal_df = eng.aggregate_to_inference_units(units, label_column="phase")
    assert len(animal_df) == 1
    assert np.isclose(animal_df.loc[0, "delta_rate_hz"], 5.0)
    assert int(animal_df.loc[0, "n_recordings_in_animal"]) == 2


def test_p0_composition_preserves_zero_percent_animals() -> None:
    """Animals with 0 units in a cluster MUST contribute 0.0 instead of being dropped."""
    recordings = pd.DataFrame(
        [
            {"recording_id": "R1", "animal_id": "M1", "group": "Ctrl"},
            {"recording_id": "R2", "animal_id": "M2", "group": "Ctrl"},
        ]
    )
    # M1 has 4 W1 and 0 W2; M2 has 2 W1 and 2 W2.
    assigned = pd.DataFrame(
        [{"recording_id": "R1", "unit_key": f"R1_u{i}", "waveform_cluster": "W1"} for i in range(4)]
        + [{"recording_id": "R2", "unit_key": f"R2_u{i}", "waveform_cluster": "W1"} for i in range(2)]
        + [{"recording_id": "R2", "unit_key": f"R2_v{i}", "waveform_cluster": "W2"} for i in range(2)]
    )
    eng = SubjectInferenceEngine(recordings, experimental_design="independent")
    comp = eng.aggregate_composition(assigned, cluster_column="waveform_cluster")
    assert len(comp) == 4  # 2 animals x 2 clusters
    m1_w2 = comp.loc[(comp["inference_unit_id"] == "M1") & (comp["analysis_label"] == "W2"), "cluster_fraction"].iloc[0]
    assert m1_w2 == 0.0
    mean_w2 = comp.loc[comp["analysis_label"] == "W2", "cluster_fraction"].mean()
    assert np.isclose(mean_w2, 0.25)


def test_p0_small_n_gate_and_finite_sample_omnibus_and_paired_multigroup() -> None:
    """Small-N cohorts must be gated, N=8 omnibus must use animal permutation (not small-N GEE), paired>2 uses Friedman."""
    # N=4 animals -> descriptive_underpowered
    recs4 = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "A" if i < 2 else "B"} for i in range(4)]
    )
    tbl4 = pd.DataFrame(
        [
            {"inference_unit_id": f"M{i}", "group": "A" if i < 2 else "B", "analysis_label": ph, "val": float(i + j)}
            for i in range(4)
            for j, ph in enumerate(("p1", "p2"))
        ]
    )
    eng4 = SubjectInferenceEngine(recs4, experimental_design="independent", minimum_n_for_test=6)
    res4 = eng4.compare_groups(tbl4, value_column="val")
    assert res4["p_value"].isna().all()
    assert all("descriptive_underpowered" in s for s in res4["test_status"])
    omni4 = eng4.repeated_factor_omnibus(tbl4, value_column="val")
    assert pd.isna(omni4.loc[0, "p_value"])
    assert "descriptive_underpowered" in omni4.loc[0, "test_status"]

    # N=8 animals -> exact animal permutation (NOT asymptotic GEE!)
    recs8 = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "A" if i < 4 else "B"} for i in range(8)]
    )
    rng = np.random.default_rng(42)
    rows8 = []
    for i in range(8):
        grp = "A" if i < 4 else "B"
        for j, ph in enumerate(("p1", "p2")):
            effect = 5.0 if (grp == "B" and ph == "p2") else 0.0
            rows8.append(
                {"inference_unit_id": f"M{i}", "group": grp, "analysis_label": ph, "val": effect + rng.normal(0, 0.2)}
            )
    eng8 = SubjectInferenceEngine(recs8, experimental_design="independent", minimum_n_for_test=6)
    omni8 = eng8.repeated_factor_omnibus(pd.DataFrame(rows8), value_column="val", n_permutations=200)
    assert omni8.loc[0, "primary_test"] == "exact_animal_permutation_interaction"
    assert int(omni8.loc[0, "n_permutations_evaluated"]) == 70
    assert omni8.loc[0, "test_status"] == "tested"
    assert omni8.loc[0, "p_value"] < 0.05

    # Paired 3-group design -> Friedman, never independent one-way ANOVA
    recs_p3 = pd.DataFrame(
        [{"recording_id": f"R{i}_{g}", "animal_id": f"M{i}", "group": g} for i in range(6) for g in ("G1", "G2", "G3")]
    )
    tbl_p3 = pd.DataFrame(
        [
            {"inference_unit_id": f"M{i}", "group": g, "analysis_label": "overall", "val": float(k + 0.1 * i)}
            for i in range(6)
            for k, g in enumerate(("G1", "G2", "G3"))
        ]
    )
    eng_p3 = SubjectInferenceEngine(recs_p3, experimental_design="paired", minimum_n_for_test=6)
    res_p3 = eng_p3.compare_groups(tbl_p3, value_column="val", group_order=["G1", "G2", "G3"])
    assert res_p3.loc[0, "primary_test"] == "friedman_repeated"
    assert res_p3.loc[0, "p_value"] < 0.05


def test_p1_dc_removed_rms_and_spike_safe_artifact_scan_and_demotion() -> None:
    """DC offset does not distort AC RMS; isolated high-SNR spikes are NOT masked; chronically bad channel demoted."""
    sf = 10000.0
    n_frames = int(20 * sf)
    rng = np.random.default_rng(7)
    data = rng.normal(0, 10.0, size=(n_frames, 4)).astype(np.float32)

    # Channel 0: huge +5000 DC offset, clean AC noise -> must remain usable with AC RMS ~10!
    data[:, 0] += 5000.0

    # Channel 1: inject 40 high-SNR (14 SD = 140 uV) 0.8 ms single-unit spikes -> must NOT be masked!
    t_wf = np.linspace(-0.4, 0.8, 13)
    spike_wf = (-140.0 * np.exp(-0.5 * (t_wf / 0.15) ** 2) + 45.0 * np.exp(-0.5 * ((t_wf - 0.35) / 0.2) ** 2)).astype(np.float32)
    for k in range(40):
        idx = int((0.5 + k * 0.45) * sf)
        data[idx : idx + len(spike_wf), 1] += spike_wf

    # Channel 3: chronically artifacted (>10% of recording is huge 500 uV 20 ms bursts) -> should be demoted!
    for k in range(120):
        idx = int((0.1 + k * 0.16) * sf)
        data[idx : idx + int(0.02 * sf), 3] += 600.0

    rec = si.NumpyRecording([data], sampling_frequency=sf, channel_ids=["WB01", "WB02", "WB03", "WB04"])
    qc_init, _ = compute_channel_qc(rec, recording_id="R1", stream_domain="WBC")
    wb01_row = qc_init.loc[qc_init["channel_id"] == "WB01"].iloc[0]
    assert bool(wb01_row["is_usable"]) is True
    assert 8.0 <= float(wb01_row["ac_rms"]) <= 13.0  # DC 5000 removed!

    qc_eff, bad_df, art_sum = scan_artifacts_closed_loop(rec, qc_init, recording_id="R1", stream_domain="WBC")
    # WB02's isolated 14-SD action potentials must NOT generate contact-local masks!
    wb02_local = bad_df.loc[(bad_df["mask_scope"] == "channel") & (bad_df["channel_id"] == "WB02")]
    assert wb02_local.empty
    # WB04 must be demoted by closed-loop scan!
    assert "WB04" in art_sum["demoted_channels"]
    assert bool(qc_eff.loc[qc_eff["channel_id"] == "WB04", "is_usable"].iloc[0]) is False


def test_p1_tapered_mask_preserves_axis_and_zeros_interior() -> None:
    sf = 10000.0
    sig = np.ones((int(2.0 * sf), 2), dtype=np.float32) * 100.0
    rec = si.NumpyRecording([sig], sampling_frequency=sf, channel_ids=["WB01", "WB02"])
    masked = TaperedMaskRecording(rec, masked_intervals_s=[(0.5, 1.0)], taper_ms=5.0)
    assert masked.get_num_frames() == rec.get_num_frames()
    tr = masked.get_traces(segment_index=0)
    assert np.allclose(tr[int(0.51 * sf) : int(0.99 * sf)], 0.0)
    # Taper edges should be smoothly between 0 and 100 (no single-sample 100->0 step!)
    lead_taper = tr[int(0.496 * sf) : int(0.499 * sf), 0]
    assert np.all((lead_taper > 0.0) & (lead_taper < 100.0))


def test_p1_lfp_fixes_notch_pac_coupling_lzc_and_causal_phase() -> None:
    sf = 1000.0
    t = np.arange(0, 20.0, 1.0 / sf)
    # 1) Per-channel notch: ch1 has fragmented short spans (<0.5s), ch0 is clean -> ch0 MUST still be notched!
    lfp = np.column_stack(
        [np.sin(2 * np.pi * 6 * t) + 2.0 * np.sin(2 * np.pi * 50 * t), np.sin(2 * np.pi * 6 * t) + 2.0 * np.sin(2 * np.pi * 50 * t)]
    )
    spans = {"L1": [(0.0, 20.0)], "L2": [(0.0, 0.2), (1.0, 1.2)]}
    notched, audit = apply_per_channel_notch(lfp, sf, ["L1", "L2"], spans, notch_freqs_hz=[50.0])
    assert int(audit.loc[audit["channel_id"] == "L1", "n_segments_notched"].iloc[0]) == 1
    assert int(audit.loc[audit["channel_id"] == "L2", "n_segments_notched"].iloc[0]) == 0
    assert np.std(notched[2000:18000, 0]) < np.std(lfp[2000:18000, 0]) * 0.6

    # 2) PAC empty bin must return NaN (never inflated by 0.0 fill)
    prof = np.ones(18, dtype=float)
    prof[3] = np.nan
    assert np.isnan(modulation_index_from_profile(prof))

    # 3) Edge-trimmed coupling & full-segment pre-filtered LZC/PAC
    cpl = pairwise_coupling_by_band(lfp, sf, ["L1", "L2"], {"theta": (4.0, 8.0)}, edge_trim_sec=2.0)
    assert len(cpl) == 1 and cpl[0]["plv"] > 0.95
    lzc_df = window_lzc_pac_states([{"start_sec": 0.0, "data": lfp}], sf, window_sec=4.0, step_sec=2.0, edge_trim_sec=2.0, n_shuffles=5)
    assert not lzc_df.empty and lzc_df["lzc_norm_shuffle"].notna().all()

    # 4) Causal pre_onset_phase: mutating trace strictly after onset MUST NOT change estimated phase!
    sig_a = np.cos(2 * np.pi * 5.0 * t)
    sig_b = sig_a.copy()
    onset = int(5.0 * sf)
    sig_b[onset:] = 9999.0  # Huge post-onset artifact
    ph_a = pre_onset_phase(sig_a, sf, onset, 3.0, 7.0)
    ph_b = pre_onset_phase(sig_b, sf, onset, 3.0, 7.0)
    assert ph_a["method"] == "pre_onset_fir_ar_forecast"
    assert ph_a["phase_rad"] == ph_b["phase_rad"]


def test_hardware_and_reference_fail_closed_gates() -> None:
    # Single contact cannot CAR/CMR
    errs = validate_hardware_sorting_contract(
        electrode_type="single", sorting_mode="per_channel", spike_reference="cmr"
    )
    assert any(e["code"] == "SINGLE_CONTACT_CANNOT_REREFERENCE" for e in errs)

    # Non-native input reference refuses offline CMR without override
    with pytest.raises(ValueError, match="hardware_native"):
        validate_input_reference_status("online_car", "cmr", allow_rereference_nonnative_input=False)

    # Local geometry refuses zero-neighbor contact without expanding radius
    with pytest.raises(ValueError, match="zero neighbors"):
        build_annulus_neighbors(["C1", "C2"], {"C1": (0.0, 0.0), "C2": (500.0, 0.0)}, inner_radius_um=30.0, outer_radius_um=100.0)

    # Cross-region reference fails closed without override
    with pytest.raises(ValueError, match="Cross-region"):
        audit_cross_region_reference({"G1": ["C1", "C2"]}, {"C1": "PFC", "C2": "HPC"}, allow_cross_region_reference=False)


def test_exposure_clock_retains_silent_units_and_nan_unobserved() -> None:
    bad = pd.DataFrame([{"recording_id": "R1", "stream_id": "WBC", "channel_id": "", "start_s": 10.0, "stop_s": 20.0}])
    clock = ExposureClock("R1", 30.0, bad_intervals=bad, domain="WBC")
    windows = pd.DataFrame(
        [
            {"recording_id": "R1", "window_id": "w1", "phase": "base", "start_s": 0.0, "stop_s": 10.0},
            {"recording_id": "R1", "window_id": "w2", "phase": "masked", "start_s": 10.0, "stop_s": 20.0},
        ]
    )
    trains = {"u_active": np.array([1.0, 2.0, 3.0]), "u_silent": np.array([], dtype=float)}
    res = clock.measure_spike_trains(trains, windows)
    assert len(res) == 4  # Complete 2x2 rectangular grid
    silent_w1 = res.loc[(res["unit_key"] == "u_silent") & (res["window_id"] == "w1"), "firing_rate_hz"].iloc[0]
    assert silent_w1 == 0.0
    masked_w2 = res.loc[res["window_id"] == "w2", "firing_rate_hz"]
    assert masked_w2.isna().all()  # Unobserved window MUST be NaN, never 0.0!
