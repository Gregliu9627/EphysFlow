"""Comprehensive Cycle-1 4D maturation regression tests for EphysFlow v2.0.1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ephysflow.config import _deep_merge
from ephysflow.contracts import validate_analysis_contracts, validate_hardware_sorting_contract
from ephysflow.downstream import (
    EventEpochEngine,
    ExposureClock,
    PhenotypeTaxonomyEngine,
    SubjectInferenceEngine,
    compute_unit_adaptation_slopes,
)
from ephysflow.drift_audit import audit_recording_drift
from ephysflow.lfp import (
    apply_lfp_rereference,
    compute_causal_event_pre_onset_phases_from_recording,
    compute_spike_field_ppc,
    extract_causal_decimated_lfp,
    pairwise_coupling_by_band_multi_span,
)
from ephysflow.paths import RecordingLayout, list_recording_ids, safe_slug
from ephysflow.provenance import canonical_json_sha256
from ephysflow.qc import compute_channel_qc, scan_artifacts_closed_loop
from ephysflow.reference import audit_cross_region_reference, build_annulus_neighbors
from ephysflow.review import ReviewRefused, import_phy_curation
from ephysflow.sorting import _compute_isolation_metrics_by_unit, _compute_unit_metrics_and_templates


class _SimpleMemRecording:
    """Minimal SpikeInterface-compatible recording stub for fast deterministic unit tests."""

    def __init__(self, traces: np.ndarray, sf: float, channel_ids: list[str] | None = None) -> None:
        self._tr = np.asarray(traces, dtype=np.float32)
        self._sf = float(sf)
        self._cids = [str(c) for c in (channel_ids or [f"WB{i + 1:02d}" for i in range(self._tr.shape[1])])]

    def get_sampling_frequency(self) -> float:
        return self._sf

    def get_num_frames(self, segment_index: int = 0) -> int:
        return int(self._tr.shape[0])

    def get_num_segments(self) -> int:
        return 1

    def get_channel_ids(self) -> list[str]:
        return list(self._cids)

    def get_num_channels(self) -> int:
        return len(self._cids)

    def has_scaleable_traces(self) -> bool:
        return False

    def get_traces(
        self,
        segment_index: int = 0,
        start_frame: int | None = None,
        end_frame: int | None = None,
        channel_ids: list[str] | None = None,
        return_in_uV: bool = False,
    ) -> np.ndarray:
        s = 0 if start_frame is None else int(start_frame)
        e = self._tr.shape[0] if end_frame is None else int(end_frame)
        if channel_ids is None:
            return self._tr[s:e, :].copy()
        idx = [self._cids.index(str(c)) for c in channel_ids]
        return self._tr[s:e, idx].copy()


def test_core_utils_deep_merge_slug_paths_and_provenance(tmp_path: Path) -> None:
    merged = _deep_merge({"qc": {"profile": "standard", "mask_padding_sec": 0.5}}, {"qc": None})
    assert isinstance(merged["qc"], dict) and merged["qc"]["profile"] == "standard"

    assert safe_slug(".") == "item"
    assert safe_slug("..") == "item"
    assert safe_slug("..foo_bar..") == "foo_bar"

    recs_dir = tmp_path / "recordings"
    (recs_dir / "R1").mkdir(parents=True)
    (recs_dir / ".hidden_stage").mkdir(parents=True)
    assert list_recording_ids(tmp_path) == ["R1"]

    with pytest.raises(ValueError):
        _ = RecordingLayout(tmp_path, "bad:id").root

    h1 = canonical_json_sha256({"p": Path("/tmp/a"), "s": {"b", "a"}, "arr": np.array([1.0, -0.0])})
    h2 = canonical_json_sha256({"p": "/tmp/a", "s": ["a", "b"], "arr": [1.0, 0.0]})
    assert h1 == h2


def test_contracts_duplicates_ref_map_and_blank_event_name(tmp_path: Path) -> None:
    errs_dup = validate_hardware_sorting_contract(
        electrode_type="silicon_probe",
        sorting_mode="grouped",
        sorter_name="mountainsort5",
        sorting_groups={"G1": ["C1", "C1", "C2"]},
        spike_reference="none",
        has_real_geometry=True,
    )
    assert any("duplicate" in e["message"].lower() for e in errs_dup), errs_dup

    errs_map = validate_hardware_sorting_contract(
        electrode_type="silicon_probe",
        sorting_mode="grouped",
        sorter_name="mountainsort5",
        sorting_groups={"G1": ["C1", "C2"]},
        reference_groups={"R1": ["C1", "C2", "C3", "C4"]},
        sorting_reference_map={"G1": "R_MISSING"},
        spike_reference="cmr",
        spike_reference_scope="hardware_group",
        has_real_geometry=True,
    )
    assert any("R_MISSING" in e["message"] for e in errs_map), errs_map

    f1 = tmp_path / "R1.npy"
    np.save(f1, np.zeros((100, 2), dtype=np.float32))
    rec_df = pd.DataFrame(
        [
            {
                "recording_id": "R1",
                "file_path": str(f1),
                "group": "Ctrl",
                "animal_id": "A1",
                "wb_input_reference": "hardware_native",
                "lfp_input_reference": "hardware_native",
            }
        ]
    )
    ev_df = pd.DataFrame([{"recording_id": "R1", "event_id": "E1", "event_name": np.nan, "event_time_s": 1.0}])
    _, _, issues, rep = validate_analysis_contracts(rec_df, ev_df, experimental_design="independent")
    assert not rep["valid"] and any("event_name" in m for m in issues["message"].tolist())


def test_reference_unmapped_to_mapped_cross_region_guard() -> None:
    geom = {f"C{i}": (0.0, float(i * 25.0)) for i in range(6)}
    regs = {"C0": "CA1", "C1": "CA1", "C2": "CA1"}  # C3..C5 unmapped
    nbrs = build_annulus_neighbors(
        list(geom.keys()),
        geom,
        inner_radius_um=10.0,
        outer_radius_um=100.0,
        region_by_channel=regs,
        allow_cross_region_reference=False,
    )
    # Unmapped C3 must NOT pull mapped CA1 contacts into its reference set!
    assert all(n not in regs for n in nbrs["C3"]), f"Unmapped contact pulled mapped CA1 neighbors: {nbrs['C3']}"
    assert all(regs.get(n) == "CA1" for n in nbrs["C2"]), f"CA1 pulled unmapped neighbor: {nbrs['C2']}"

    with pytest.raises(ValueError, match="Cross-region"):
        audit_cross_region_reference(
            {"G1": ["C0", "C1", "C3", "C4"]},
            regs,
            allow_cross_region_reference=False,
        )


def test_qc_quantized_lfp_rail_immunity_and_short_nan_survival_post_demotion() -> None:
    # 1) 10-bit quantized 8 Hz LFP theta sine wave must NOT fail low_resolution or trigger false rail masks
    sf = 500.0
    t = np.arange(0.0, 20.0, 1.0 / sf)
    rng = np.random.default_rng(7)
    raw_lfp = np.column_stack(
        [np.round(40.0 * np.sin(2.0 * np.pi * 8.0 * t) + rng.normal(0.0, 2.0, t.size)) for _ in range(4)]
    ).astype(np.float32)
    rec_lfp = _SimpleMemRecording(raw_lfp, sf)
    qc_df, _ = compute_channel_qc(rec_lfp, recording_id="R_LFP", stream_domain="LFP")
    assert qc_df["is_usable"].all(), qc_df[["channel_id", "is_usable", "exclude_reason"]]
    _, bad_lfp, _ = scan_artifacts_closed_loop(rec_lfp, qc_df, recording_id="R_LFP", stream_domain="LFP")
    assert bad_lfp.empty, f"Quantized LFP triggered false artifact masks: {bad_lfp}"

    # 2) Short <3 ms global NaN dropout MUST survive channel demotion in closed-loop scan!
    sf_w = 10000.0
    n_w = int(12.0 * sf_w)
    sig_w = rng.normal(0.0, 5.0, size=(n_w, 4)).astype(np.float32)
    # Force channel 3 to be demoted (> 8% contact-local huge burst)
    sig_w[int(2.0 * sf_w) : int(3.2 * sf_w), 3] += 4000.0
    # Inject a 1.5 ms global NaN dropout across ALL channels at t = 6.0 s (< 3 ms min_dur!)
    sig_w[int(6.0 * sf_w) : int(6.0015 * sf_w), :] = np.nan
    rec_w = _SimpleMemRecording(sig_w, sf_w)
    qc_w, _ = compute_channel_qc(rec_w, recording_id="R_W", stream_domain="WBC")
    qc_eff, bad_w, _ = scan_artifacts_closed_loop(rec_w, qc_w, recording_id="R_W", stream_domain="WBC")
    assert not bool(qc_eff.loc[qc_eff["channel_id"] == "WB04", "is_usable"].iloc[0])
    # Verify t=6.0 s is covered in bad_w!
    cov_6s = ((bad_w["start_s"] <= 6.0005) & (bad_w["stop_s"] >= 6.001)).any()
    assert cov_6s, f"Short 1.5 ms global NaN dropout was lost during post-demotion rebuild: {bad_w}"


def test_drift_audit_detects_rigid_axial_translation() -> None:
    sf = 10000.0
    dur_s = 120.0
    n = int(dur_s * sf)
    rng = np.random.default_rng(42)
    sig = rng.normal(0.0, 5.0, size=(n, 8)).astype(np.float32)
    # 1 ms negative spike template
    wf = -np.exp(-0.5 * ((np.arange(15) - 7.0) / 2.0) ** 2).astype(np.float32)
    # Rigid axial probe shift: ch 0..3 drop in amplitude (120 -> 60 uV), ch 4..7 rise (60 -> 120 uV)
    # Cohort median stays ~0%, but opposite-sign per-channel shifts expose rigid axial translation!
    for s_t in np.arange(0.5, dur_s - 0.5, 0.25):
        k = int(round(s_t * sf))
        frac = s_t / dur_s
        for ch in range(4):
            amp = 120.0 * (1.0 - 0.5 * frac)
            sig[k : k + len(wf), ch] += amp * wf
        for ch in range(4, 8):
            amp = 60.0 * (1.0 + 1.0 * frac)
            sig[k : k + len(wf), ch] += amp * wf
    rec = _SimpleMemRecording(sig, sf)
    _, summary = audit_recording_drift(
        rec,
        recording_id="R_AXIAL",
        usable_channel_ids=rec.get_channel_ids(),
        drift_cfg={"bin_duration_sec": 30.0},
    )
    assert summary["primary_status"] == "AMPLITUDE_DRIFT_OR_MICROMOTION", summary
    assert summary["spike_amp_p90_abs_relative_change"] >= 0.25, summary


def test_sorting_isolation_distance_bg_scaling_and_hill_isi_numerator() -> None:
    rng = np.random.default_rng(123)
    # Fast-firing isolated unit (600 spikes) with 400 sampled background windows out of 5000 clean bg windows
    u_feat = rng.normal(0.0, 1.0, size=(600, 6))
    bg_feat = rng.normal(8.0, 1.0, size=(400, 6))
    iso_map = _compute_isolation_metrics_by_unit(
        {"u1": u_feat},
        bg_feat,
        unit_total_spikes={"u1": 600},
        background_total_windows=5000,
    )
    iso_dist, l_rat = iso_map["u1"]
    assert np.isfinite(iso_dist) and iso_dist > 20.0, iso_map
    assert np.isfinite(l_rat) and l_rat < 0.05, iso_map

    # Hill et al. (2011) ISI violations ratio with effective dead-time censoring (R3-A2-D1):
    # 1) Sub-tau_c duplicates (0.2 ms < tau_c=0.5 ms) MUST NOT be hidden as 0.0; eff_tau_c shrinks to min(isi)=0.2 ms.
    # 2) Dead-time-respecting spikes (min(isi)=1.0 ms >= tau_c=0.5 ms) use full configured tau_c=0.5 ms.
    sf = 10000.0
    sig = rng.normal(0.0, 5.0, size=(int(10.0 * sf), 1)).astype(np.float32)
    rec = _SimpleMemRecording(sig, sf, channel_ids=["WB01"])
    sp_sub_censored = np.array([1.0, 1.0002, 2.0, 2.0002, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    sp_post_censored = np.array([1.0, 1.0010, 2.0, 2.0010, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    qm_df, _, _ = _compute_unit_metrics_and_templates(
        recording_id="R1",
        sorting_mode="per_channel",
        sorter_name="mock_threshold",
        mask_key="WB01",
        channel_ids=["WB01"],
        wave_recording=rec,
        unit_spikes_s={"1": sp_sub_censored, "2": sp_post_censored},
        analysis_spans=[(0.0, 10.0)],
        curation_cfg={"isi_threshold_ms": 2.0},
        censored_period_ms=0.5,
    )
    by_uid = qm_df.set_index("unit_id")
    exp_sub = 2.0 / (2.0 * (0.002 - 0.0002) * (10.0 ** 2) / 10.0)
    exp_post = 2.0 / (2.0 * (0.002 - 0.0005) * (10.0 ** 2) / 10.0)
    assert float(by_uid.loc["1", "isi_violations_ratio"]) == pytest.approx(exp_sub, rel=1e-6), by_uid
    assert float(by_uid.loc["2", "isi_violations_ratio"]) == pytest.approx(exp_post, rel=1e-6), by_uid


def test_phy_import_rejects_kslabel_and_ambiguous_multigroup(tmp_path: Path) -> None:
    qm_path = tmp_path / "qm.parquet"
    qm = pd.DataFrame(
        [
            {"unit_key": "G1__u1", "unit_id": "1", "mask_key": "G1", "auto_tier": "strict_sua"},
            {"unit_key": "G2__u1", "unit_id": "1", "mask_key": "G2", "auto_tier": "strict_sua"},
        ]
    )
    qm.to_parquet(qm_path, index=False)

    # 1) Automatic cluster_KSLabel.tsv must be rejected!
    phy_ks = tmp_path / "phy_ks"
    phy_ks.mkdir()
    (phy_ks / "cluster_KSLabel.tsv").write_text("cluster_id\tKSLabel\n1\tgood\n", encoding="utf-8")
    with pytest.raises(ReviewRefused, match="KSLabel"):
        import_phy_curation(phy_ks, qm_path, {}, reviewer="DrTest", recording_id="R1")

    # 2) Bare unit_id '1' across multi-group sorting (G1__u1 and G2__u1) must fail closed!
    phy_amb = tmp_path / "phy_amb"
    phy_amb.mkdir()
    (phy_amb / "cluster_group.tsv").write_text("cluster_id\tgroup\n1\tgood\n", encoding="utf-8")
    with pytest.raises(ReviewRefused, match="(?i)ambiguous"):
        import_phy_curation(phy_amb, qm_path, {}, reviewer="DrTest", recording_id="R1")


def test_lfp_staggered_neuropixels_bipolar_causal_phase_pooled_coupling_and_cap1_ppc() -> None:
    sf = 1000.0
    dur_s = 12.0
    t = np.arange(0.0, dur_s, 1.0 / sf)
    # 2-column staggered silicon probe (Neuropixels style: col x=0 and col x=32, interleaved y!)
    geom = pd.DataFrame(
        [
            {"channel_id": "C0", "x_um": 0.0, "y_um": 0.0, "shank_id": 0},
            {"channel_id": "C1", "x_um": 32.0, "y_um": 20.0, "shank_id": 0},
            {"channel_id": "C2", "x_um": 0.0, "y_um": 40.0, "shank_id": 0},
            {"channel_id": "C3", "x_um": 32.0, "y_um": 60.0, "shank_id": 0},
        ]
    )
    # Linear vertical gradient across depth so vertical bipolar differences are non-zero 6 Hz theta
    theta = 50.0 * np.cos(2.0 * np.pi * 6.0 * t)
    tr = np.column_stack([1.0 * theta, 1.2 * theta, 2.0 * theta, 2.2 * theta]).astype(np.float32)
    ref_arr, ref_ids, _ = apply_lfp_rereference(tr, ["C0", "C1", "C2", "C3"], mode="bipolar_adjacent", geometry_df=geom)
    # Per-column vertical pairing: C0-C2 and C1-C3 (NO zigzag C0-C1!)
    assert ref_ids == ["C0-C2", "C1-C3"], f"Expected per-column vertical pairs, got {ref_ids}"

    # Causal pre-onset phase on staggered bipolar probe must succeed (NOT 100% NaN!)
    rec = _SimpleMemRecording(tr, sf, channel_ids=["C0", "C1", "C2", "C3"])
    ev_df = pd.DataFrame([{"recording_id": "R1", "event_id": "E1", "event_name": "stim", "event_time_s": 6.0}])
    ph_df = compute_causal_event_pre_onset_phases_from_recording(
        rec,
        ["C0", "C1", "C2", "C3"],
        recording_id="R1",
        events_df=ev_df,
        phase_band=(4.0, 8.0),
        rereference_mode="bipolar_adjacent",
        geometry_df=geom,
    )
    assert not ph_df.empty and set(ph_df["channel_id"]) == {"C0-C2", "C1-C3"}
    assert ph_df["phase_rad"].notna().all(), ph_df

    # Multi-span pooled coupling eliminates short-span bias on uncorrelated white noise
    rng = np.random.default_rng(99)
    noise = rng.standard_normal((int(30.0 * sf), 2)).astype(np.float32)
    spans_10 = [(float(i * 3), float(i * 3 + 2.5)) for i in range(10)]
    segs_10 = [noise[int(a * sf) : int(b * sf)] for a, b in spans_10]
    cpl_rows = pairwise_coupling_by_band_multi_span(
        segs_10, sf, ["C0", "C1"], {"theta": (4.0, 8.0)}, nperseg_sec=1.0, edge_trim_sec=0.1
    )
    assert cpl_rows and cpl_rows[0]["coherence"] < 0.25, cpl_rows[0]

    # Single-channel (cap=1) Spike-Field PPC prevents laminar anti-phase dipole cancellation!
    # Unit on C0 fires strictly at theta peak of C1 (nearest contact); C2 is opposite-phase (-theta)!
    lfp_dip = np.column_stack([theta, theta, -theta]).astype(np.float32)
    geom_dip = pd.DataFrame(
        [
            {"channel_id": "C0", "x_um": 0.0, "y_um": 0.0},
            {"channel_id": "C1", "x_um": 0.0, "y_um": 20.0},
            {"channel_id": "C2", "x_um": 0.0, "y_um": 200.0},
        ]
    )
    reg_dip = pd.DataFrame(
        [
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "C0", "region": "CA1"},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "C1", "region": "CA1"},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "C2", "region": "CA1"},
        ]
    )
    peak_times = np.arange(3.0, 9.0, 1.0 / 6.0)
    units_dip = pd.DataFrame([{"unit_key": "u1", "peak_channel_id": "C0", "mask_key": "C0"}])
    ppc_df = compute_spike_field_ppc(
        lfp_dip,
        sf,
        ["C0", "C1", "C2"],
        recording_id="R1",
        unit_spike_trains={"u1": peak_times},
        clean_spans_by_channel={"C0": [(0.0, dur_s)], "C1": [(0.0, dur_s)], "C2": [(0.0, dur_s)]},
        curated_units_df=units_dip,
        regions_df=reg_dip,
        geometry_df=geom_dip,
        bands={"theta": (4.0, 8.0)},
        edge_trim_sec=1.0,
    )
    assert float(ppc_df["spike_field_ppc"].iloc[0]) > 0.90, ppc_df
    assert str(ppc_df["channel_id"].iloc[0]) == "C1", ppc_df

    # extract_causal_decimated_lfp(return_nonfinite_mask=True) tracks raw NaN causally (0-bit lookahead!)
    tr_nf = np.ones((2000, 2), dtype=np.float32)
    tr_nf[1000, 0] = np.nan  # at 1000 raw frames -> decimated frame 100 (step=10)
    rec_nf = _SimpleMemRecording(tr_nf, sf=10000.0, channel_ids=["C0", "C1"])
    c_tr, c_sf, c_step, c_del, c_nf = extract_causal_decimated_lfp(
        rec_nf, ["C0", "C1"], target_sf_hz=1000.0, return_nonfinite_mask=True
    )
    assert c_tr.shape == c_nf.shape
    assert not bool(c_nf[:100, 0].any()), "Causal nonfinite mask leaked backward before raw NaN frame!"
    assert bool(c_nf[100, 0]) and not bool(c_nf[:, 1].any())


def test_downstream_events_inference_and_taxonomy_maturation() -> None:
    # 1) Short-baseline PSTH z-score fallback + cross-event overlap check
    clk = ExposureClock("R1", 30.0)
    ev_eng = EventEpochEngine(clk, overlap_policy="exclude")
    ev_df = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "E1", "event_name": "tone", "event_time_s": 5.0},
            {"recording_id": "R1", "event_id": "E2", "event_name": "tone", "event_time_s": 12.0},
            {"recording_id": "R1", "event_id": "E3", "event_name": "tone", "event_time_s": 20.0},
            {"recording_id": "R1", "event_id": "X1", "event_name": "shock", "event_time_s": 12.5},
        ]
    )
    ret_cross, _ = ev_eng.audit_event_overlaps(
        ev_df,
        event_name="tone",
        baseline_start_s=-0.2,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=1.0,
        check_cross_event_names=True,
    )
    assert set(ret_cross["event_id"]) == {"E1", "E3"}

    # Short 0.2s baseline with 0.25s bins (<2 full bins!) -> falls back to across-trial SEM (finite z-score!)
    sp_u = np.array([4.85, 5.1, 5.2, 11.82, 11.88, 12.1, 12.2, 20.1, 20.2])
    _, sum_df, psth_df = ev_eng.measure_event_responses(
        {"u1": sp_u},
        ev_df,
        event_name="tone",
        pre_s=0.25,
        post_s=1.0,
        baseline_start_s=-0.2,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=1.0,
        bin_s=0.25,
    )
    assert "early_phasic_blanked_trials" in sum_df.columns
    assert psth_df["baseline_z_rate"].notna().any(), psth_df

    # 2) Friedman complete-case descriptives + Kendall's W + paired_contrasts(fdr_scope='global')
    recs_p = pd.DataFrame(
        [
            {"recording_id": f"A{i}_{g}", "animal_id": f"A{i}", "group": g}
            for i in range(1, 8)
            for g in ("Pre", "Mid", "Post")
        ]
    )
    inf_p = SubjectInferenceEngine(recs_p, experimental_design="paired", minimum_n_for_test=6)
    rows_f = []
    for i in range(1, 8):
        rows_f.append({"inference_unit_id": f"A{i}", "group": "Pre", "analysis_label": "L1", "val": 1.0 + 0.1 * i})
        rows_f.append({"inference_unit_id": f"A{i}", "group": "Mid", "analysis_label": "L1", "val": 3.0 + 0.1 * i})
        if i <= 6:  # A7 missing Post -> must be dropped from complete-case means!
            rows_f.append({"inference_unit_id": f"A{i}", "group": "Post", "analysis_label": "L1", "val": 6.0 + 0.1 * i})
    f_res = inf_p.compare_groups(pd.DataFrame(rows_f), value_column="val")
    assert f_res["primary_test"].iloc[0] == "friedman_repeated"
    assert int(f_res["n_unpaired_dropped"].iloc[0]) == 1
    assert int(f_res["n_Pre"].iloc[0]) == 6
    assert f_res["effect_size_name"].iloc[0] == "kendalls_w"
    assert np.isclose(float(f_res["effect_size"].iloc[0]), 1.0, atol=1e-6)

    # compute_unit_adaptation_slopes includes own_valid_trial_span & own_delta_hz_per_trial_span
    tr_sl = pd.DataFrame(
        [
            {"recording_id": "R1", "unit_key": "u1", "trial_index": 0, "delta_rate_hz": 1.0, "included_for_paired_response": True},
            {"recording_id": "R1", "unit_key": "u1", "trial_index": 4, "delta_rate_hz": 5.0, "included_for_paired_response": True},
        ]
    )
    sl_df = compute_unit_adaptation_slopes(tr_sl)
    assert np.isclose(float(sl_df["own_valid_trial_span"].iloc[0]), 4.0)
    assert np.isclose(float(sl_df["own_delta_hz_per_trial_span"].iloc[0]), 1.0)

    # 3) Taxonomy: 2-animal single-animal cluster rejection (Animal A vs Animal B must collapse to K=1!)
    rng = np.random.default_rng(77)
    u_rows = []
    for i in range(15):
        u_rows.append(
            {
                "unit_key": f"A1_u{i}",
                "animal_id": "A1",
                "trough_to_peak_ms_upsampled": float(0.25 + rng.normal(0.0, 0.02)),
                "half_width_ms_upsampled": float(0.12 + rng.normal(0.0, 0.01)),
                "peak_to_trough_ratio": float(0.75 + rng.normal(0.0, 0.03)),
            }
        )
        u_rows.append(
            {
                "unit_key": f"A2_u{i}",
                "animal_id": "A2",
                "trough_to_peak_ms_upsampled": float(0.75 + rng.normal(0.0, 0.02)),
                "half_width_ms_upsampled": float(0.32 + rng.normal(0.0, 0.01)),
                "peak_to_trough_ratio": float(0.35 + rng.normal(0.0, 0.03)),
            }
        )
    tax = PhenotypeTaxonomyEngine(min_cluster_size=5, n_subsamples=10, random_seed=77)
    _, _, meta = tax.fit_waveform_strata(pd.DataFrame(u_rows))
    assert meta["best_k"] == 1, f"2-animal batch effect leaked into K>1: {meta}"
    assert len(meta["features_used"]) == 3


# ===========================================================================
# Round 2 4D Audit Regression Tests (Waves 1–3)
# ===========================================================================
def test_r2_staged_transaction_preserves_manifest_and_contracts_guard_edges(tmp_path: Path) -> None:
    from ephysflow.contracts import validate_analysis_contracts, validate_hardware_sorting_contract
    from ephysflow.provenance import read_run_manifest, staged_output_transaction, write_run_manifest

    # 1. staged_output_transaction must NEVER delete run_manifest.json when old manifest listed it in produced_files
    out_d = tmp_path / "tx_out"
    out_d.mkdir()
    mf_p = out_d / "run_manifest.json"
    write_run_manifest(
        mf_p,
        command="test:init",
        inputs=[],
        config={"v": 1},
        extra={"produced_files": ["old_table.csv", "run_manifest.json"]},
    )
    (out_d / "old_table.csv").write_text("a\n1\n", encoding="utf-8")

    with staged_output_transaction(out_d, legacy_owned_files=["old_table.csv"]) as stage:
        (stage / "new_table.csv").write_text("b\n2\n", encoding="utf-8")
        write_run_manifest(
            stage / "run_manifest.json",
            command="test:updated",
            inputs=[],
            config={"v": 2},
            extra={"produced_files": ["new_table.csv"]},
        )

    assert mf_p.is_file()
    assert not (out_d / "old_table.csv").exists()
    assert (out_d / "new_table.csv").is_file()
    mf_after = read_run_manifest(mf_p)
    assert mf_after is not None and mf_after["command"] == "test:updated"

    # 2. EMPTY_TETRODE_GROUP rejected in validate_hardware_sorting_contract
    hw_issues = validate_hardware_sorting_contract(
        electrode_type="tetrode",
        sorting_mode="grouped",
        tetrode_groups={"TT1": ["CH1", "CH2", "CH3", "CH4"], "TT2": []},
        spike_reference_scope="sorting_group",
    )
    assert any(i["code"] == "EMPTY_TETRODE_GROUP" for i in hw_issues), hw_issues

    # 3. +inf event/epoch timestamps and blank epoch_id rejected by validate_analysis_contracts
    rec_df = pd.DataFrame(
        [{"recording_id": "R1", "animal_id": "A1", "group": "G1", "file_path": "/tmp/fake.bin"}]
    )
    ev_inf = pd.DataFrame(
        [{"recording_id": "R1", "event_id": "E1", "event_name": "stim", "event_time_s": float("inf")}]
    )
    ep_bad = pd.DataFrame(
        [{"recording_id": "R1", "epoch_id": "   ", "phase": "base", "start_s": 0.0, "stop_s": float("inf")}]
    )
    _, _, issues_df, _ = validate_analysis_contracts(rec_df, events=ev_inf, epochs=ep_bad)
    codes = set(issues_df["code"])
    assert "INVALID_EVENT_TIMES" in codes, issues_df
    assert "BLANK_EPOCH_ID" in codes, issues_df
    assert "INVALID_EPOCH_BOUNDS" in codes, issues_df


def test_r2_explicit_reference_region_scope_and_overlap_fail_closed() -> None:
    import spikeinterface.core as si
    from ephysflow.reference import apply_explicit_reference

    rng = np.random.default_rng(123)
    tr = rng.normal(0.0, 10.0, size=(3000, 4)).astype(np.float32)
    rec = si.NumpyRecording(traces_list=tr, sampling_frequency=1000.0, channel_ids=["C0", "C1", "C2", "C3"])

    # Auto-group by region when scope='region' and reference_groups=None
    ref_rec, nb_map = apply_explicit_reference(
        rec,
        method="cmr",
        scope="region",
        reference_groups=None,
        region_by_channel={"C0": "CA1", "C1": "CA1", "C2": "PFC", "C3": "PFC"},
    )
    assert ref_rec.get_num_channels() == 4
    assert set(nb_map.keys()) == {"C0", "C1", "C2", "C3"}
    assert set(nb_map["C0"]) == {"C1"} and set(nb_map["C2"]) == {"C3"}

    # Overlapping explicit groups must fail closed
    with pytest.raises(ValueError, match="Overlapping reference groups"):
        apply_explicit_reference(
            rec,
            method="cmr",
            scope="hardware_group",
            reference_groups={"G1": ["C0", "C1"], "G2": ["C1", "C2"]},
        )

    # Unknown scope must fail closed
    with pytest.raises(ValueError, match="Reference scope must be"):
        apply_explicit_reference(
            rec,
            method="cmr",
            scope="typo_scope",
            reference_groups={"G1": ["C0", "C1"]},
        )


def test_r2_isolation_metric_low_rate_solo_unit_and_passes_strict_isi() -> None:
    import spikeinterface.core as si
    from ephysflow.sorting import _compute_isolation_metrics_by_unit, _compute_unit_metrics_and_templates

    rng = np.random.default_rng(7)
    # Solo unit with n_true=25 clean spikes far from 200 background noise points
    u_feats = rng.normal(loc=15.0, scale=0.5, size=(25, 4))
    bg_feats = rng.normal(loc=0.0, scale=1.0, size=(200, 4))
    iso = _compute_isolation_metrics_by_unit({"u1": u_feats}, bg_feats, unit_total_spikes={"u1": 25})
    iso_dist, l_ratio = iso["u1"]
    assert l_ratio < 1e-3, f"Well-separated solo unit L-ratio collapsed: {iso['u1']}"
    assert iso_dist > 20.0, f"Well-separated solo unit isolation distance collapsed: {iso['u1']}"

    # passes_strict MUST enforce isi_viol_frac even when isi_viol_ratio is low on a low-rate unit
    sf = 10000.0
    n_s = int(20.0 * sf)
    traces = rng.normal(0.0, 5.0, size=(n_s, 1)).astype(np.float32)
    # Inject 30 strong negative spikes with 3 refractory-violating pairs (10% ISI violation fraction!)
    sp_frames = []
    for k in range(27):
        f0 = 2000 + k * 6500
        sp_frames.append(f0)
        if k < 3:
            sp_frames.append(f0 + 8)  # 0.8 ms < 1.5 ms refractory period
    for f in sp_frames:
        traces[f, 0] = -120.0
        traces[f + 2, 0] = 40.0
    rec = si.NumpyRecording(traces_list=traces, sampling_frequency=sf, channel_ids=["CH0"])
    cur_cfg = {
        "isi_threshold_ms": 1.5,
        "min_spikes": 10,
        "strict_min_snr": 3.0,
        "strict_min_presence_ratio": 0.5,
        "strict_max_isi_violation_ratio": 50.0,  # artificially high ratio threshold
        "strict_max_isi_violation_fraction": 0.02,  # 2% hard fraction cap
        "strict_max_amplitude_cutoff": 0.5,
        "strict_max_l_ratio": 10.0,
        "strict_min_isolation_distance": 0.0,
        "usable_min_presence_ratio": 0.5,
        "usable_max_isi_violation_fraction": 0.25,
    }
    qm, _, _ = _compute_unit_metrics_and_templates(
        recording_id="R1",
        sorting_mode="per_channel",
        sorter_name="mock",
        mask_key="CH0",
        channel_ids=["CH0"],
        wave_recording=rec,
        unit_spikes_s={"u1": np.asarray(sorted(sp_frames), dtype=np.float64) / sf},
        analysis_spans=[(0.0, 20.0)],
        curation_cfg=cur_cfg,
        censored_period_ms=0.0,
    )
    assert float(qm.loc[0, "isi_violation_fraction"]) > 0.05
    assert str(qm.loc[0, "auto_tier"]) != "strict"


def test_r2_causal_pre_onset_fractional_substep_phase_accuracy() -> None:
    import spikeinterface.core as si
    from ephysflow.lfp import compute_causal_event_pre_onset_phases_from_recording

    sf = 2000.0  # step=2 decimation to 1000 Hz -> odd frames sit exactly +0.5 ms past decimated sample!
    t = np.arange(int(12.0 * sf), dtype=float) / sf
    freq = 60.0  # high gamma where 0.5 ms truncation previously caused -10.8 deg phase bias!
    sig = (50.0 * np.cos(2.0 * np.pi * freq * t)).astype(np.float32)[:, None]
    rec = si.NumpyRecording(traces_list=sig, sampling_frequency=sf, channel_ids=["L01"])

    # Place events strictly on ODD raw frames (t = k + 0.0005 s)
    ev_ts = [4.0005, 5.5005, 7.0005, 8.5005]
    ev_df = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": f"E{i}", "event_name": "stim", "event_time_s": ts}
            for i, ts in enumerate(ev_ts)
        ]
    )
    out = compute_causal_event_pre_onset_phases_from_recording(
        rec,
        ["L01"],
        recording_id="R1",
        events_df=ev_df,
        target_sf_hz=1000.0,
        phase_band=(45.0, 75.0),
        filter_cycles=4.0,
        causal_qc_cfg={"artifact_z_thresh": 100.0, "max_abs_uV": 1e6},
    )
    assert len(out) == len(ev_ts)
    errs_deg = []
    for ts, ph in zip(ev_ts, out["phase_rad"].to_numpy(float)):
        true_ph = (2.0 * np.pi * freq * ts) % (2.0 * np.pi)
        diff = abs(np.degrees(np.angle(np.exp(1j * (ph - true_ph)))))
        errs_deg.append(float(diff))
    assert max(errs_deg) < 4.0, f"Fractional sub-step causal phase bias persisted: {errs_deg}"


def test_r2_inference_near_ties_kw_min_p_downgrade_remap_and_unpaired_count() -> None:
    import math

    # 1. Sub-1e-12 floating-point jitter in constant values -> not_estimable_zero_variance (NEVER p<0.05!)
    recs_6 = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"A{i}", "group": "Ctrl" if i < 3 else "Drug"} for i in range(6)]
    )
    eng_ind = SubjectInferenceEngine(recs_6, experimental_design="independent", minimum_n_for_test=6)
    jitter_tbl = pd.DataFrame(
        [
            {"inference_unit_id": f"A{i}", "group": "Ctrl" if i < 3 else "Drug", "analysis_label": "L1", "y": 1.0 + (0.0 if i < 3 else 1e-15)}
            for i in range(6)
        ]
    )
    st_mwu = eng_ind.compare_groups(jitter_tbl, value_column="y", primary_test="mannwhitney_u")
    assert st_mwu.loc[0, "test_status"] == "not_estimable_zero_variance"
    assert np.isnan(float(st_mwu.loc[0, "p_value"]))

    # 2. Kruskal-Wallis min_achievable_p_value uses exact k! symmetry for unequal group sizes [2, 3, 4]
    recs_9 = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"A{i}", "group": "G1" if i < 2 else ("G2" if i < 5 else "G3")} for i in range(9)]
    )
    eng_kw = SubjectInferenceEngine(recs_9, experimental_design="independent", minimum_n_for_test=6)
    kw_tbl = pd.DataFrame(
        [
            {"inference_unit_id": f"A{i}", "group": "G1" if i < 2 else ("G2" if i < 5 else "G3"), "analysis_label": "L1", "y": float(i)}
            for i in range(9)
        ]
    )
    st_kw = eng_kw.compare_groups(kw_tbl, value_column="y", primary_test="kruskal_wallis", group_order=["G1", "G2", "G3"])
    exp_kw_min_p = 6.0 / (math.factorial(9) // (math.factorial(2) * math.factorial(3) * math.factorial(4)))
    assert np.isclose(float(st_kw.loc[0, "min_achievable_p_value"]), exp_kw_min_p, atol=1e-12)

    # 3. Sub-animal paired auto-downgrade remaps primary_test='wilcoxon_paired' -> 'mannwhitney_u' without raising
    recs_pair = pd.DataFrame(
        [{"recording_id": f"R{i}_{g}", "animal_id": f"A{i}", "group": g} for i in range(3) for g in ("Pre", "Post")]
    )
    eng_p = SubjectInferenceEngine(recs_pair, experimental_design="paired", minimum_n_for_test=4)
    sub_u = pd.DataFrame(
        [
            {"recording_id": f"R{i}_Pre", "unit_key": f"u_pre_{i}_{k}", "y": 1.0 + 0.1 * k}
            for i in range(3)
            for k in range(2)
        ]
        + [
            {"recording_id": f"R{i}_Post", "unit_key": f"u_post_{i}_{k}", "y": 5.0 + 0.1 * k}
            for i in range(3)
            for k in range(2)
        ]
    )
    sub_agg = eng_p.aggregate_to_inference_units(sub_u, level="entity")
    st_down = eng_p.compare_groups(sub_agg, value_column="y", primary_test="wilcoxon_paired", group_order=["Pre", "Post"])
    assert st_down.loc[0, "experimental_design"] == "independent"
    assert st_down.loc[0, "primary_test"] == "mannwhitney_u"

    # 4. Asymmetric unpaired drop count: A_pre_only (Pre) + A_post_only (Post) -> n_unpaired_dropped == 2!
    recs_asym = pd.DataFrame(
        [{"recording_id": f"R{i}_{g}", "animal_id": f"A{i}", "group": g} for i in range(6) for g in ("Pre", "Post")]
        + [
            {"recording_id": "R_only_pre", "animal_id": "A_pre", "group": "Pre"},
            {"recording_id": "R_only_post", "animal_id": "A_post", "group": "Post"},
        ]
    )
    tbl_asym = pd.DataFrame(
        [
            {"inference_unit_id": f"A{i}", "group": g, "analysis_label": "L1", "y": (1.0 if g == "Pre" else 3.0) + 0.2 * i}
            for i in range(6)
            for g in ("Pre", "Post")
        ]
        + [
            {"inference_unit_id": "A_pre", "group": "Pre", "analysis_label": "L1", "y": 9.0},
            {"inference_unit_id": "A_post", "group": "Post", "analysis_label": "L1", "y": 11.0},
        ]
    )
    st_asym = SubjectInferenceEngine(recs_asym, experimental_design="paired", minimum_n_for_test=6).compare_groups(
        tbl_asym, value_column="y", group_order=["Pre", "Post"]
    )
    assert int(st_asym.loc[0, "n_unpaired_dropped"]) == 2


def test_r2_spikeglx_multishank_meta_geometry_extraction(tmp_path: Path) -> None:
    from ephysflow.cli_human.excel_sheet import _extract_spikeglx_geometry_from_meta

    meta_p = tmp_path / "sess_g0_t0.imec1.ap.meta"
    meta_p.write_text(
        "~snsGeomMap=(NP2013,4,250,70)(0:0:0:1)(1:32:15:1)(2:0:30:1)\n"
        "~snsChanMap=(384,0,1)(AP10;0:0)(AP20;1:1)(AP30;2:2)\n",
        encoding="utf-8",
    )
    gdf = _extract_spikeglx_geometry_from_meta(meta_p)
    assert list(gdf["channel_id"]) == ["imec1.ap#AP10", "imec1.ap#AP20", "imec1.ap#AP30"]
    assert list(gdf["x_um"]) == [0.0, 282.0, 500.0]
    assert list(gdf["shank_id"]) == [0, 1, 2]


def test_r2_precheck_sharded_convergence_and_skip_completed_invalidation(tmp_path: Path) -> None:
    from typer.testing import CliRunner
    from ephysflow.cli import app
    from ephysflow.cli_human.excel_sheet import read_excel_workbook, write_excel_workbook
    from ephysflow.paths import RecordingLayout
    from ephysflow.provenance import read_run_manifest

    rng = np.random.default_rng(2025)
    sf = 2000.0
    n = int(8.0 * sf)
    raw_d = tmp_path / "raw_pre_shard"
    raw_d.mkdir()
    for rid in ("R1", "R2"):
        sig = rng.normal(0.0, 5.0, size=(n, 2)).astype(np.float32)
        np.save(raw_d / f"{rid}.npy", sig)

    proj = tmp_path / "proj_pre_shard"
    runner = CliRunner()
    res_init = runner.invoke(app, ["init", "--raw-dir", str(raw_d), "--out", str(proj), "--fs", "2000"])
    assert res_init.exit_code == 0, res_init.output

    sh_p = proj / "experiment_sheet.xlsx"
    sh = read_excel_workbook(sh_p)
    sh["Recordings"]["group"] = ["Ctrl", "Drug"]
    sh["Recordings"]["animal_id"] = ["M01", "M02"]
    sh["Recordings"]["wb_input_reference"] = "hardware_native"
    sh["Recordings"]["lfp_input_reference"] = "hardware_native"
    hw = sh["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sh["Hardware"] = hw.reset_index()
    sh["Events"] = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "ev1", "event_name": "stim", "event_time_s": "3.0"},
            {"recording_id": "R2", "event_id": "ev1", "event_name": "stim", "event_time_s": "3.0"},
        ]
    )
    write_excel_workbook(sh_p, sh)

    deriv = proj / "derivatives"
    mf_p = deriv / "qc_precheck_manifest.json"

    # Shard 1: R1 only -> partial precheck (no cohort seal yet)
    r_s1 = runner.invoke(app, ["precheck", str(proj), "--recording-id", "R1"])
    assert r_s1.exit_code == 0, r_s1.output
    assert not mf_p.exists()

    # Shard 2: R2 -> converges with R1's per-recording manifest into full cohort seal!
    r_s2 = runner.invoke(app, ["precheck", str(proj), "--recording-id", "R2"])
    assert r_s2.exit_code == 0, r_s2.output
    assert mf_p.is_file()
    mf = read_run_manifest(mf_p)
    assert mf is not None
    rates_map = (mf.get("extra") or {}).get("actual_stream_sampling_rates_hz") or {}
    assert set(rates_map.keys()) == {"R1", "R2"}

    lay_r1 = RecordingLayout(deriv, "R1", sorting_mode="per_channel", sorter="mock_threshold")
    lay_r2 = RecordingLayout(deriv, "R2", sorting_mode="per_channel", sorter="mock_threshold")
    ph_r1_p = lay_r1.lfp / "event_pre_onset_phases.parquet"
    ph_r2_p = lay_r2.lfp / "event_pre_onset_phases.parquet"
    mtime_r1_before = ph_r1_p.stat().st_mtime_ns
    mtime_r2_before = ph_r2_p.stat().st_mtime_ns

    # Unchanged inputs + --skip-completed -> skips cleanly!
    r_skip = runner.invoke(app, ["precheck", str(proj), "--skip-completed"])
    assert r_skip.exit_code == 0, r_skip.output
    assert ph_r1_p.stat().st_mtime_ns == mtime_r1_before
    assert ph_r2_p.stat().st_mtime_ns == mtime_r2_before

    # Modify R1's Events in experiment_sheet.xlsx -> --skip-completed MUST recompute R1 while skipping R2!
    sh2 = read_excel_workbook(sh_p)
    sh2["Events"] = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "ev1", "event_name": "stim", "event_time_s": "3.0"},
            {"recording_id": "R1", "event_id": "ev2", "event_name": "stim", "event_time_s": "5.0"},
            {"recording_id": "R2", "event_id": "ev1", "event_name": "stim", "event_time_s": "3.0"},
        ]
    )
    write_excel_workbook(sh_p, sh2)
    r_upd = runner.invoke(app, ["precheck", str(proj), "--skip-completed"])
    assert r_upd.exit_code == 0, r_upd.output
    ph_r1_df = pd.read_parquet(ph_r1_p)
    assert ph_r1_df["event_id"].nunique() == 2
    assert ph_r2_p.stat().st_mtime_ns == mtime_r2_before


# ==============================================================================
# Round 3 Maturation Regression Tests (covering all Round-2 4D Audit findings)
# ==============================================================================


def test_r3_nullable_string_dtype_contracts_intervals_and_unknown_geom_rec() -> None:
    from ephysflow.contracts import validate_analysis_contracts
    from ephysflow.intervals import domain_masks_for_recording

    recs = pd.DataFrame([{"recording_id": "R1", "animal_id": "A1", "group": "Ctrl", "duration_s": 10.0}])
    # Nullable StringDtype with non-numeric cell -> pd.to_numeric produces pd.NA; MUST fail closed cleanly!
    bad_ev = pd.DataFrame(
        {
            "recording_id": pd.array(["R1", "R1"], dtype="string"),
            "event_id": pd.array(["E1", "E2"], dtype="string"),
            "event_name": pd.array(["stim", "stim"], dtype="string"),
            "event_time_s": pd.array(["not_a_num", "3.0"], dtype="string"),
        }
    )
    bad_ep = pd.DataFrame(
        {
            "recording_id": pd.array(["R1"], dtype="string"),
            "epoch_id": pd.array(["EP1"], dtype="string"),
            "phase": pd.array(["base"], dtype="string"),
            "start_s": pd.array(["bad"], dtype="string"),
            "stop_s": pd.array(["5.0"], dtype="string"),
        }
    )
    bad_geom = pd.DataFrame(
        {
            "recording_id": pd.array(["R_UNKNOWN", "R1", "R1"], dtype="string"),
            "channel_id": pd.array(["CH0", "CH0", "CH0"], dtype="string"),
            "x_um": pd.array(["bad", "0.0", "0.0"], dtype="string"),
            "y_um": pd.array(["0.0", "10.0", "20.0"], dtype="string"),
        }
    )
    _, _, issues_df, report = validate_analysis_contracts(
        recs,
        bad_ev,
        experimental_design="independent",
        epochs=bad_ep,
        geometry=bad_geom,
    )
    codes = set(issues_df["code"].astype(str))
    assert not report["valid"]
    assert "INVALID_EVENT_TIMES" in codes, issues_df
    assert "INVALID_EPOCH_BOUNDS" in codes, issues_df
    assert "INVALID_GEOMETRY_COORDS" in codes, issues_df
    assert "UNKNOWN_GEOMETRY_RECORDING" in codes, issues_df
    assert "DUPLICATE_GEOMETRY_CHANNEL" in codes, issues_df

    # domain_masks_for_recording fails closed cleanly on nullable pd.NA without TypeError
    m_bad = pd.DataFrame(
        {
            "recording_id": pd.array(["R1", "R1"], dtype="string"),
            "stream_id": pd.array(["WBC", "WBC"], dtype="string"),
            "channel_id": pd.array(["CH0", "CH0"], dtype="string"),
            "start_s": pd.array(["bad", "2.0"], dtype="string"),
            "stop_s": pd.array(["3.0", "4.0"], dtype="string"),
        }
    )
    with pytest.raises(ValueError, match="non-finite"):
        domain_masks_for_recording(m_bad, "R1", domain="WBC")
    m_ok = m_bad.iloc[1:].copy()
    assert domain_masks_for_recording(m_ok, "R1", domain="WBC") == [(2.0, 4.0)]


def test_r3_streaming_float64_aec_accuracy_and_bipartite_pair_indices() -> None:
    from ephysflow.lfp import pairwise_coupling_by_band_multi_span

    sf = 1000.0
    n = 120_000  # 120 s (> 65536 streaming block!)
    t = np.arange(n, dtype=np.float64) / sf
    # Large carrier amplitude (1000 uV) with tiny 1 uV shared slow envelope modulation ->
    # previously vulnerable to float32 sum-of-squares catastrophic cancellation!
    env_mod = 1000.0 + 1.0 * np.sin(2.0 * np.pi * 0.15 * t)
    s0 = env_mod * np.cos(2.0 * np.pi * 10.0 * t)
    s1 = env_mod * np.cos(2.0 * np.pi * 10.0 * t + 0.4)
    s2 = (1000.0 + 1.0 * np.cos(2.0 * np.pi * 0.23 * t)) * np.cos(2.0 * np.pi * 10.0 * t + 1.1)
    tr = np.column_stack([s0, s1, s2]).astype(np.float32)

    full_df = pd.DataFrame(
        pairwise_coupling_by_band_multi_span(
            [tr], sf, ["L0", "L1", "L2"], {"alpha": (8.0, 13.0)},
        )
    )
    row_01 = full_df.loc[(full_df["channel_i"] == "L0") & (full_df["channel_j"] == "L1")].iloc[0]
    assert float(row_01["amplitude_envelope_correlation"]) > 0.99, row_01.to_dict()
    assert float(row_01["orth_amplitude_envelope_correlation"]) > 0.90, row_01.to_dict()
    assert float(row_01["ppc"]) > 0.98, row_01.to_dict()

    # Sparse bipartite pair_indices mode returns ONLY requested pair (0, 1) with identical metrics!
    sub_df = pd.DataFrame(
        pairwise_coupling_by_band_multi_span(
            [tr], sf, ["L0", "L1", "L2"], {"alpha": (8.0, 13.0)},
            pair_indices=(np.array([0]), np.array([1])),
        )
    )
    assert len(sub_df) == 1
    assert sub_df.iloc[0]["channel_i"] == "L0" and sub_df.iloc[0]["channel_j"] == "L1"
    for col in ("coherence", "wpli_debiased", "plv", "ppc", "amplitude_envelope_correlation", "orth_amplitude_envelope_correlation"):
        assert np.isclose(float(sub_df.iloc[0][col]), float(row_01[col]), rtol=1e-5, atol=1e-6), col


def test_r3_channel_mua_sorting_jobs_items_and_isolation_duration_invariance(tmp_path: Path) -> None:
    import spikeinterface.core as si
    from ephysflow.config import load_config
    from ephysflow.reference import apply_explicit_reference
    from ephysflow.sorting import _compute_isolation_metrics_by_unit, sort_recording

    rng = np.random.default_rng(303)
    sf = 5000.0
    n_s = int(6.0 * sf)
    traces = rng.normal(0.0, 5.0, size=(n_s, 4)).astype(np.float32)
    for k in range(20):
        f0 = 1000 + k * 1200
        traces[f0, 0] = -80.0
        traces[f0 + 50, 2] = -75.0
    rec = si.NumpyRecording(traces_list=traces, sampling_frequency=sf, channel_ids=["C0", "C1", "C2", "C3"])

    # R2-A1-D7: hardware_group without reference_groups MUST fail closed
    with pytest.raises(ValueError, match="reference_groups"):
        apply_explicit_reference(rec, method="car", scope="hardware_group", reference_groups=None)

    # R2-A2-D1 P0: sort_recording with overlapping hardware_group reference_groups & channel MUA MUST unpack sorting_jobs.items() cleanly!
    pcfg = load_config(None)
    pcfg["sorting"]["enable_channel_mua"] = True
    hw_cfg = {
        "electrode_type": "microwire",
        "sorting_mode": "per_channel",
        "sorter_name": "mock_threshold",
        "spike_reference": "car",
        "spike_reference_scope": "hardware_group",
        "reference_groups": {"G1": ["C0", "C1", "C2"], "G2": ["C1", "C2", "C3"]},
        "sorting_reference_map": {"C0": "G1", "C1": "G1", "C2": "G2", "C3": "G2"},
        "allow_overlapping_reference_groups": True,
    }
    res_sort = sort_recording(
        rec,
        recording_id="R1",
        usable_channel_ids=["C0", "C1", "C2", "C3"],
        bad_intervals=pd.DataFrame(columns=["recording_id", "stream_id", "channel_id", "start_s", "stop_s", "reason"]),
        hardware_cfg=hw_cfg,
        pipeline_cfg=pcfg,
        sorting_dir=tmp_path / "sorting_out",
        prepared_wbc_dir=tmp_path / "prepared_wbc",
        input_reference_status="hardware_native",
    )
    assert res_sort["n_mua_channels"] == 4, res_sort

    # R2-A2-D3: background scaling in isolation metrics is decoupled from other units' spike counts
    u1 = rng.normal(loc=8.0, scale=1.0, size=(30, 4))
    u2_small = rng.normal(loc=-8.0, scale=1.0, size=(30, 4))
    u2_huge = rng.normal(loc=-8.0, scale=1.0, size=(30, 4))
    bg = rng.normal(loc=0.0, scale=1.0, size=(200, 4))
    iso_a = _compute_isolation_metrics_by_unit({"u1": u1, "u2": u2_small}, bg, unit_total_spikes={"u1": 30, "u2": 30})
    iso_b = _compute_isolation_metrics_by_unit({"u1": u1, "u2": u2_huge}, bg, unit_total_spikes={"u1": 30, "u2": 30000})
    # u1's L-ratio and isolation distance should NOT collapse just because u2 fired 1000x more spikes!
    assert abs(iso_a["u1"][1] - iso_b["u1"][1]) < 0.05 * max(1.0, iso_a["u1"][1])


def test_r3_closed_loop_majority_quorum_and_drift_insufficient_data() -> None:
    import spikeinterface.core as si
    from ephysflow.drift_audit import audit_recording_drift
    from ephysflow.qc import compute_channel_qc, scan_artifacts_closed_loop

    rng = np.random.default_rng(77)
    sf = 1000.0
    n_s = int(20.0 * sf)
    # 6 channels: channels 0 and 1 share a 15% broken-contact glitch (2/6 < majority 4/6 -> MUST both be demoted!)
    traces = rng.normal(0.0, 10.0, size=(n_s, 6)).astype(np.float32)
    burst_noise = rng.normal(0.0, 2500.0, size=3000).astype(np.float32)
    traces[4000:7000, 0] = burst_noise
    traces[4000:7000, 1] = burst_noise
    rec = si.NumpyRecording(traces_list=traces, sampling_frequency=sf, channel_ids=[f"CH{i}" for i in range(6)])
    qc_cfg = {
        "max_masked_fraction_per_channel": 0.10,
        "artifact_z_thresh": 12.0,
        "artifact_window_s": 0.25,
        "artifact_merge_gap_s": 0.1,
        "artifact_pad_s": 0.05,
        "wbc_max_abs_uV": 2000.0,
    }
    ch_qc, _ = compute_channel_qc(rec, recording_id="R1", stream_domain="WBC", qc_cfg=qc_cfg)
    assert int(ch_qc["is_usable"].sum()) == 6, ch_qc
    qc_eff, _, _ = scan_artifacts_closed_loop(
        rec, ch_qc, recording_id="R1", stream_domain="WBC", qc_cfg=qc_cfg
    )
    demoted = set(qc_eff.loc[~qc_eff["is_usable"].astype(bool), "channel_id"].astype(str))
    assert {"CH0", "CH1"} <= demoted, f"Paired broken channels escaped majority-quorum demotion: {demoted}"
    assert not ({"CH2", "CH3", "CH4", "CH5"} & demoted)

    # Drift audit on < 1.0 s recording -> no KeyError, status == INSUFFICIENT_DATA
    short_rec = si.NumpyRecording(traces_list=traces[:400, :2], sampling_frequency=sf, channel_ids=["CH0", "CH1"])
    d_df, d_sum = audit_recording_drift(
        short_rec, recording_id="R_SHORT", usable_channel_ids=["CH0", "CH1"], drift_cfg={"bin_sec": 1.0}
    )
    assert d_df.empty
    assert d_sum["primary_status"] == "INSUFFICIENT_DATA"

    # Drift audit on 10s recording completely masked -> status == INSUFFICIENT_DATA (never STABLE!)
    med_rec = si.NumpyRecording(traces_list=traces[:10000, :2], sampling_frequency=sf, channel_ids=["CH0", "CH1"])
    bad_mask_df = pd.DataFrame(
        [{"recording_id": "R_MASK", "stream_id": "WBC", "channel_id": "", "start_s": 0.0, "stop_s": 9.5}]
    )
    _, d_sum_masked = audit_recording_drift(
        med_rec,
        recording_id="R_MASK",
        usable_channel_ids=["CH0", "CH1"],
        bad_intervals=bad_mask_df,
        drift_cfg={"bin_sec": 2.0},
    )
    assert d_sum_masked["primary_status"] == "INSUFFICIENT_DATA"


def test_r3_inference_scale_invariance_wilcoxon_ties_and_1_animal_taxonomy() -> None:
    from ephysflow.downstream.taxonomy import PhenotypeTaxonomyEngine

    recs = pd.DataFrame(
        [{"recording_id": f"R{i}_{g}", "animal_id": f"A{i}", "group": g} for i in range(6) for g in ("Pre", "Post")]
    )
    eng = SubjectInferenceEngine(recs, experimental_design="paired", minimum_n_for_test=6)
    vals_base = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    vals_post = np.array([2.0, 3.0 + 1e-14, 4.0, 5.0, 6.0, 7.0])
    tbl_unit = pd.DataFrame(
        [{"inference_unit_id": f"A{i}", "group": "Pre", "analysis_label": "L1", "y": vals_base[i]} for i in range(6)]
        + [{"inference_unit_id": f"A{i}", "group": "Post", "analysis_label": "L1", "y": vals_post[i]} for i in range(6)]
    )
    tbl_tiny = tbl_unit.copy()
    tbl_tiny["y"] = tbl_tiny["y"] * 1e-13  # V^2 LFP scale (< 1e-12 absolute floor!)
    st_unit = eng.compare_groups(tbl_unit, value_column="y", primary_test="wilcoxon_paired", group_order=["Pre", "Post"])
    st_tiny = eng.compare_groups(tbl_tiny, value_column="y", primary_test="wilcoxon_paired", group_order=["Pre", "Post"])
    assert st_tiny.loc[0, "test_status"] == "tested"
    assert np.isclose(float(st_unit.loc[0, "p_value"]), float(st_tiny.loc[0, "p_value"]), rtol=1e-10, atol=1e-12)

    # 1-animal subset inside a 2-animal cohort MUST retain K=1 (never split 1 animal's units into 2 clusters!)
    recs_tax = pd.DataFrame(
        [
            {"recording_id": "R1", "animal_id": "A1", "group": "Ctrl"},
            {"recording_id": "R2", "animal_id": "A2", "group": "Drug"},
        ]
    )
    rng = np.random.default_rng(19)
    wf_df = pd.DataFrame(
        [
            {
                "recording_id": "R1",
                "unit_key": f"u{i}",
                "trough_to_peak_ms_upsampled": (0.25 if i < 10 else 0.75) + float(rng.normal(0, 0.02)),
                "negative_half_width_ms_upsampled": (0.12 if i < 10 else 0.35) + float(rng.normal(0, 0.01)),
                "peak_to_trough_ratio_upsampled": (1.5 if i < 10 else 0.4) + float(rng.normal(0, 0.05)),
            }
            for i in range(20)
        ]
    )
    model = PhenotypeTaxonomyEngine(k_max=3, min_cluster_size=5)
    _, _, meta_tax = model.fit_waveform_strata(wf_df, recordings_df=recs_tax)
    assert meta_tax["best_k"] == 1, f"1-animal subset split into K={meta_tax['best_k']}: {meta_tax}"

    # annotate_exploratory_rs_fs works cleanly even when trough_to_peak_ms_upsampled column is missing!
    ann_missing = PhenotypeTaxonomyEngine.annotate_exploratory_rs_fs(wf_df.drop(columns=["trough_to_peak_ms_upsampled"]))
    assert set(ann_missing["putative_rs_fs_exploratory"]) == {"waveform_invalid"}
    ann_present = PhenotypeTaxonomyEngine.annotate_exploratory_rs_fs(wf_df)
    assert set(ann_present["putative_rs_fs_exploratory"]) == {"putative_narrow_FS_proxy", "putative_broad_RS_proxy"}


def test_r3_exposure_clock_lfp_reref_negative_start_events_validation_and_excel_na(tmp_path: Path) -> None:
    from ephysflow.cli_human.excel_sheet import compile_experiment_sheet, read_excel_workbook, write_excel_workbook
    from ephysflow.downstream.events import EventEpochEngine
    from ephysflow.downstream.exposure import ExposureClock

    # ExposureClock with bipolar LFP reref & negative active_start_s
    masks_df = pd.DataFrame(
        [
            {"recording_id": "R1", "stream_id": "LFP", "channel_id": "L01", "start_s": -2.0, "stop_s": 1.0, "reason": "artifact"},
            {"recording_id": "R1", "stream_id": "LFP", "channel_id": "L02", "start_s": 4.0, "stop_s": 5.0, "reason": "artifact"},
        ]
    )
    clk = ExposureClock(
        recording_id="R1",
        total_duration_s=10.0,
        bad_intervals=masks_df,
        domain="LFP",
        active_start_s=-5.0,
        lfp_rereference_mode="bipolar_pairs",
        lfp_channel_ids=["L01", "L02"],
    )
    spans = clk.clean_spans(-5.0, 10.0, mask_key="L01-L02")
    assert spans == [(-5.0, -2.0), (1.0, 4.0), (5.0, 10.0)], spans

    # build_onset_relative_epochs rejects NaN event_time_s and non-increasing rules
    ev_eng = EventEpochEngine(ExposureClock("R1", 100.0))
    ev_nan = pd.DataFrame([{"recording_id": "R1", "event_id": "E1", "event_name": "stim", "event_time_s": float("nan")}])
    with pytest.raises(ValueError, match="non-finite"):
        ev_eng.build_onset_relative_epochs(ev_nan, event_name="stim", rules={"base": (-10.0, 0.0)})
    ev_ok = pd.DataFrame([{"recording_id": "R1", "event_id": "E1", "event_name": "stim", "event_time_s": 20.0}])
    with pytest.raises(ValueError, match="non-increasing"):
        ev_eng.build_onset_relative_epochs(ev_ok, event_name="stim", rules={"bad": (5.0, 5.0)})

    # compile_experiment_sheet survives nullable pd.NA cells & extracts .lf.meta geometry!
    raw_d = tmp_path / "raw_sglx_lf"
    raw_d.mkdir()
    ap_bin = raw_d / "sess_g0_t0.imec0.ap.bin"
    ap_meta = raw_d / "sess_g0_t0.imec0.ap.meta"
    lf_bin = raw_d / "sess_g0_t0.imec0.lf.bin"
    lf_meta = raw_d / "sess_g0_t0.imec0.lf.meta"
    ap_bin.write_bytes(b"\x00" * 16)
    lf_bin.write_bytes(b"\x00" * 16)
    ap_meta.write_text("~snsGeomMap=(NP1000,1,0,32)(0:0:0:1)\n~snsChanMap=(1,0,1)(AP0;0:0)\n", encoding="utf-8")
    lf_meta.write_text("~snsGeomMap=(NP1000,1,0,32)(0:0:0:1)\n~snsChanMap=(1,0,1)(LF0;0:0)\n", encoding="utf-8")
    from typer.testing import CliRunner
    from ephysflow.cli import app
    proj = tmp_path / "proj_lf"
    r_init = CliRunner().invoke(app, ["init", "--raw-dir", str(raw_d), "--out", str(proj)])
    assert r_init.exit_code == 0, r_init.output
    wb = read_excel_workbook(proj / "experiment_sheet.xlsx")
    assert "imec0.lf#LF0" in set(wb["Geometry"]["channel_id"].astype(str))
    # Inject nullable StringDtype pd.NA into optional columns and compile
    wb["Recordings"] = wb["Recordings"].astype("string")
    wb["Recordings"].loc[0, "group"] = "Ctrl"
    wb["Recordings"].loc[0, "animal_id"] = "A1"
    wb["Recordings"].loc[0, "wb_input_reference"] = "hardware_native"
    wb["Recordings"].loc[0, "lfp_input_reference"] = "hardware_native"
    wb["Recordings"].loc[0, "notes"] = pd.NA
    hw = wb["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    wb["Hardware"] = hw.reset_index()
    write_excel_workbook(proj / "experiment_sheet.xlsx", wb)
    compiled = compile_experiment_sheet(proj / "experiment_sheet.xlsx", proj / "compiled_meta")
    assert compiled["n_recordings"] == 1


def test_r4_upstream_core_audit_fixes(tmp_path: Path) -> None:
    import spikeinterface.core as sc
    from ephysflow.config import load_config
    from ephysflow.contracts import validate_analysis_contracts, validate_input_reference_status
    from ephysflow.intervals import domain_masks_for_recording
    from ephysflow.io import _calibrate_openephys_sync_sampling_rate
    from ephysflow.provenance import staged_output_transaction, stale_manifest_inputs
    from ephysflow.qc import compute_channel_qc, scan_artifacts_closed_loop
    from ephysflow.reference import apply_explicit_reference, audit_cross_region_reference

    # R3-A1-D1 (P0): 16-ch global state shift (80 -> 300 uV SD) preserves all 16 channels,
    # while 2/16 uniquely drifting channels are demoted and 14/16 stay usable.
    rng = np.random.default_rng(42)
    sf = 1000.0
    n_ch = 16
    n_frames = int(30.0 * sf)
    ch_ids = [f"CH{i:02d}" for i in range(n_ch)]
    # 1) Global physiological state shift across all 16 channels in second half
    traces_global = rng.normal(0.0, 80.0, size=(n_frames, n_ch)).astype(np.float32)
    traces_global[n_frames // 2 :, :] = rng.normal(0.0, 300.0, size=(n_frames - n_frames // 2, n_ch)).astype(np.float32)
    rec_g = sc.NumpyRecording([traces_global], sampling_frequency=sf, channel_ids=ch_ids)
    rec_g.set_channel_gains(np.ones(n_ch, dtype=float))
    rec_g.set_channel_offsets(np.zeros(n_ch, dtype=float))
    qc_g, _ = compute_channel_qc(rec_g, recording_id="R_GLOB", stream_domain="LFP")
    qc_g_eff, _, _ = scan_artifacts_closed_loop(
        rec_g, qc_g, recording_id="R_GLOB", stream_domain="LFP", qc_cfg={"scan_chunk_sec": 2.0}
    )
    assert int(qc_g_eff["is_usable"].sum()) == n_ch, qc_g_eff[["channel_id", "is_usable", "qc_reason", "full_scan_unique_noise_drift_fraction"]]

    # 2) Isolated 2/16 channel drift in second half -> only those 2 channels demoted
    traces_iso = rng.normal(0.0, 40.0, size=(n_frames, n_ch)).astype(np.float32)
    traces_iso[n_frames // 2 :, :2] = rng.normal(0.0, 300.0, size=(n_frames - n_frames // 2, 2)).astype(np.float32)
    rec_i = sc.NumpyRecording([traces_iso], sampling_frequency=sf, channel_ids=ch_ids)
    rec_i.set_channel_gains(np.ones(n_ch, dtype=float))
    rec_i.set_channel_offsets(np.zeros(n_ch, dtype=float))
    qc_i, _ = compute_channel_qc(rec_i, recording_id="R_ISO", stream_domain="LFP")
    qc_i_eff, _, _ = scan_artifacts_closed_loop(
        rec_i, qc_i, recording_id="R_ISO", stream_domain="LFP", qc_cfg={"scan_chunk_sec": 2.0}
    )
    demoted = set(qc_i_eff.loc[~qc_i_eff["is_usable"], "channel_id"].astype(str))
    assert demoted == {"CH00", "CH01"}, qc_i_eff[["channel_id", "is_usable", "qc_reason", "full_scan_unique_noise_drift_fraction"]]

    # R3-A1-D2: _calibrate_openephys_sync_sampling_rate must NOT fall through from synchronized_timestamps.npy
    # (0 ppm drift) to unsynchronized timestamps.npy (50 ppm drift).
    oe_dir = tmp_path / "oe_node" / "continuous" / "Neuropix-PXI-100.ProbeA-AP"
    oe_dir.mkdir(parents=True)
    n_ts = 1000
    np.save(oe_dir / "synchronized_timestamps.npy", np.arange(n_ts, dtype=np.float64) / 1000.0)
    np.save(oe_dir / "timestamps.npy", np.arange(n_ts, dtype=np.float64) / (1000.0 * (1.0 + 50e-6)))
    rec_oe = sc.NumpyRecording([np.zeros((n_ts, 2), dtype=np.float32)], sampling_frequency=1000.0)
    rec_oe.neo_reader = type(
        "_FakeNeo",
        (),
        {"_sig_streams": {0: {0: {"0": {"raw_filename": str(oe_dir / "continuous.dat")}}}}},
    )()
    _calibrate_openephys_sync_sampling_rate(rec_oe, oe_dir)
    assert abs(float(rec_oe.get_sampling_frequency()) - 1000.0) < 1e-9
    # Positive control: when synchronized_timestamps.npy is absent, timestamps.npy calibrates the 50 ppm quartz rate
    (oe_dir / "synchronized_timestamps.npy").unlink()
    _calibrate_openephys_sync_sampling_rate(rec_oe, oe_dir)
    assert abs(float(rec_oe.get_sampling_frequency()) - 1000.0 * (1.0 + 50e-6)) < 1e-6

    # R3-A1-D3: validate_input_reference_status blocks bipolar_adjacent & local_laplacian_1d on non-native input
    for mode in ("bipolar_adjacent", "local_laplacian_1d"):
        with pytest.raises(ValueError):
            validate_input_reference_status("online_car", mode, allow_rereference_nonnative_input=False)
    res_none = validate_input_reference_status("online_car", "none", allow_rereference_nonnative_input=False)
    assert res_none["offline_reference_applied"] == "none"

    # R3-A1-D4: Nullable Int64 / category columns in validate_analysis_contracts & domain_masks_for_recording
    recs_null = pd.DataFrame(
        {
            "recording_id": pd.Series(["R1"], dtype="category"),
            "animal_id": pd.Series([101], dtype="Int64"),
            "group": pd.Series(["Ctrl"], dtype="category"),
            "wb_file_path": pd.Series([""], dtype="string"),
            "wb_input_reference": pd.Series(["hardware_native"], dtype="category"),
            "lfp_input_reference": pd.Series(["hardware_native"], dtype="category"),
        }
    )
    _, _, issues_null, _ = validate_analysis_contracts(recs_null, experimental_design="independent")
    assert isinstance(issues_null, pd.DataFrame)
    bad_cat = pd.DataFrame(
        {
            "recording_id": pd.Series(["R1"], dtype="category"),
            "stream_id": pd.Series(["WBC"], dtype="category"),
            "channel_id": pd.Series(["CH00"], dtype="category"),
            "start_s": [1.0],
            "stop_s": [2.0],
        }
    )
    iv_cat = domain_masks_for_recording(bad_cat, "R1", domain="WBC", channel_ids=["CH00"], total_duration_s=10.0)
    assert iv_cat == [(1.0, 2.0)], iv_cat

    # R3-A1-D5: region_by_channel skips None/NaN/pd.NA while preserving literal "NA" (Nucleus Accumbens)
    aud_all_missing = audit_cross_region_reference({"g1": ["CH00", "CH01"]}, {"CH00": pd.NA, "CH01": np.nan})
    assert aud_all_missing["status"] == "no_region_map", aud_all_missing
    with pytest.raises(ValueError, match="<unmapped>"):
        audit_cross_region_reference({"g1": ["CH00", "CH01"]}, {"CH00": "CA1", "CH01": pd.NA})
    aud_nac = audit_cross_region_reference({"g1": ["CH00", "CH01"]}, {"CH00": "NA", "CH01": "NA"})
    assert aud_nac["status"] == "region_safe", aud_nac
    with pytest.raises(ValueError, match="Cross-region"):
        audit_cross_region_reference({"g1": ["CH00", "CH01"]}, {"CH00": "NA", "CH01": "CA1"})
    rec_ref = sc.NumpyRecording([rng.normal(0.0, 10.0, size=(200, 2)).astype(np.float32)], sampling_frequency=1000.0, channel_ids=["CH00", "CH01"])
    ref_out, _ = apply_explicit_reference(
        rec_ref, method="car", scope="sorting_group", reference_groups={"g1": ["CH00", "CH01"]}, region_by_channel={"CH00": pd.NA, "CH01": np.nan}
    )
    assert ref_out.get_num_channels() == 2
    ref_nac, _ = apply_explicit_reference(
        rec_ref, method="car", scope="region", region_by_channel={"CH00": "NA", "CH01": "NA"}
    )
    assert ref_nac.get_num_channels() == 2

    # R3-A1-D6: staged_output_transaction publishes un-declared staged files identically on re-run & cleans stale
    tx_dir = tmp_path / "tx_out"
    with staged_output_transaction(tx_dir) as stage1:
        (stage1 / "a.txt").write_text("v1", encoding="utf-8")
        (stage1 / "run_manifest.json").write_text(
            json.dumps({"inputs": [], "input_fingerprints": {}, "extra": {"produced_files": ["a.txt"]}}),
            encoding="utf-8",
        )
    assert (tx_dir / "a.txt").read_text(encoding="utf-8") == "v1"
    with staged_output_transaction(tx_dir) as stage2:
        (stage2 / "a.txt").write_text("v2", encoding="utf-8")
        (stage2 / "extra.txt").write_text("undeclared_but_staged", encoding="utf-8")
        (stage2 / "old_fp.txt").write_text("tracked_via_fp", encoding="utf-8")
        (stage2 / "run_manifest.json").write_text(
            json.dumps(
                {
                    "inputs": [],
                    "input_fingerprints": {},
                    "extra": {"produced_files": ["a.txt"], "output_fingerprints": {"old_fp.txt": "deadbeef"}},
                }
            ),
            encoding="utf-8",
        )
    assert (tx_dir / "extra.txt").read_text(encoding="utf-8") == "undeclared_but_staged"
    assert (tx_dir / "old_fp.txt").read_text(encoding="utf-8") == "tracked_via_fp"
    with staged_output_transaction(tx_dir) as stage3:
        (stage3 / "a.txt").write_text("v3", encoding="utf-8")
        (stage3 / "run_manifest.json").write_text(
            json.dumps({"inputs": [], "input_fingerprints": {}, "extra": {"produced_files": ["a.txt"]}}),
            encoding="utf-8",
        )
    assert (tx_dir / "a.txt").read_text(encoding="utf-8") == "v3"
    assert not (tx_dir / "old_fp.txt").exists()

    # R3-A1-D7: stale_manifest_inputs flags non-dict fingerprint entries & uncovered manifest["inputs"]
    inp_f = tmp_path / "in.txt"
    inp_f.write_text("abc", encoding="utf-8")
    man_bad = tmp_path / "bad_manifest.json"
    man_bad.write_text(
        json.dumps({"inputs": [str(inp_f)], "input_fingerprints": {"corrupt": "not-a-dict"}}),
        encoding="utf-8",
    )
    stale_res = stale_manifest_inputs(man_bad)
    statuses = {r["status"] for r in stale_res}
    assert "unverifiable" in statuses and len(stale_res) >= 2, stale_res

    # R3-A1-D9: load_config rejects falsy non-dict YAML roots
    for bad_yaml in ("[]\n", "false\n", "0\n", '""\n'):
        yf = tmp_path / "bad_cfg.yaml"
        yf.write_text(bad_yaml, encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(yf)


def test_r4_sorting_lfp_bundle_audit_fixes(tmp_path: Path) -> None:
    import spikeinterface.core as sc
    from ephysflow.core.bundle import verify_bundle_lock_status
    from ephysflow.lfp import _CausalPreOnsetArtifactTracker, compute_spike_field_ppc, pre_onset_phase
    from ephysflow.sorting import _compute_unit_metrics_and_templates, sort_recording

    rng = np.random.default_rng(7)
    sf = 10_000.0
    n_frames = int(10.0 * sf)

    # R3-A2-D1: Hill isi_violations_ratio catches 0.2 ms duplicate spikes (< censored_period_ms=0.5)
    tr_u = rng.normal(0.0, 5.0, size=(n_frames, 2)).astype(np.float32)
    rec_u = sc.NumpyRecording([tr_u], sampling_frequency=sf, channel_ids=["C0", "C1"])
    rec_u.set_channel_gains(np.ones(2, dtype=float))
    rec_u.set_channel_offsets(np.zeros(2, dtype=float))
    base_sp = np.linspace(0.5, 9.5, 50)
    dup_sp = np.sort(np.concatenate([base_sp, base_sp[:10] + 0.0002]))
    m_df, _, _ = _compute_unit_metrics_and_templates(
        recording_id="R1",
        sorting_mode="per_channel",
        sorter_name="mock_threshold",
        mask_key="C0",
        channel_ids=["C0", "C1"],
        wave_recording=rec_u,
        unit_spikes_s={"u0": dup_sp},
        analysis_spans=[(0.0, 10.0)],
        curation_cfg={"isi_threshold_ms": 1.5},
        censored_period_ms=0.5,
    )
    assert float(m_df.loc[0, "isi_violations_ratio"]) > 0.0, m_df[["isi_violation_fraction", "isi_violations_ratio"]]

    # R3-A2-D2 & R3-A2-D3: Channel MUA bandpasses before CMR and unlinks stale MUA when disabled
    tr_mua = rng.normal(0.0, 10.0, size=(int(4.0 * sf), 4)).astype(np.float32)
    rec_mua = sc.NumpyRecording([tr_mua], sampling_frequency=sf, channel_ids=["C0", "C1", "C2", "C3"])
    rec_mua.set_channel_gains(np.ones(4, dtype=float))
    rec_mua.set_channel_offsets(np.zeros(4, dtype=float))
    hw_mua = {
        "electrode_type": "microwire",
        "sorting_mode": "per_channel",
        "sorter_name": "mock_threshold",
        "spike_reference": "cmr",
        "spike_reference_scope": "region",
    }
    pipe_on = {"sorting": {"enable_channel_mua": True}, "filtering": {"spike_band_hz": [300.0, 3000.0]}}
    sort_dir = tmp_path / "sort_mua"
    prep_dir = tmp_path / "prep_mua"
    sort_recording(
        rec_mua,
        recording_id="RM1",
        usable_channel_ids=["C0", "C1", "C2", "C3"],
        bad_intervals=pd.DataFrame(),
        hardware_cfg=hw_mua,
        pipeline_cfg=pipe_on,
        sorting_dir=sort_dir,
        prepared_wbc_dir=prep_dir,
        input_reference_status="hardware_native",
        region_by_channel={"C0": "HPC", "C1": "HPC", "C2": "PFC", "C3": "PFC"},
    )
    assert (sort_dir / "channel_mua_summary.parquet").exists()
    pipe_off = {"sorting": {"enable_channel_mua": False}, "filtering": {"spike_band_hz": [300.0, 3000.0]}}
    sort_recording(
        rec_mua,
        recording_id="RM1",
        usable_channel_ids=["C0", "C1", "C2", "C3"],
        bad_intervals=pd.DataFrame(),
        hardware_cfg=hw_mua,
        pipeline_cfg=pipe_off,
        sorting_dir=sort_dir,
        prepared_wbc_dir=prep_dir,
        input_reference_status="hardware_native",
        region_by_channel={"C0": "HPC", "C1": "HPC", "C2": "PFC", "C3": "PFC"},
    )
    assert not (sort_dir / "channel_mua_summary.parquet").exists()
    assert not (sort_dir / "channel_mua_spikes.parquet").exists()

    # R3-A2-D5: _CausalPreOnsetArtifactTracker rejects a single-sample NaN at raw_onset - 1
    sf_l = 1000.0
    tr_nan = rng.normal(0.0, 5.0, size=(3000, 2)).astype(np.float32)
    tr_nan[1999, 0] = np.nan
    rec_nan = sc.NumpyRecording([tr_nan], sampling_frequency=sf_l, channel_ids=["L0", "L1"])
    rec_nan.set_channel_gains(np.ones(2, dtype=float))
    rec_nan.set_channel_offsets(np.zeros(2, dtype=float))
    tracker = _CausalPreOnsetArtifactTracker(rec_nan, ["L0", "L1"], raw_sf=sf_l, qc_cfg={}, stream_domain="LFP")
    clean_map = tracker.is_clean_by_channel(raw_onset=2000, read_s=1000)
    assert clean_map["L0"] is False and clean_map["L1"] is True, clean_map

    # R3-A2-D6: compute_spike_field_ppc resolves hyphenated Intan bipolar "A-002-A-003" when regions_df=None
    t_l = np.arange(int(12.0 * sf_l), dtype=float) / sf_l
    sig_l = np.column_stack([np.sin(2.0 * np.pi * 6.0 * t_l), np.cos(2.0 * np.pi * 6.0 * t_l)])
    sp_l = np.arange(2.5, 9.5, 1.0 / 6.0)
    cur_u = pd.DataFrame([{"recording_id": "R_PPC", "unit_key": "u0", "peak_channel_id": "A-002"}])
    geom_u = pd.DataFrame(
        [
            {"recording_id": "R_PPC", "channel_id": "A-002", "x_um": 0.0, "y_um": 0.0},
            {"recording_id": "R_PPC", "channel_id": "A-003", "x_um": 0.0, "y_um": 20.0},
            {"recording_id": "R_PPC", "channel_id": "B-001", "x_um": 0.0, "y_um": 500.0},
        ]
    )
    ppc_df = compute_spike_field_ppc(
        sig_l,
        sf_l,
        ["B-001", "A-002-A-003"],
        recording_id="R_PPC",
        unit_spike_trains={"u0": sp_l},
        curated_units_df=cur_u,
        regions_df=None,
        geometry_df=geom_u,
        bands={"theta": (4.0, 8.0)},
    )
    assert not ppc_df.empty and str(ppc_df.loc[0, "channel_id"]) == "A-002-A-003", ppc_df

    # R3-A2-D7: verify_bundle_lock_status fails closed on corrupted qc_precheck_manifest.json
    deriv_corrupt = tmp_path / "deriv_corrupt"
    deriv_corrupt.mkdir(parents=True)
    (deriv_corrupt / "qc_precheck_manifest.json").write_text("{bad json", encoding="utf-8")
    (deriv_corrupt / "bundle_lock.json").write_text(
        json.dumps({"lock_schema_version": "2.0.1", "artifact_hashes": {}, "precheck_source_bindings": {}}),
        encoding="utf-8",
    )
    ok_lk, state_lk, reason_lk, _ = verify_bundle_lock_status(deriv_corrupt)
    assert not ok_lk and state_lk == "pending_relock" and "corrupted" in reason_lk, (ok_lk, state_lk, reason_lk)

    # R3-A2-D11: pre_onset_phase returns band_exceeds_nyquist cleanly when hi >= 0.495*sf
    ph_nyq = pre_onset_phase(np.sin(2.0 * np.pi * 6.0 * t_l[:2000]), 100.0, 1500, 40.0, 55.0)
    assert ph_nyq["method"] == "band_exceeds_nyquist" and np.isnan(ph_nyq["phase_rad"]), ph_nyq


def test_r4_downstream_cli_audit_fixes(tmp_path: Path) -> None:
    from ephysflow.cli_human.commands import _open_row_stream
    from ephysflow.cli_human.excel_sheet import parse_flexible_time_spec
    from ephysflow.cli_human.reports import generate_summary_and_methods
    from ephysflow.downstream.events import EventEpochEngine
    from ephysflow.downstream.exposure import ExposureClock
    from ephysflow.downstream.inference import SubjectInferenceEngine

    # R3-A3-D1 (P0): _open_row_stream opens SpikeGLX .lf.bin + .lf.meta without lfp_sampling_rate_hz
    sglx_d = tmp_path / "sglx_lf"
    sglx_d.mkdir()
    lf_bin = sglx_d / "rec_g0_t0.imec0.lf.bin"
    lf_meta = sglx_d / "rec_g0_t0.imec0.lf.meta"
    raw_i16 = np.zeros((250, 2), dtype=np.int16)
    raw_i16.tofile(lf_bin)
    lf_meta.write_text(
        "fileName=rec_g0_t0.imec0.lf.bin\nfirstSample=0\nsnsApLfSy=0,2,0\nimSampRate=2500.0\nnSavedChans=2\nfileSizeBytes=1000\n"
        "imAiRangeMax=0.6\nimMaxInt=8192\ntypeThis=imec\nimDatPrb_type=21\nimDatPrb_pn=NP2000\n~snsChanMap=(2,0,0)(LF0;0:0)(LF1;1:1)\n",
        encoding="utf-8",
    )
    row_lf = {"recording_id": "R_LF", "lfp_file_path": str(lf_bin), "lfp_sampling_rate_hz": ""}
    rec_lf = _open_row_stream(row_lf, domain="LFP")
    assert abs(float(rec_lf.get_sampling_frequency()) - 2500.0) < 1e-6 and rec_lf.get_num_channels() == 2

    # R3-A3-D2: ExposureClock.from_bundle(..., domain="LFP") honors WBC masks on WBC-derived LFP
    # and resolves separate-LFP CAR channels from lfp_channel_qc.
    class _MiniBundle:
        def __init__(self, lfp_src_dom: str) -> None:
            self.lock_payload = {"lfp_rereference_mode": "car"}
            self._dom = lfp_src_dom
            self.recordings = pd.DataFrame([{"recording_id": "R1"}])
            self.regions = pd.DataFrame()
            self.geometry = pd.DataFrame()

        def lfp_source_domain(self, rid: str) -> str:
            return self._dom

        def clean_interval_map(self, rid: str) -> pd.DataFrame:
            return pd.DataFrame()

        def curated_units(self, rid: str) -> pd.DataFrame:
            return pd.DataFrame()

        def recording_duration_s(self, rid: str) -> float:
            return 10.0

        def bad_intervals(self, rid: str) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {"recording_id": rid, "stream_id": "WBC", "channel_id": "W0", "start_s": 2.0, "stop_s": 3.0},
                    {"recording_id": rid, "stream_id": "LFP", "channel_id": "L1", "start_s": 5.0, "stop_s": 6.0},
                ]
            )

        def channel_qc(self, rid: str) -> pd.DataFrame:
            return pd.DataFrame([{"recording_id": rid, "channel_id": "W0", "is_usable": True}])

        def lfp_channel_qc(self, rid: str) -> pd.DataFrame:
            if self._dom == "WBC":
                return pd.DataFrame()
            return pd.DataFrame(
                [
                    {"recording_id": rid, "channel_id": "L0", "is_usable": True},
                    {"recording_id": rid, "channel_id": "L1", "is_usable": True},
                ]
            )

    clk_wbc_lfp = ExposureClock.from_bundle(_MiniBundle("WBC"), "R1", domain="LFP")
    assert clk_wbc_lfp._mask_domain == "JOINT"
    assert clk_wbc_lfp.clean_spans(0.0, 10.0, mask_key="W0") == [(0.0, 2.0), (3.0, 10.0)]

    clk_sep_lfp = ExposureClock.from_bundle(_MiniBundle("LFP"), "R1", domain="LFP")
    assert clk_sep_lfp._mask_domain == "LFP"
    # L0 under CAR inherits L1's LFP mask (5..6), not W0's WBC mask (2..3)
    assert clk_sep_lfp.clean_spans(0.0, 10.0, mask_key="L0") == [(0.0, 5.0), (6.0, 10.0)]

    # R3-A3-D3: Independent DiD at 1e6 scale with constant +0.1 shift -> zero-variance guard triggers cleanly
    recs_did = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"A{i}", "group": ("Vehicle" if i < 6 else "Drug")} for i in range(12)]
    )
    rows_did = []
    for i in range(12):
        grp = "Vehicle" if i < 6 else "Drug"
        rows_did.append({"inference_unit_id": f"A{i}", "animal_id": f"A{i}", "group": grp, "analysis_label": "pre", "val": 1.0e6})
        rows_did.append({"inference_unit_id": f"A{i}", "animal_id": f"A{i}", "group": grp, "analysis_label": "post", "val": 1.0e6 + 0.1})
    eng_did = SubjectInferenceEngine(recs_did, experimental_design="independent", minimum_n_for_test=6)
    did_out = eng_did.difference_in_differences(
        pd.DataFrame(rows_did), pre_label="pre", post_label="post", value_column="val"
    )
    assert did_out.loc[0, "test_status"] == "not_estimable_zero_variance", did_out
    assert float(did_out.loc[0, "did_mean"]) == 0.0 and float(did_out.loc[0, "hedges_g"]) == 0.0, did_out

    # R3-A3-D4: Constant non-zero baseline PSTH emits NaN baseline_z_rate (never 1e17 blowup)
    ev_eng = EventEpochEngine(ExposureClock("R1", 100.0))
    ev_df = pd.DataFrame(
        [{"recording_id": "R1", "event_id": f"E{i}", "event_name": "stim", "event_time_s": 10.0 + 10.0 * i} for i in range(4)]
    )
    # Exactly 1 spike in every 0.5 s bin across baseline [-2, 0) and response [0, 2) -> constant 2.0 Hz
    sp_const = np.arange(0.25, 99.0, 0.5)
    _, _, psth_df = ev_eng.measure_event_responses(
        {"u0": sp_const},
        ev_df,
        event_name="stim",
        pre_s=2.0,
        post_s=2.0,
        baseline_start_s=-2.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=2.0,
        bin_s=0.5,
    )
    assert not psth_df.empty and bool(psth_df["baseline_z_rate"].isna().all()), psth_df[["mean_rate_hz", "baseline_z_rate"]]

    # R3-A3-D8: Phy curation report detects sibling curation_overrides.csv with "phy:" notes
    rep_dir = tmp_path / "deriv_rep"
    cur_dir = rep_dir / "recordings" / "R1" / "curation"
    cur_dir.mkdir(parents=True)
    pd.DataFrame([{"recording_id": "R1", "unit_key": "u0", "auto_tier": "strict_sua"}]).to_csv(
        cur_dir / "curated_units.csv", index=False
    )
    pd.DataFrame([{"recording_id": "R1", "unit_key": "u0", "manual_label": "good", "note": "phy:good"}]).to_csv(
        cur_dir / "curation_overrides.csv", index=False
    )
    (rep_dir / "bundle_lock.json").write_text(
        json.dumps(
            {
                "recordings": {
                    "R1": {
                        "n_curated_sua_units": 1,
                        "artifacts": {"curated_units": {"relpath": "recordings/R1/curation/curated_units.csv"}},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    _, methods_md = generate_summary_and_methods(rep_dir)
    assert "Phy" in methods_md.read_text(encoding="utf-8")

    # R3-A3-D9: parse_flexible_time_spec rejects booleans and negative/out-of-range colon components
    for bad_t in (True, False, "05:-30", "01:60", "00:00:60"):
        with pytest.raises(ValueError):
            parse_flexible_time_spec(bad_t, duration_s=1000.0)


def test_r5_upstream_core_hardening(tmp_path: Path) -> None:
    import spikeinterface.core as sc
    from types import SimpleNamespace
    from ephysflow.intervals import domain_masks_for_recording
    from ephysflow.io import (
        _match_openephys_stream_dirs,
        _meta_stream_id_str,
        detect_file_format,
        get_recording_start_time_s,
        open_stream_recording,
    )
    from ephysflow.paths import RecordingLayout
    from ephysflow.provenance import staged_output_transaction, stale_manifest_inputs
    from ephysflow.qc import compute_channel_qc, scan_artifacts_closed_loop

    # R4-A1-D2: stale_manifest_inputs flags missing/non-list "inputs" as "unverifiable"
    man_no_inp = tmp_path / "no_inputs_manifest.json"
    man_no_inp.write_text(json.dumps({"input_fingerprints": {}}), encoding="utf-8")
    stale_no_inp = stale_manifest_inputs(man_no_inp)
    assert stale_no_inp and any(x["status"] == "unverifiable" for x in stale_no_inp), stale_no_inp

    # R4-A1-D1: staged_output_transaction rejects non-dict extra, rejects escaping old_owned,
    # and unlinks/replaces leaf symlinks without deleting/clobbering symlink targets!
    tx_bad = tmp_path / "tx_bad_extra"
    with pytest.raises(RuntimeError, match="extra"):
        with staged_output_transaction(tx_bad) as st_b:
            (st_b / "run_manifest.json").write_text(
                json.dumps({"inputs": [], "input_fingerprints": {}, "extra": ["not-a-dict"]}),
                encoding="utf-8",
            )
    tx_sym = tmp_path / "tx_sym"
    with staged_output_transaction(tx_sym) as st1:
        (st1 / "keep.txt").write_text("KEEP_ORIGINAL", encoding="utf-8")
        (st1 / "stale.txt").write_text("STALE_OLD", encoding="utf-8")
        (st1 / "run_manifest.json").write_text(
            json.dumps({"inputs": [], "input_fingerprints": {}, "extra": {"produced_files": ["keep.txt", "stale.txt"]}}),
            encoding="utf-8",
        )
    # Turn stale.txt into a leaf symlink pointing at keep.txt -> re-run omitting stale.txt MUST preserve keep.txt!
    (tx_sym / "stale.txt").unlink()
    (tx_sym / "stale.txt").symlink_to(tx_sym / "keep.txt")
    with staged_output_transaction(tx_sym) as st2:
        (st2 / "keep.txt").write_text("KEEP_V2", encoding="utf-8")
        (st2 / "run_manifest.json").write_text(
            json.dumps({"inputs": [], "input_fingerprints": {}, "extra": {"produced_files": ["keep.txt"]}}),
            encoding="utf-8",
        )
    assert not (tx_sym / "stale.txt").exists() and not (tx_sym / "stale.txt").is_symlink()
    assert (tx_sym / "keep.txt").read_text(encoding="utf-8") == "KEEP_V2"
    # Tampered escaping old_owned path fails closed before touching parent
    (tx_sym / "run_manifest.json").write_text(
        json.dumps({"inputs": [], "input_fingerprints": {}, "extra": {"produced_files": ["../escape.txt"]}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="outside output directory"):
        with staged_output_transaction(tx_sym) as st3:
            (st3 / "keep.txt").write_text("V3", encoding="utf-8")
            (st3 / "run_manifest.json").write_text(
                json.dumps({"inputs": [], "input_fingerprints": {}, "extra": {"produced_files": ["keep.txt"]}}),
                encoding="utf-8",
            )

    # R4-A1-D3: Multi-probe Open Ephys stream resolution picks ProbeB (stream_index=1 / stream_id="1"), not ProbeA
    oe_root = tmp_path / "oe_multiprobe"
    dir_a = oe_root / "ProbeA-AP"
    dir_b = oe_root / "ProbeB-AP"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    np.save(dir_a / "synchronized_timestamps.npy", 10.0 + np.arange(500, dtype=np.float64) / 1000.0)
    np.save(dir_b / "synchronized_timestamps.npy", 25.0 + np.arange(500, dtype=np.float64) / 1000.0)
    hdr_streams = np.array(
        [("ProbeA-AP", "0"), ("ProbeB-AP", "1")],
        dtype=[("name", "U32"), ("id", "U8")],
    )
    fake_neo = SimpleNamespace(
        header={"signal_streams": hdr_streams},
        _sig_streams={
            0: {
                0: {
                    "ProbeA-AP": {"stream_name": "ProbeA-AP", "raw_filename": str(dir_a / "continuous.dat"), "sample_rate": 1000.0, "t_start": 10.0},
                    "ProbeB-AP": {"stream_name": "ProbeB-AP", "raw_filename": str(dir_b / "continuous.dat"), "sample_rate": 1000.0, "t_start": 25.0},
                }
            }
        },
    )
    rec_b = SimpleNamespace(
        neo_reader=fake_neo,
        block_index=0,
        stream_id="1",
        stream_index=1,
        stream_name=None,
        get_num_frames=lambda segment_index=0: 500,
        get_sampling_frequency=lambda: 1000.0,
    )
    dirs_b = _match_openephys_stream_dirs(rec_b, fake_neo)
    assert dirs_b == [dir_b], dirs_b
    assert np.isclose(get_recording_start_time_s(rec_b), 25.0)

    # R4-A1-D6 & R4-A1-D7: open_stream_recording strips list channel_ids, rejects None element; OneBox dir & "0.0" stream_id
    npy_p = tmp_path / "sig2.npy"
    np.save(npy_p, np.zeros((100, 2), dtype=np.float32))
    rec_stripped = open_stream_recording(npy_p, sampling_rate_hz=1000.0, channel_ids=[" WB01 ", " WB02 "])
    assert list(rec_stripped.get_channel_ids()) == ["WB01", "WB02"]
    with pytest.raises(ValueError, match="channel_ids length"):
        open_stream_recording(npy_p, sampling_rate_hz=1000.0, channel_ids=["WB01", None])
    obx_dir = tmp_path / "sglx_obx_run"
    (obx_dir / "run_obx0").mkdir(parents=True)
    (obx_dir / "run_obx0" / "run_t0.obx0.obx.meta").write_text("nSavedChans=2\n", encoding="utf-8")
    (obx_dir / "run_obx0" / "run_t0.obx0.obx.bin").write_bytes(b"\x00" * 16)
    assert detect_file_format(obx_dir) == "spikeglx"
    assert _meta_stream_id_str("0.0") == "0"

    # R4-A1-D4 & R4-A1-D5: Nullable boolean is_usable + category qc_label/qc_reason + <64-frame WBC tail chunk
    rng = np.random.default_rng(51)
    sf_w = 2000.0
    n_f_tail = int(10.0 * sf_w) + 50  # 50-frame (<64) tail chunk!
    t_w = np.arange(n_f_tail, dtype=np.float64) / sf_w
    lfp_wave = (200.0 * np.sin(2.0 * np.pi * 10.0 * t_w))[:, None]
    tr_w = (lfp_wave + rng.normal(0.0, 5.0, size=(n_f_tail, 4))).astype(np.float32)
    rec_w = sc.NumpyRecording([tr_w], sampling_frequency=sf_w, channel_ids=["W0", "W1", "W2", "W3"])
    rec_w.set_channel_gains(np.ones(4, dtype=float))
    rec_w.set_channel_offsets(np.zeros(4, dtype=float))
    qc_w, _ = compute_channel_qc(rec_w, recording_id="R_TAIL", stream_domain="WBC")
    # Convert is_usable to nullable boolean with pd.NA and qc_label/qc_reason to category!
    qc_w["is_usable"] = pd.Series([True, True, True, pd.NA], dtype="boolean")
    qc_w["qc_label"] = qc_w["qc_label"].astype("category")
    qc_w["qc_reason"] = qc_w["qc_reason"].astype("category")
    qc_w_eff, bad_w, _ = scan_artifacts_closed_loop(
        rec_w, qc_w, recording_id="R_TAIL", stream_domain="WBC", qc_cfg={"chunk_duration_sec": 10.0}
    )
    assert bool(qc_w_eff.loc[3, "is_usable"]) is False
    # Clean 50-frame tail chunk MUST NOT produce false end-of-recording shared artifact!
    assert bad_w.empty, bad_w

    # R4-A1-D8 & R4-A1-D9: domain_masks_for_recording strips recording_id whitespace; RecordingLayout rejects ".rec1"
    bad_ws = pd.DataFrame(
        [{"recording_id": " R_WS ", "stream_id": "WBC", "channel_id": "W0", "start_s": 1.0, "stop_s": 2.0}]
    )
    assert domain_masks_for_recording(bad_ws, "R_WS", domain="WBC", channel_ids=["W0"], total_duration_s=10.0) == [(1.0, 2.0)]
    with pytest.raises(ValueError, match="Unsafe recording_id"):
        _ = RecordingLayout(tmp_path, ".rec1").root


def test_r5_sorting_lfp_bundle_downstream_cli_hardening(tmp_path: Path) -> None:
    import datetime as _dt
    import spikeinterface.core as sc
    from ephysflow.cli_human.commands import _update_state
    from ephysflow.cli_human.excel_sheet import _is_excel_datetime_format_code, parse_flexible_time_spec
    from ephysflow.downstream.exposure import ExposureClock
    from ephysflow.downstream.inference import SubjectInferenceEngine, _exact_or_safe_wilcoxon_p
    from ephysflow.downstream.writer import CustomAnalysisWriter
    from ephysflow.lfp import (
        apply_lfp_rereference,
        causal_pre_onset_phase_from_1khz_trace,
        compute_causal_event_pre_onset_phases_from_recording,
        compute_spike_field_ppc,
        extract_antialiased_lfp,
        extract_causal_decimated_lfp,
        pairwise_coupling_by_band_multi_span,
        pre_onset_phase,
    )
    from ephysflow.provenance import _dir_commit_lock
    from ephysflow.sorting import compute_sorting_provenance_binding

    rng = np.random.default_rng(52)

    # R4-A2-D1 & R4-A2-D2: Chunk-capped LFP extraction & row-blocked CMR match exact reference
    sf_raw = 4000.0
    sig_raw = rng.normal(0.0, 20.0, size=(int(6.0 * sf_raw), 4)).astype(np.float32)
    rec_raw = sc.NumpyRecording([sig_raw], sampling_frequency=sf_raw, channel_ids=["C0", "C1", "C2", "C3"])
    rec_raw.set_channel_gains(np.ones(4, dtype=float))
    rec_raw.set_channel_offsets(np.zeros(4, dtype=float))
    c_tr1, c_sf1, _, _, c_nf1 = extract_causal_decimated_lfp(
        rec_raw, ["C0", "C1", "C2", "C3"], target_sf_hz=1000.0, chunk_duration_sec=1.0, return_nonfinite_mask=True
    )
    c_tr2, c_sf2, _, _, c_nf2 = extract_causal_decimated_lfp(
        rec_raw, ["C0", "C1", "C2", "C3"], target_sf_hz=1000.0, chunk_duration_sec=6.0, return_nonfinite_mask=True
    )
    assert c_sf1 == c_sf2 and np.allclose(c_tr1, c_tr2, atol=1e-5) and np.array_equal(c_nf1, c_nf2)
    aa1, _ = extract_antialiased_lfp(rec_raw, ["C0", "C1", "C2", "C3"], target_sf_hz=1000.0, chunk_duration_sec=2.0)
    aa2, _ = extract_antialiased_lfp(rec_raw, ["C0", "C1", "C2", "C3"], target_sf_hz=1000.0, chunk_duration_sec=6.0)
    assert aa1.shape == aa2.shape and np.allclose(aa1, aa2, atol=1e-4)
    cmr_out, _, _ = apply_lfp_rereference(c_tr1, ["C0", "C1", "C2", "C3"], mode="cmr", lfp_input_reference="hardware_native")
    exp_cmr_c0 = c_tr1[:, 0] - np.median(c_tr1[:, 1:], axis=1)
    assert np.allclose(cmr_out[:, 0], exp_cmr_c0, atol=1e-5)

    # R4-A2-D6 & R4-A2-D7: Zero-amplitude LFP -> NaN phase & NaN PPC; coupling coherence <= 1.0, zero-lag oAEC/WPLI == 0.0
    ph_zero = pre_onset_phase(np.zeros(4000, dtype=float), 1000.0, 3000, 4.0, 8.0)
    assert ph_zero["method"] == "degenerate_zero_amplitude" and np.isnan(ph_zero["phase_rad"]), ph_zero
    ph_1k_zero = causal_pre_onset_phase_from_1khz_trace(
        np.zeros(5000, dtype=np.float32),
        sf=1000.0,
        raw_sf=4000.0,
        decimation_step=4,
        aa_delay_samples=4,
        event_time_s=3.5,
        stream_start_time_s=0.0,
        lo_hz=4.0,
        hi_hz=8.0,
    )
    assert ph_1k_zero["method"] == "degenerate_zero_amplitude" and np.isnan(ph_1k_zero["phase_rad"]), ph_1k_zero
    ev_ph = pd.DataFrame([{"recording_id": "R0", "event_id": "E1", "event_name": "stim", "event_time_s": 4.0}])
    rec_zero = sc.NumpyRecording([np.zeros((int(6.0 * sf_raw), 2), dtype=np.float32)], sampling_frequency=sf_raw, channel_ids=["C0", "C1"])
    rec_zero.set_channel_gains(np.ones(2, dtype=float))
    rec_zero.set_channel_offsets(np.zeros(2, dtype=float))
    df_ph_z = compute_causal_event_pre_onset_phases_from_recording(rec_zero, ["C0", "C1"], recording_id="R0", events_df=ev_ph)
    assert len(df_ph_z) == 2 and bool(df_ph_z["phase_rad"].isna().all()) and bool((df_ph_z["method"] == "degenerate_zero_amplitude").all()), df_ph_z
    df_ph_ok = compute_causal_event_pre_onset_phases_from_recording(rec_raw, ["C0", "C1"], recording_id="R0", events_df=ev_ph)
    assert len(df_ph_ok) == 2 and bool(df_ph_ok["phase_rad"].notna().all()), df_ph_ok
    ppc_zero = compute_spike_field_ppc(
        np.zeros((10000, 2), dtype=np.float32),
        1000.0,
        ["L0", "L1"],
        recording_id="R0",
        unit_spike_trains={"u0": np.arange(2.5, 7.5, 0.1)},
        curated_units_df=pd.DataFrame([{"recording_id": "R0", "unit_key": "u0", "peak_channel_id": "L0"}]),
        bands={"theta": (4.0, 8.0)},
    )
    assert ppc_zero.empty or bool(ppc_zero["spike_field_ppc"].isna().all()), ppc_zero
    t_c = np.arange(int(12.0 * 1000.0), dtype=np.float64) / 1000.0
    base_wave = (1.0 + 0.002 * np.sin(2.0 * np.pi * 0.5 * t_c)) * np.sin(2.0 * np.pi * 6.0 * t_c)
    cpl_in = np.column_stack([base_wave, 3.7 * base_wave, np.zeros_like(base_wave)]).astype(np.float32)
    cpl_rows = pairwise_coupling_by_band_multi_span([cpl_in], 1000.0, ["A", "B", "Z"], {"theta": (4.0, 8.0)})
    by_pair = {(r["channel_i"], r["channel_j"]): r for r in cpl_rows}
    assert by_pair[("A", "B")]["coherence"] <= 1.0
    assert abs(by_pair[("A", "B")]["orth_amplitude_envelope_correlation"]) < 1e-6, by_pair[("A", "B")]
    assert abs(by_pair[("A", "B")]["wpli_debiased"]) < 1e-6, by_pair[("A", "B")]
    assert np.isnan(by_pair[("A", "Z")]["coherence"]) and np.isnan(by_pair[("A", "Z")]["ppc"]), by_pair[("A", "Z")]

    # R4-A2-D8: compute_sorting_provenance_binding tracks "n_channels"
    b_n4 = compute_sorting_provenance_binding(
        recording_id="R1", recording_row={"n_channels": 4}, usable_channel_ids=["C0"], bad_intervals=pd.DataFrame(),
        hardware_cfg={"electrode_type": "microwire", "sorting_mode": "per_channel"}, pipeline_cfg={},
    )
    b_n8 = compute_sorting_provenance_binding(
        recording_id="R1", recording_row={"n_channels": 8}, usable_channel_ids=["C0"], bad_intervals=pd.DataFrame(),
        hardware_cfg={"electrode_type": "microwire", "sorting_mode": "per_channel"}, pipeline_cfg={},
    )
    assert b_n4["wbc_stream_spec_sha256"] != b_n8["wbc_stream_spec_sha256"]

    # R4-A3-D1 (P0): _update_state(deriv, locked_dir=deriv) inside _dir_commit_lock(deriv) does NOT self-deadlock
    standalone_deriv = tmp_path / "standalone_deriv"
    standalone_deriv.mkdir()
    with _dir_commit_lock(standalone_deriv):
        _update_state(standalone_deriv, locked_dir=standalone_deriv, phase="precheck_complete")
    assert json.loads((standalone_deriv / "project_state.json").read_text(encoding="utf-8"))["phase"] == "precheck_complete"

    # R4-A3-D3: ExposureClock.from_bundle honors lock_payload["qc_mask_padding_sec"]
    class _PadBundle:
        lock_payload = {"lfp_rereference_mode": "none", "qc_mask_padding_sec": 0.5}
        recordings = pd.DataFrame([{"recording_id": "R1"}])
        regions = pd.DataFrame()
        geometry = pd.DataFrame()
        def lfp_source_domain(self, rid: str) -> str:
            return "LFP"
        def clean_interval_map(self, rid: str) -> pd.DataFrame:
            return pd.DataFrame()
        def curated_units(self, rid: str) -> pd.DataFrame:
            return pd.DataFrame()
        def recording_duration_s(self, rid: str) -> float:
            return 10.0
        def bad_intervals(self, rid: str) -> pd.DataFrame:
            return pd.DataFrame([{"recording_id": rid, "stream_id": "LFP", "channel_id": "L0", "start_s": 4.0, "stop_s": 5.0}])
        def lfp_channel_qc(self, rid: str) -> pd.DataFrame:
            return pd.DataFrame([{"recording_id": rid, "channel_id": "L0", "is_usable": True}])

    clk_pad = ExposureClock.from_bundle(_PadBundle(), "R1", domain="LFP")
    assert clk_pad.clean_spans(0.0, 10.0, mask_key="L0") == [(0.0, 3.5), (5.5, 10.0)]

    # R4-A3-D4 & R4-A3-D5: parse_flexible_time_spec rejects -0:30, 1.5:30, timedelta; elapsed [hh]:mm detected
    for bad_spec in ("-0:30", "-0:05:30", "05:-0", "1.5:30", _dt.timedelta(hours=5), _dt.date(2025, 1, 1)):
        with pytest.raises(ValueError):
            parse_flexible_time_spec(bad_spec, duration_s=1000.0)
    assert _is_excel_datetime_format_code("[hh]:mm") is True
    assert _is_excel_datetime_format_code("[m]:ss.0") is True

    # R4-A3-D6 & R4-A3-D7: Underpowered 1e6-scale DiD -> hedges_g == 0.0; balanced 1e6-scale +-0.1 Wilcoxon -> p == 1.0
    recs_up = pd.DataFrame([{"recording_id": f"R{i}", "animal_id": f"A{i}", "group": ("Vehicle" if i < 2 else "Drug")} for i in range(4)])
    rows_up = [
        {"inference_unit_id": "A0", "animal_id": "A0", "group": "Vehicle", "analysis_label": "pre", "val": 1.0e6},
        {"inference_unit_id": "A0", "animal_id": "A0", "group": "Vehicle", "analysis_label": "post", "val": 1.0e6 + 0.1},
        {"inference_unit_id": "A1", "animal_id": "A1", "group": "Vehicle", "analysis_label": "pre", "val": 1.1e6},
        {"inference_unit_id": "A1", "animal_id": "A1", "group": "Vehicle", "analysis_label": "post", "val": 1.1e6 + 0.1},
        {"inference_unit_id": "A2", "animal_id": "A2", "group": "Drug", "analysis_label": "pre", "val": 1.1e6},
        {"inference_unit_id": "A2", "animal_id": "A2", "group": "Drug", "analysis_label": "post", "val": 1.1e6 + 0.1},
        {"inference_unit_id": "A3", "animal_id": "A3", "group": "Drug", "analysis_label": "pre", "val": 1.2e6},
        {"inference_unit_id": "A3", "animal_id": "A3", "group": "Drug", "analysis_label": "post", "val": 1.2e6 + 0.1},
    ]
    eng_up = SubjectInferenceEngine(recs_up, experimental_design="independent", minimum_n_for_test=6)
    did_up = eng_up.difference_in_differences(pd.DataFrame(rows_up), pre_label="pre", post_label="post", value_column="val")
    assert float(did_up.loc[0, "hedges_g"]) == 0.0 and float(did_up.loc[0, "did_mean"]) == 0.0, did_up
    v1_w = np.array([1.0e6, 1.0e6, 1.0e6, 1.1e6, 1.1e6, 1.1e6], dtype=float)
    v2_w = v1_w + np.array([0.1, 0.1, 0.1, -0.1, -0.1, -0.1], dtype=float)
    p_wil = _exact_or_safe_wilcoxon_p(v2_w - v1_w, 0.0, tie_tol=1.0e-12 * float(np.max(np.abs(v2_w))))
    assert np.isclose(p_wil, 1.0), p_wil

    # R4-A3-D8: CustomAnalysisWriter.write_table rejects "../escape" BEFORE writing outside stage_dir
    out_w = tmp_path / "writer_box" / "run_out"
    out_w.parent.mkdir(parents=True)
    class _DummyWriterBundle:
        lock_file = tmp_path / "bundle_lock.json"
        pinned_input_fingerprints: dict = {}
    _DummyWriterBundle.lock_file.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="escape|Invalid table stem"):
        with CustomAnalysisWriter(_DummyWriterBundle(), out_w, command="custom:test_escape") as cw:
            cw.write_table("../escape", pd.DataFrame([{"x": 1}]))
    assert not (out_w.parent / "escape.parquet").exists() and not (out_w.parent / "escape.csv").exists()


def test_r5_final_seal_hotfixes(tmp_path: Path) -> None:
    from types import SimpleNamespace
    import spikeinterface.core as sc
    from ephysflow.cli_human.excel_sheet import _is_excel_datetime_format_code
    from ephysflow.downstream.inference import SubjectInferenceEngine
    from ephysflow.io import get_recording_start_time_s
    from ephysflow.lfp import (
        compute_spike_field_ppc,
        pairwise_coupling_by_band_multi_span,
        waveform_shape_asymmetry,
        window_lzc_pac_states,
    )
    from ephysflow.provenance import staged_output_transaction
    from ephysflow.qc import scan_artifacts_closed_loop
    from ephysflow.sorting import _select_local_channel_indices

    # R5-S2-D1..D3: High-DC (5000 uV) flat channels MUST emit NaN coupling/PPC/PAC, 0 LZC, 0 waveform cycles!
    sf_l = 1000.0
    n_l = int(20.0 * sf_l)
    t_l = np.arange(n_l, dtype=np.float64) / sf_l
    live_ch = 50.0 * np.sin(2.0 * np.pi * 6.0 * t_l)
    dc_flat_a = np.full(n_l, 5000.0, dtype=np.float32)
    dc_flat_b = np.full(n_l, 5000.0, dtype=np.float32)
    cpl_dc = pairwise_coupling_by_band_multi_span(
        [np.column_stack([live_ch.astype(np.float32), dc_flat_a, dc_flat_b])],
        sf_l,
        ["LIVE", "DC1", "DC2"],
        {"delta": (1.0, 4.0), "theta": (4.0, 8.0)},
    )
    for r_dc in cpl_dc:
        for k_m in ("coherence", "imaginary_coherence", "wpli_debiased", "plv", "ppc", "amplitude_envelope_correlation", "orth_amplitude_envelope_correlation"):
            assert np.isnan(r_dc[k_m]), f"Expected NaN for {k_m} on flat DC channel: {r_dc}"

    # R5-S2-D2: Flat 500 uV inside clean span [5, 19] with 5000 uV masked artifact at [0.5, 1.5] -> NaN PPC
    lfp_art = np.full((n_l, 2), 500.0, dtype=np.float32)
    lfp_art[500:1500, :] = 5000.0
    ppc_dc = compute_spike_field_ppc(
        lfp_art,
        sf_l,
        ["L0", "L1"],
        recording_id="R_DC",
        unit_spike_trains={"u0": np.arange(6.0, 18.0, 0.1)},
        curated_units_df=pd.DataFrame([{"recording_id": "R_DC", "unit_key": "u0", "peak_channel_id": "L0"}]),
        clean_spans_by_channel={"L0": [(5.0, 19.0)], "L1": [(5.0, 19.0)]},
        bands={"delta": (1.0, 4.0), "theta": (4.0, 8.0), "beta": (12.0, 30.0)},
    )
    assert ppc_dc.empty or bool(ppc_dc["spike_field_ppc"].isna().all()), ppc_dc

    # R5-S2-D3: window_lzc_pac_states & waveform_shape_asymmetry on constant 500 uV trace
    st_dc = window_lzc_pac_states([{"data": np.full((n_l, 2), 500.0, dtype=np.float32), "start_sec": 0.0}], sf_l)
    assert not st_dc.empty and bool((st_dc["lzc_raw"] == 0.0).all()) and bool(st_dc["pac_mi"].isna().all()), st_dc
    wsa_dc = waveform_shape_asymmetry(np.full(n_l, 500.0, dtype=np.float64), sf_l, 4.0, 8.0)
    assert int(wsa_dc["n_cycles"]) == 0 and np.isnan(wsa_dc["rise_decay_asymmetry"]), wsa_dc

    # R5-S2-D4: _select_local_channel_indices always retains peak_ch_idx on co-located contacts
    fake_wave = SimpleNamespace(get_channel_locations=lambda: np.zeros((16, 2), dtype=float))
    loc_sel = _select_local_channel_indices(fake_wave, 16, peak_ch_idx=10, k_loc=8)
    assert 10 in loc_sel and len(loc_sel) == 8, loc_sel

    # S3-D1: 384-ch Neuropixels sub-animal cohorts (n1=768, n2=768; nz=1152; 3-group Friedman n=450) never OverflowError!
    rng = np.random.default_rng(55)
    recs_np = pd.DataFrame([{"recording_id": f"R{i}", "animal_id": f"A{i}", "group": ("Ctrl" if i < 2 else "Trt")} for i in range(4)])
    eng_ind = SubjectInferenceEngine(recs_np, experimental_design="independent", minimum_n_for_test=6)
    sub_ind = pd.DataFrame(
        [
            {
                "inference_unit_id": f"A{i}|C{c}",
                "inference_unit_type": "channel",
                "animal_id": f"A{i}",
                "group": ("Ctrl" if i < 2 else "Trt"),
                "analysis_label": "theta",
                "val": float(rng.normal(1.0 if i < 2 else 1.5, 0.2)),
            }
            for i in range(4)
            for c in range(384)
        ]
    )
    cmp_big = eng_ind.compare_groups(sub_ind, value_column="val")
    assert len(cmp_big) == 1 and cmp_big.loc[0, "test_status"] == "tested", cmp_big

    recs_pair = pd.DataFrame([{"recording_id": f"P{i}", "animal_id": f"PA{i}", "group": "All"} for i in range(3)])
    eng_pair = SubjectInferenceEngine(recs_pair, experimental_design="paired", minimum_n_for_test=6)
    sub_pair = pd.DataFrame(
        [
            {
                "inference_unit_id": f"PA{i}|C{c}",
                "inference_unit_type": "channel",
                "animal_id": f"PA{i}",
                "group": "All",
                "analysis_label": ph,
                "val": float(rng.normal(1.0 if ph == "pre" else 1.4, 0.2)),
            }
            for i in range(3)
            for c in range(384)
            for ph in ("pre", "post")
        ]
    )
    pc_big = eng_pair.paired_contrasts(sub_pair, [("pre", "post")], value_column="val", primary_test="wilcoxon_paired")
    assert len(pc_big) == 1 and pc_big.loc[0, "test_status"] == "tested_wilcoxon_paired", pc_big

    # S3-D3: Standalone [h], [m], [s], [ss], [s].000 elapsed-time Excel formats detected
    for fmt_c in ("[h]", "[m]", "[s]", "[ss]", "[s].000"):
        assert _is_excel_datetime_format_code(fmt_c) is True, fmt_c

    # P2-3 (io.py): get_recording_start_time_s get_signal_t_start fallback uses resolved stream_index from neo_reader header
    hdr_s = np.array([("ProbeA", "0"), ("ProbeB", "1")], dtype=[("name", "U16"), ("id", "U8")])
    neo_fb = SimpleNamespace(
        header={"signal_streams": hdr_s},
        get_signal_t_start=lambda block_index, seg_index, stream_index=0: 10.0 if stream_index == 0 else 42.5,
    )
    rec_fb = SimpleNamespace(neo_reader=neo_fb, block_index=0, stream_id="1", stream_name="ProbeB")
    assert np.isclose(get_recording_start_time_s(rec_fb), 42.5)

    # P2-4 (qc.py): scan_artifacts_closed_loop demoting a channel when qc_df omits "qc_reason" succeeds without KeyError
    sf_q = 2000.0
    tr_q = rng.normal(0.0, 5.0, size=(int(10.0 * sf_q), 3)).astype(np.float32)
    tr_q[:, 2] += rng.normal(0.0, 500.0, size=tr_q.shape[0]).astype(np.float32)
    tr_q[:1000, 2] = 0.0  # normal initial baseline so MAD/SD triggers heavy artifact fraction in full scan
    rec_q = sc.NumpyRecording([tr_q], sampling_frequency=sf_q, channel_ids=["C0", "C1", "C2"])
    rec_q.set_channel_gains(np.ones(3, dtype=float))
    rec_q.set_channel_offsets(np.zeros(3, dtype=float))
    qc_no_reason = pd.DataFrame(
        [
            {"recording_id": "RQ", "channel_id": "C0", "is_usable": True, "band_robust_sd": 5.0, "robust_sd": 5.0, "dc_median": 0.0, "qc_label": "usable"},
            {"recording_id": "RQ", "channel_id": "C1", "is_usable": True, "band_robust_sd": 5.0, "robust_sd": 5.0, "dc_median": 0.0, "qc_label": "usable"},
            {"recording_id": "RQ", "channel_id": "C2", "is_usable": True, "band_robust_sd": 5.0, "robust_sd": 5.0, "dc_median": 0.0, "qc_label": "usable"},
        ]
    )
    qc_out_nr, _, _ = scan_artifacts_closed_loop(
        rec_q, qc_no_reason, recording_id="RQ", stream_domain="LFP", qc_cfg={"max_channel_bad_fraction": 0.2}
    )
    assert "qc_reason" in qc_out_nr.columns and bool(qc_out_nr.loc[2, "demoted_by_artifact_scan"]) is True
    assert qc_out_nr.loc[2, "qc_reason"] == "closed_loop_demoted"

    # P2-1 & P2-2 (provenance.py): old_extra["figures"] leaf symlink preserves intra-dir target & rollback restores leaf symlink
    tx_fig = tmp_path / "tx_fig_sym"
    tx_fig.mkdir()
    user_note = tx_fig / "user_notes.txt"
    user_note.write_text("KEEP_ME", encoding="utf-8")
    figs_dir = tx_fig / "figures"
    figs_dir.mkdir()
    old_fig_sym = figs_dir / "old.png"
    old_fig_sym.symlink_to(user_note)
    (tx_fig / "run_manifest.json").write_text(
        json.dumps({"inputs": [], "input_fingerprints": {}, "extra": {"figures": [str(old_fig_sym)], "produced_files": []}}),
        encoding="utf-8",
    )
    with staged_output_transaction(tx_fig) as st_f:
        (st_f / "run_manifest.json").write_text(
            json.dumps({"inputs": [], "input_fingerprints": {}, "extra": {"figures": [], "produced_files": []}}),
            encoding="utf-8",
        )
    assert user_note.is_file() and user_note.read_text(encoding="utf-8") == "KEEP_ME"
    assert not old_fig_sym.exists() and not old_fig_sym.is_symlink()




