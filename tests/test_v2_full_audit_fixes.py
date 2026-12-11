"""Comprehensive regression tests for EphysFlow full audit fixes (v2.0.2)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import spikeinterface as si
from typer.testing import CliRunner

from ephysflow.cli import app
from ephysflow.cli_human.excel_sheet import init_ephys_project, read_excel_workbook, write_excel_workbook
from ephysflow.contracts import validate_analysis_contracts
from ephysflow.core.bundle import load_canonical_bundle, verify_bundle_lock_status
from ephysflow.downstream import PhenotypeTaxonomyEngine, SubjectInferenceEngine
from ephysflow.drift_audit import audit_recording_drift
from ephysflow.intervals import mask_times_to_intervals
from ephysflow.io import detect_file_format
from ephysflow.lfp import apply_lfp_rereference, compute_spike_field_ppc
from ephysflow.paths import AUTOMATIC_METRICS_NAME, RecordingLayout
from ephysflow.qc import compute_channel_qc, scan_artifacts_closed_loop
from ephysflow.reference import _leave_one_out_group_median, build_annulus_neighbors
from ephysflow.review import ReviewRefused, import_phy_curation
from ephysflow.sorting import _compute_isolation_metrics_by_unit


def test_multivariate_gee_hotelling_f_calibration_under_gaussian_null() -> None:
    """200-run Monte Carlo Gaussian null at (N=10, M=8) and (N=16, M=4) must keep FPR <= 0.10 at alpha=0.05."""
    rng = np.random.default_rng(2026)

    for n_animals, n_levels in ((10, 8), (16, 4)):
        half = n_animals // 2
        recs = pd.DataFrame(
            [
                {
                    "recording_id": f"R{i:02d}",
                    "animal_id": f"A{i:02d}",
                    "group": "Control" if i < half else "Drug",
                }
                for i in range(n_animals)
            ]
        )
        inf = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6, random_seed=1729)
        n_reject = 0
        n_runs = 200
        seen_tests: set[str] = set()
        for run_i in range(n_runs):
            # Equicorrelated within-animal null data (rho = 0.5)
            anim_eff = rng.normal(0.0, 1.0, size=(n_animals, 1))
            noise = rng.normal(0.0, 1.0, size=(n_animals, n_levels))
            vals = anim_eff + noise
            rows = [
                {
                    "inference_unit_id": f"A{i:02d}",
                    "group": "Control" if i < half else "Drug",
                    "analysis_label": f"trial_{m + 1:02d}",
                    "val": float(vals[i, m]),
                }
                for i in range(n_animals)
                for m in range(n_levels)
            ]
            df = pd.DataFrame(rows)
            res = inf.repeated_factor_omnibus(df, value_column="val", n_permutations=200, exact_max_perms=200)
            seen_tests.add(str(res.loc[0, "primary_test"]))
            pv = float(res.loc[0, "p_value"])
            if np.isfinite(pv) and pv < 0.05:
                n_reject += 1
        fpr = n_reject / float(n_runs)
        assert fpr <= 0.10, f"Type I inflation at N={n_animals}, M={n_levels}: FPR={fpr:.3f} (tests={seen_tests})"
        if n_animals == 10 and n_levels == 8:
            assert any("permutation" in t for t in seen_tests), f"Expected df_denom<4 permutation fallback, got {seen_tests}"
        else:
            has_sm = importlib.util.find_spec("statsmodels") is not None
            if has_sm:
                assert any("GEE_bias_reduced_F" in t for t in seen_tests), f"Expected Hotelling GEE F-test, got {seen_tests}"
            else:
                assert any("permutation" in t for t in seen_tests), f"Expected permutation fallback without statsmodels, got {seen_tests}"


def test_exact_mwu_wilcoxon_multigroup_power_and_per_arm_fdr() -> None:
    """Verify exact MWU tie handling, Wilcoxon zeros+ties, >2-group alpha_0p05_achievable, per-arm BH-FDR, and contracts."""
    recs_3v3 = pd.DataFrame(
        [
            {"recording_id": f"R{i}", "animal_id": f"A{i}", "group": "Control" if i < 3 else "Drug"}
            for i in range(6)
        ]
    )
    inf_3v3 = SubjectInferenceEngine(recs_3v3, experimental_design="independent", minimum_n_for_test=6)
    # 3 vs 3 with ties: normal approximation previously leaked p ~= 0.0495 < 0.05!
    tbl_tie = pd.DataFrame(
        [
            {"inference_unit_id": "A0", "group": "Control", "analysis_label": "L1", "y": 1.0},
            {"inference_unit_id": "A1", "group": "Control", "analysis_label": "L1", "y": 1.0},
            {"inference_unit_id": "A2", "group": "Control", "analysis_label": "L1", "y": 1.0},
            {"inference_unit_id": "A3", "group": "Drug", "analysis_label": "L1", "y": 5.0},
            {"inference_unit_id": "A4", "group": "Drug", "analysis_label": "L1", "y": 5.0},
            {"inference_unit_id": "A5", "group": "Drug", "analysis_label": "L1", "y": 5.0},
        ]
    )
    st_tie = inf_3v3.compare_groups(tbl_tie, value_column="y", primary_test="mannwhitney_u")
    assert np.isclose(float(st_tie.loc[0, "p_value"]), 0.10, atol=1e-9)
    assert np.isclose(float(st_tie.loc[0, "min_achievable_p_value"]), 0.10, atol=1e-9)
    assert bool(st_tie.loc[0, "alpha_0p05_achievable"]) is False

    # Per-arm BH-FDR in paired_contrasts: Vehicle (null) must NOT inflate Drug's fdr_q_value!
    recs_2arm = pd.DataFrame(
        [
            {"recording_id": f"V{i}", "animal_id": f"AV{i}", "group": "Vehicle"} for i in range(6)
        ]
        + [{"recording_id": f"D{i}", "animal_id": f"AD{i}", "group": "Drug"} for i in range(6)]
    )
    inf_2arm = SubjectInferenceEngine(recs_2arm, experimental_design="independent", minimum_n_for_test=6)
    rows_pc = []
    for i in range(6):
        rows_pc.append({"inference_unit_id": f"AV{i}", "group": "Vehicle", "analysis_label": "base", "y": 1.0})
        rows_pc.append({"inference_unit_id": f"AV{i}", "group": "Vehicle", "analysis_label": "p1", "y": 1.0 + (0.01 if i % 2 else -0.01)})
        rows_pc.append({"inference_unit_id": f"AD{i}", "group": "Drug", "analysis_label": "base", "y": 1.0})
        rows_pc.append({"inference_unit_id": f"AD{i}", "group": "Drug", "analysis_label": "p1", "y": 5.0 + 0.1 * i})
    pc = inf_2arm.paired_contrasts(pd.DataFrame(rows_pc), [("base", "p1")], value_column="y", primary_test="wilcoxon_paired")
    drug_row = pc.loc[pc["group"] == "Drug"].iloc[0]
    assert np.isclose(float(drug_row["p_value"]), 2.0 / 64.0, atol=1e-9)
    assert np.isclose(float(drug_row["fdr_q_value"]), float(drug_row["p_value"]), atol=1e-9)
    assert bool(drug_row["fdr_alpha_0p05_achievable"]) is True

    # Wilcoxon with zero + tied diffs
    rows_zt = []
    diffs_zt = [0.0, 2.0, 2.0, 3.0, 4.0, 5.0]
    for i, d in enumerate(diffs_zt):
        rows_zt.append({"inference_unit_id": f"AD{i}", "group": "Drug", "analysis_label": "base", "y": 0.0})
        rows_zt.append({"inference_unit_id": f"AD{i}", "group": "Drug", "analysis_label": "p1", "y": d})
    # With minimum_n_for_test=6, nz=5 non-zero diffs is gated underpowered (min achievable p=0.0625 > 0.05)
    pc_zt_gated = inf_2arm.paired_contrasts(pd.DataFrame(rows_zt), [("base", "p1")], value_column="y", primary_test="wilcoxon_paired")
    assert pd.isna(pc_zt_gated.loc[0, "p_value"]) and str(pc_zt_gated.loc[0, "test_status"]) == "descriptive_underpowered_n<6"
    # With minimum_n_for_test=5, exact 2-sided signed-rank p over 5 non-zero positive diffs = 2 / 2^5 = 0.0625
    inf_2arm_n5 = SubjectInferenceEngine(recs_2arm, experimental_design="independent", minimum_n_for_test=5)
    pc_zt = inf_2arm_n5.paired_contrasts(pd.DataFrame(rows_zt), [("base", "p1")], value_column="y", primary_test="wilcoxon_paired")
    assert np.isclose(float(pc_zt.loc[0, "p_value"]), 0.0625, atol=1e-9)

    # 100% sentinel units in aggregate_composition -> sentinel stripped, fails closed (no sentinel leak!)
    u_sent = pd.DataFrame(
        [{"recording_id": "V0", "unit_key": "u1", "waveform_cluster": "waveform_invalid"}]
    )
    with pytest.raises(ValueError, match="No clusters available"):
        inf_2arm.aggregate_composition(u_sent, cluster_column="waveform_cluster")

    # >2-group paired crossover contract + partial attrition warning + regions/geometry validation
    recs_3p = pd.DataFrame(
        [
            {"recording_id": f"R_{a}_{g}", "animal_id": a, "group": g}
            for a in ("A1", "A2", "A3")
            for g in ("Saline", "LowDose", "HighDose")
            if not (a == "A3" and g == "HighDose")  # partial attrition on A3, >=2 complete animals remain
        ]
    )
    _, _, issues_3p, rep_3p = validate_analysis_contracts(
        recs_3p,
        experimental_design="paired",
        require_source_files=False,
        regions=pd.DataFrame([{"recording_id": "R_A1_Saline", "stream_id": "WBC", "channel_id": "WB01", "region": "CA1"}]),
        geometry=pd.DataFrame([{"channel_id": "WB01", "x_um": 0.0, "y_um": 0.0}]),
    )
    assert rep_3p["valid"] is True
    assert any(issues_3p["code"] == "INCOMPLETE_PAIRED_ANIMALS")
    assert set(issues_3p.loc[issues_3p["code"] == "INCOMPLETE_PAIRED_ANIMALS", "severity"]) == {"warning"}

    # >2-group Kruskal/Friedman alpha_0p05_achievable populated
    inf_3p = SubjectInferenceEngine(recs_3p, experimental_design="paired", minimum_n_for_test=2)
    df_3p = pd.DataFrame(
        [
            {"inference_unit_id": a, "group": g, "analysis_label": "L1", "y": float(gi * 2.0 + ai)}
            for ai, a in enumerate(("A1", "A2"))
            for gi, g in enumerate(("Saline", "LowDose", "HighDose"))
        ]
    )
    st_3p = inf_3p.compare_groups(df_3p, value_column="y")
    assert st_3p.loc[0, "primary_test"] == "friedman_repeated"
    assert np.isfinite(float(st_3p.loc[0, "min_achievable_p_value"]))
    assert bool(st_3p.loc[0, "alpha_0p05_achievable"]) is False  # n=2, k=3 -> 1/(3!)^(2-1) = 1/6 > 0.05


def test_taxonomy_loao_min_rejects_single_outlier_animal() -> None:
    """A cluster driven exclusively by 1 outlier animal must be rejected by min(LOAO-ARI) & occupancy gate."""
    rng = np.random.default_rng(7)
    recs = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"A{i}", "group": "Control"} for i in range(6)]
    )
    rows = []
    for i in range(6):
        is_outlier = i == 5
        n_u = 12
        for u in range(n_u):
            rows.append(
                {
                    "recording_id": f"R{i}",
                    "unit_key": f"R{i}__u{u:02d}",
                    "trough_to_peak_ms_upsampled": float(rng.normal(0.22 if is_outlier else 0.72, 0.02)),
                    "half_width_ms_upsampled": float(rng.normal(0.11 if is_outlier else 0.34, 0.015)),
                    "repolarization_slope": float(rng.normal(2.5 if is_outlier else 0.6, 0.08)),
                    "peak_to_trough_ratio": float(rng.normal(0.85 if is_outlier else 0.25, 0.04)),
                }
            )
    tax = PhenotypeTaxonomyEngine(random_seed=42, n_subsamples=15)
    assigned, _, meta = tax.fit_waveform_strata(pd.DataFrame(rows), recordings_df=recs)
    assert meta["best_k"] == 1
    assert set(assigned["waveform_cluster"]) == {"single_waveform_continuum"}


def test_l_ratio_subsampling_invariance_and_active_subspace_stability() -> None:
    """L-ratio must remain invariant across 20x spike-count subsampling and rank-deficient feature subspaces."""
    rng = np.random.default_rng(123)
    # Two clusters in 6D + 4 exact zero-variance redundant dims (tests active-subspace eigh stability)
    n_small, n_large = 1500, 30000
    n_other = 1500

    def _run_case(n_u1: int) -> float:
        x1 = np.hstack([rng.normal(0.0, 1.0, size=(n_u1, 6)), np.zeros((n_u1, 4))])
        x2 = np.hstack([rng.normal(2.2, 1.0, size=(n_other, 6)), np.zeros((n_other, 4))])
        # Subsample x1 to 1500 when n_u1 == 30000
        if n_u1 > 1500:
            idx = rng.choice(n_u1, size=1500, replace=False)
            x1_sub = x1[idx]
        else:
            x1_sub = x1
        res = _compute_isolation_metrics_by_unit(
            {"u1": x1_sub, "u2": x2},
            None,
            unit_total_spikes={"u1": n_u1, "u2": n_other},
        )
        _, lr = res["u1"]
        return float(lr)

    lr_small = _run_case(n_small)
    lr_large = _run_case(n_large)
    assert np.isfinite(lr_small) and np.isfinite(lr_large)
    # With inverse-subsampling weighting & true N_total normalization, L-ratio scales as N_other / N_u1
    # (exact definition of Schmitzer-Torbert et al. 2005: L(C) / n_C) — NOT inflated 20x by subsampling x2!
    # Also verify symmetrical case where BOTH clusters are 20x larger -> L-ratio is invariant!
    x1_big = np.hstack([rng.normal(0.0, 1.0, size=(1500, 6)), np.zeros((1500, 4))])
    x2_big = np.hstack([rng.normal(2.2, 1.0, size=(1500, 6)), np.zeros((1500, 4))])
    res_1x = _compute_isolation_metrics_by_unit({"u1": x1_big, "u2": x2_big}, None, unit_total_spikes={"u1": 1500, "u2": 1500})
    res_20x = _compute_isolation_metrics_by_unit({"u1": x1_big, "u2": x2_big}, None, unit_total_spikes={"u1": 30000, "u2": 30000})
    assert np.isclose(res_1x["u1"][1], res_20x["u1"][1], rtol=1e-6)


def test_qc_global_movement_non_demotion_hum_rejection_and_drift_bidirectional() -> None:
    """8% global movement burst must not demote clean channels; 2000 uV hum rejected; upward drift detected."""
    rng = np.random.default_rng(99)
    sf = 10000.0
    n = int(20.0 * sf)
    t = np.arange(n) / sf

    # 1. 4-ch clean recording with 8% shared movement artifact [4.0, 5.6] s
    sig = rng.normal(0.0, 10.0, size=(n, 4)).astype(np.float32)
    sig[int(4.0 * sf) : int(5.6 * sf), :] += 500.0
    rec = si.NumpyRecording([sig], sampling_frequency=sf, channel_ids=["WB01", "WB02", "WB03", "WB04"])
    qc_init, _ = compute_channel_qc(rec, recording_id="M_MOV", stream_domain="WBC")
    assert int(qc_init["is_usable"].sum()) == 4
    qc_eff, bad_df, art_sum = scan_artifacts_closed_loop(rec, qc_init, recording_id="M_MOV", stream_domain="WBC")
    assert int(art_sum["n_demoted_channels"]) == 0
    assert float(art_sum["shared_bad_fraction"]) >= 0.07

    # 2. 2000 uV 50 Hz open-circuit hum on WB04 must be rejected under standard profile
    sig_hum = rng.normal(0.0, 10.0, size=(n, 4)).astype(np.float32)
    sig_hum[:, 3] += (2000.0 * np.sin(2.0 * np.pi * 50.0 * t)).astype(np.float32)
    rec_hum = si.NumpyRecording([sig_hum], sampling_frequency=sf, channel_ids=["WB01", "WB02", "WB03", "WB04"])
    qc_hum, _ = compute_channel_qc(rec_hum, recording_id="M_HUM", stream_domain="WBC")
    assert bool(qc_hum.loc[qc_hum["channel_id"] == "WB04", "is_usable"].iloc[0]) is False

    # 3. Bidirectional upward amplitude drift (+40% spike amplitude in second half)
    n_dr = int(40.0 * sf)
    sig_dr = rng.normal(0.0, 5.0, size=(n_dr, 2)).astype(np.float32)
    wf_t = np.linspace(-0.4, 0.8, 13)
    wf_unit = (-1.0 * np.exp(-0.5 * (wf_t / 0.14) ** 2)).astype(np.float32)
    for st in np.arange(0.5, 19.5, 0.08):
        k = int(st * sf)
        sig_dr[k : k + len(wf_unit), :] += 45.0 * wf_unit[:, None]
    for st in np.arange(20.5, 39.5, 0.04):  # higher rate + larger amplitude (+45%)
        k = int(st * sf)
        sig_dr[k : k + len(wf_unit), :] += 68.0 * wf_unit[:, None]
    rec_dr = si.NumpyRecording([sig_dr], sampling_frequency=sf, channel_ids=["WB01", "WB02"])
    _, dr_sum = audit_recording_drift(
        rec_dr, recording_id="M_DR", usable_channel_ids=["WB01", "WB02"], bad_intervals=pd.DataFrame(),
        drift_cfg={"bin_sec": 5.0, "max_channels": 8},
    )
    assert dr_sum["primary_status"] == "AMPLITUDE_DRIFT_OR_MICROMOTION", dr_sum

    # 4. Vectorized mask_times_to_intervals parity
    ts = np.array([-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 5.0])
    ivs = [(0.0, 1.0), (0.5, 1.5), (3.0, 5.0)]
    got = mask_times_to_intervals(ts, ivs)
    expected = np.array([False, True, True, True, False, False, True, True, False])
    assert np.array_equal(got, expected)


def test_reference_nan_safe_cmr_and_local_geometry_cross_region_filtering() -> None:
    """NaN-safe leave-one-out median & region-scoped local_geometry annulus filtering."""
    arr = np.array([[10.0, 20.0, np.nan, 40.0], [1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    ref = _leave_one_out_group_median(arr)
    # Row 0 excluding col 0 (10): remaining finite are [20, 40] -> median 30.0 (NOT 20.0 from NaN->0!)
    assert np.isclose(ref[0, 0], 30.0, atol=1e-5)
    assert np.isclose(ref[1, 0], 3.0, atol=1e-5)

    geom = {"C1": (0.0, 0.0), "C2": (0.0, 50.0), "C3": (0.0, 70.0), "C4": (0.0, 80.0)}
    regs = {"C1": "CA1", "C2": "CA1", "C3": "DG", "C4": "CA1"}
    # Under default policy='error', isolated DG contact C3 fails closed instead of crossing into CA1!
    with pytest.raises(ValueError, match="zero neighbors"):
        build_annulus_neighbors(
            ["C1", "C2", "C3", "C4"],
            geom,
            inner_radius_um=30.0,
            outer_radius_um=100.0,
            region_by_channel=regs,
            allow_cross_region_reference=False,
        )
    nb = build_annulus_neighbors(
        ["C1", "C2", "C3", "C4"],
        geom,
        inner_radius_um=30.0,
        outer_radius_um=100.0,
        insufficient_neighbor_policy="keep_as_recorded",
        region_by_channel=regs,
        allow_cross_region_reference=False,
    )
    assert "C3" not in nb["C1"]
    assert set(nb["C1"]) == {"C2", "C4"}
    assert nb["C3"] == []


def test_lfp_multishank_irregular_laplacian_bipolar_and_ppc() -> None:
    """Shank-isolated bipolar_adjacent, irregular-spacing linear-gradient cancellation in local_laplacian_1d, and bipolar PPC."""
    geom_df = pd.DataFrame(
        [
            {"channel_id": "S1_0", "x_um": 0.0, "y_um": 0.0},
            {"channel_id": "S1_1", "x_um": 0.0, "y_um": 20.0},
            {"channel_id": "S1_2", "x_um": 0.0, "y_um": 60.0},
            {"channel_id": "S1_3", "x_um": 0.0, "y_um": 120.0},
            {"channel_id": "S2_0", "x_um": 250.0, "y_um": 0.0},
            {"channel_id": "S2_1", "x_um": 250.0, "y_um": 25.0},
            {"channel_id": "S2_2", "x_um": 250.0, "y_um": 50.0},
        ]
    )
    chs = geom_df["channel_id"].tolist()
    ys = geom_df["y_um"].to_numpy(float)
    # Pure linear spatial gradient V(t, y) = (10 + 0.5*y) * sin(t)
    t_ax = np.linspace(0.0, 2.0 * np.pi, 200)[:, None]
    lfp = ((10.0 + 0.5 * ys[None, :]) * np.sin(t_ax)).astype(np.float32)

    lap, _, _ = apply_lfp_rereference(lfp, chs, mode="local_laplacian_1d", geometry_df=geom_df)
    # Interior contacts S1_1 (h-=20, h+=40), S1_2 (h-=40, h+=60), and S2_1 (h-=25, h+=25) must cancel linear gradient!
    assert float(np.max(np.abs(lap[:, 1]))) < 1e-4
    assert float(np.max(np.abs(lap[:, 2]))) < 1e-4
    assert float(np.max(np.abs(lap[:, 5]))) < 1e-4

    _, bp_names, _ = apply_lfp_rereference(lfp, chs, mode="bipolar_adjacent", geometry_df=geom_df)
    assert all(not ("S1_" in nm and "S2_" in nm) for nm in bp_names), f"Cross-shank bridge found: {bp_names}"
    assert bp_names == ["S1_0-S1_1", "S1_1-S1_2", "S1_2-S1_3", "S2_0-S2_1", "S2_1-S2_2"]

    # Bipolar constituent pairing in compute_spike_field_ppc
    sf = 500.0
    tt = np.arange(int(12.0 * sf)) / sf
    osc = np.cos(2.0 * np.pi * 6.0 * tt)
    lfp_bp = np.column_stack([osc, osc, osc]).astype(np.float32)
    spikes_6hz = np.arange(2.5, 9.5, 1.0 / 6.0)
    cur_u = pd.DataFrame(
        [
            {"unit_key": "u_ca1", "peak_channel_id": "WB01"},
            {"unit_key": "u_pfc", "peak_channel_id": "WB05"},
        ]
    )
    regs = pd.DataFrame(
        [
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB01", "region": "CA1"},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB02", "region": "CA1"},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB03", "region": "CA1"},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB04", "region": "CA1"},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB05", "region": "PFC"},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB06", "region": "PFC"},
        ]
    )
    ppc = compute_spike_field_ppc(
        lfp_bp,
        sf,
        ["WB01-WB02", "WB03-WB04", "WB05-WB06"],
        recording_id="R1",
        unit_spike_trains={"u_ca1": spikes_6hz, "u_pfc": spikes_6hz},
        curated_units_df=cur_u,
        regions_df=regs,
        bands={"theta": (4.0, 8.0)},
        edge_trim_sec=1.0,
    )
    r_ca1 = ppc.loc[ppc["unit_key"] == "u_ca1"].iloc[0]
    r_pfc = ppc.loc[ppc["unit_key"] == "u_pfc"].iloc[0]
    assert r_ca1["lfp_pairing_scope"] == "same_region_other_channel" and r_ca1["channel_id"] == "WB03-WB04"
    assert r_pfc["lfp_pairing_scope"] == "same_channel" and r_pfc["channel_id"] == "WB05-WB06"


def test_offline_archived_raw_lock_phy_import_and_io_detection(tmp_path: Path) -> None:
    """Verify Phy unidirectional import, offline archived-raw bundle lock, CLI upgrades, and format detection."""
    # 1. detect_file_format for SpikeGLX .nidq.bin & Neuralynx folder collapsing
    sglx_d = tmp_path / "sglx_sess"
    sglx_d.mkdir()
    nidq = sglx_d / "sess_g0_t0.nidq.bin"
    nidq.write_bytes(b"\x00" * 16)
    nidq.with_suffix(".meta").write_text("nSavedChans=1\n", encoding="utf-8")
    assert detect_file_format(nidq) == "spikeglx"
    assert detect_file_format(sglx_d) == "spikeglx"

    nlx_root = tmp_path / "nlx_raw"
    nlx_sess = nlx_root / "mouse01_nlx"
    nlx_sess.mkdir(parents=True)
    for ch_i in range(4):
        (nlx_sess / f"CSC{ch_i + 1}.ncs").write_bytes(b"\x00" * 32)
    assert detect_file_format(nlx_sess) == "neuralynx"
    nlx_proj = tmp_path / "nlx_proj"
    nlx_meta = init_ephys_project(nlx_root, nlx_proj)
    assert nlx_meta["n_recordings_discovered"] == 1

    # 2. End-to-end mini project with Phy import, status --json, repeated-stim slopes, lfp-spectral regions, offline lock
    rng = np.random.default_rng(55)
    sf = 10000.0
    n = int(16.0 * sf)
    wf_t = np.linspace(-0.4, 0.8, 13)
    wf = (-140.0 * np.exp(-0.5 * (wf_t / 0.14) ** 2) + 42.0 * np.exp(-0.5 * ((wf_t - 0.32) / 0.18) ** 2)).astype(np.float32)
    raw_d = tmp_path / "raw_phy"
    raw_d.mkdir()
    sig = rng.normal(0.0, 5.0, size=(n, 2)).astype(np.float32)
    for st in np.arange(0.5, 15.0, 0.2):
        k = int(st * sf)
        sig[k : k + len(wf), 0] += wf
        sig[k : k + len(wf), 1] += wf
    raw_npy = raw_d / "R1.npy"
    np.save(raw_npy, sig)

    proj = tmp_path / "proj_phy"
    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_d), "--out", str(proj), "--fs", "10000"]).exit_code == 0
    sh_p = proj / "experiment_sheet.xlsx"
    sh = read_excel_workbook(sh_p)
    sh["Recordings"]["group"] = ["Control"]
    sh["Recordings"]["animal_id"] = ["M01"]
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
            {"recording_id": "R1", "event_id": "ev1", "event_name": "stim", "event_time_s": "4"},
            {"recording_id": "R1", "event_id": "ev2", "event_name": "stim", "event_time_s": "10"},
        ]
    )
    sh["Regions"] = pd.DataFrame(
        [
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB01", "region": "CA1"},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB02", "region": "PFC"},
        ]
    )
    write_excel_workbook(sh_p, sh)

    assert runner.invoke(app, ["precheck", str(proj)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj)]).exit_code == 0

    lay = RecordingLayout(proj / "derivatives", "R1", sorting_mode="per_channel", sorter="mock_threshold")
    q_df = pd.read_parquet(lay.sorting / AUTOMATIC_METRICS_NAME)
    phy_dir = tmp_path / "phy_out"
    phy_dir.mkdir()
    # Conflicting duplicate cluster_id labels must fail closed with ReviewRefused!
    phy_bad_dir = tmp_path / "phy_conflict"
    phy_bad_dir.mkdir()
    pd.DataFrame([{"cluster_id": "U001", "group": "good"}, {"cluster_id": "U001", "group": "mua"}]).to_csv(
        phy_bad_dir / "cluster_group.tsv", sep="\t", index=False
    )
    with pytest.raises(ReviewRefused):
        import_phy_curation(phy_bad_dir, lay.sorting / AUTOMATIC_METRICS_NAME, {"retained_tiers": ["strict_sua", "usable_responsive"]}, reviewer="DrPhy")

    phy_rows = []
    # Key per-channel Phy labels by unique unit_key: first unit 'good', remaining 'mua', plus a bogus unit 'good' (must NOT be promoted!)
    for idx_u, r_u in enumerate(q_df.itertuples(index=False)):
        phy_rows.append({"cluster_id": str(r_u.unit_key), "group": "good" if idx_u == 0 else "mua"})
    phy_rows.append({"cluster_id": "9999", "group": "good"})
    pd.DataFrame(phy_rows).to_csv(phy_dir / "cluster_group.tsv", sep="\t", index=False)

    ov_phy = import_phy_curation(phy_dir, lay.sorting / AUTOMATIC_METRICS_NAME, {"retained_tiers": ["strict_sua", "usable_responsive"]}, reviewer="DrPhy")
    assert "9999" not in set(ov_phy["unit_id"].astype(str))
    assert int((ov_phy["decision"] == "retain").sum()) == 1

    r_res = runner.invoke(app, ["resume", str(proj), "--phy-dir", str(phy_dir), "--reviewer", "DrPhy"])
    assert r_res.exit_code == 0, r_res.output

    r_st = runner.invoke(app, ["status", str(proj), "--json"])
    assert r_st.exit_code == 0, r_st.output
    st_json = json.loads(r_st.output)
    assert st_json["bundle_locked"] is True
    assert st_json["recordings"][0]["manual_review"] == "locked"
    assert st_json["recordings"][0]["drift_status"] != "pending"
    assert st_json["recordings"][0]["line_noise_severity"] != "pending"

    r_rep_st = runner.invoke(
        app,
        [
            "analyze", str(proj), "--recipe", "repeated-stim", "--event-name", "stim",
            "--pre-sec", "2", "--post-sec", "2", "--baseline-start-sec", "-2", "--baseline-stop-sec", "0",
            "--response-start-sec", "0", "--response-stop-sec", "2", "--bin-sec", "0.5", "--primary-test", "nonparametric",
        ],
    )
    assert r_rep_st.exit_code == 0, r_rep_st.output
    assert (proj / "derivatives" / "recipes" / "repeated-stim" / "adaptation_slope_statistics.parquet").is_file()

    r_lfp = runner.invoke(app, ["analyze", str(proj), "--recipe", "lfp-spectral"])
    assert r_lfp.exit_code == 0, r_lfp.output
    assert (proj / "derivatives" / "recipes" / "lfp-spectral" / "animal_lfp_region_bands.parquet").is_file()

    # Archive/remove raw .npy after lock -> offline lock remains valid when allow_archived_raw_sources=True!
    raw_npy.unlink()
    ok_off, st_off, _, bnd_off = verify_bundle_lock_status(proj / "derivatives", allow_archived_raw_sources=True)
    assert ok_off is True and st_off == "locked" and bnd_off is not None
    ok_strict, st_strict, _, _ = verify_bundle_lock_status(proj / "derivatives", allow_archived_raw_sources=False)
    assert ok_strict is False and st_strict == "pending_relock"
