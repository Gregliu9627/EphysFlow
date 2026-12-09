"""Regression and acceptance tests for EphysFlow v2.0.0 audit fixes & sub-animal inference policy."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest
import spikeinterface as si
from typer.testing import CliRunner

from ephysflow.cli import app
from ephysflow.cli_human.commands import collect_doctor_report
from ephysflow.cli_human.excel_sheet import compile_experiment_sheet, read_excel_workbook, write_excel_workbook
from ephysflow.config import load_config
from ephysflow.contracts import validate_hardware_sorting_contract
from ephysflow.core.bundle import _resolve_lfp_mask_constituents, load_canonical_bundle
from ephysflow.downstream import (
    SUB_ANIMAL_CAUTION_MESSAGE,
    CustomAnalysisWriter,
    SubjectInferenceEngine,
    assert_inference_unit_table,
)
from ephysflow.lfp import (
    compute_epoch_lfp_band_power,
    compute_recording_lfp_products,
    compute_spike_field_ppc,
    pairwise_coupling_by_band,
)
from ephysflow.paths import RecordingLayout
from ephysflow.review import export_unit_review, generate_cohort_review_html
from ephysflow.sorting import _compute_unit_metrics_and_templates, extract_channel_mua_products


# ---------------------------------------------------------------------------
# 1. Sub-animal inference retained with explicit pseudoreplication cautions
# ---------------------------------------------------------------------------
def test_sub_animal_inference_retained_with_caution_warnings_and_metadata() -> None:
    recs = pd.DataFrame(
        [
            {"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "Control" if i < 2 else "Drug"}
            for i in range(4)
        ]
    )
    # Only 2 animals/group (< minimum_n_for_test=6 at animal level), but 4 neurons/animal (8 vs 8 at unit level!)
    rows = []
    for i in range(4):
        for u in range(4):
            val = (1.0 + 0.1 * u + 0.05 * i) if i < 2 else (5.0 + 0.1 * u + 0.05 * i)
            rows.append(
                {
                    "recording_id": f"R{i}",
                    "unit_key": f"R{i}__u{u}",
                    "phase": "stim",
                    "delta_hz": val,
                }
            )
    unit_df = pd.DataFrame(rows)
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)

    # Animal-level stays strict and underpowered (N=4 < 6)
    anim_df = eng.aggregate_to_inference_units(unit_df, label_column="phase", level="animal")
    anim_stats = eng.compare_groups(anim_df, value_column="delta_hz")
    assert "pseudoreplication_caution" not in anim_stats.columns
    assert pd.isna(anim_stats.loc[0, "p_value"])

    # Entity-level (neuron-level) is retained, emits UserWarning, and yields finite p/q + caution columns
    with warnings.catch_warnings(record=True) as w_rec:
        warnings.simplefilter("always")
        ent_df = eng.aggregate_to_inference_units(unit_df, label_column="phase", level="entity")
        ent_stats = eng.compare_groups(ent_df, value_column="delta_hz")
    assert any("Pseudoreplication" in str(w.message) for w in w_rec)
    assert bool(ent_df["pseudoreplication_caution"].all())
    assert bool(ent_stats["pseudoreplication_caution"].all())
    assert str(ent_stats.loc[0, "statistical_unit_level"]) == "sub_animal:unit_key"
    assert SUB_ANIMAL_CAUTION_MESSAGE in str(ent_stats.loc[0, "caution_note"])
    assert ent_stats.loc[0, "test_status"] == "tested"
    assert float(ent_stats.loc[0, "p_value"]) < 0.001

    # Direct sub-animal DataFrame passed to compare_groups (without prior aggregate_to_inference_units) works too
    with warnings.catch_warnings(record=True) as w_dir:
        warnings.simplefilter("always")
        direct_stats = eng.compare_groups(unit_df.rename(columns={"phase": "analysis_label"}), value_column="delta_hz")
    assert any("Pseudoreplication" in str(w.message) for w in w_dir)
    assert bool(direct_stats["pseudoreplication_caution"].all())
    assert float(direct_stats.loc[0, "p_value"]) < 0.001

    # Recording-level aggregation works with caution metadata
    rec_lvl = eng.aggregate_to_inference_units(unit_df, label_column="phase", level="recording")
    assert set(rec_lvl["inference_unit_type"]) == {"recording"}
    assert bool(rec_lvl["pseudoreplication_caution"].all())

    # Strict animal-only opt-in flag still raises ValueError when explicitly requested
    with pytest.raises(ValueError, match="Pseudoreplication violation"):
        assert_inference_unit_table(ent_df, strict_animal_only=True)

    # Paired design with session-specific neurons (no shared unit_key across Pre vs Post sessions) falls back cleanly
    recs_p = pd.DataFrame(
        [{"recording_id": f"M{i}_{g}", "animal_id": f"M{i}", "group": g} for i in range(3) for g in ("Pre", "Post")]
    )
    rows_p = [
        {"recording_id": f"M{i}_{g}", "unit_key": f"M{i}_{g}__u{u}", "analysis_label": "all", "val": (1.0 if g == "Pre" else 4.0) + 0.1 * u}
        for i in range(3)
        for g in ("Pre", "Post")
        for u in range(3)
    ]
    eng_p = SubjectInferenceEngine(recs_p, experimental_design="paired", minimum_n_for_test=6)
    st_p = eng_p.compare_groups(pd.DataFrame(rows_p), value_column="val")
    assert bool(st_p["pseudoreplication_caution"].all())
    assert "sub_animal_unpaired_across_sessions" in str(st_p.loc[0, "caution_note"])
    assert st_p.loc[0, "test_status"] == "tested" and float(st_p.loc[0, "p_value"]) < 0.01


# ---------------------------------------------------------------------------
# 2. spike_reference_local_radius_um annulus parsing & contract validation
# ---------------------------------------------------------------------------
def test_local_radius_annulus_excel_parsing_and_contract_validation(tmp_path: Path) -> None:
    npy_p = tmp_path / "probe.npy"
    np.save(npy_p, np.zeros((20000, 4), dtype=np.float32))
    xlsx = tmp_path / "sheet.xlsx"

    def _make_sheet(radius_str: str) -> None:
        write_excel_workbook(
            xlsx,
            {
                "Recordings": pd.DataFrame(
                    [
                        {
                            "recording_id": "P1",
                            "file_path": str(npy_p),
                            "file_format": "npy",
                            "sampling_rate_hz": 10000,
                            "group": "Ctrl",
                            "animal_id": "A1",
                            "wb_input_reference": "hardware_native",
                            "lfp_input_reference": "hardware_native",
                        }
                    ]
                ),
                "Hardware": pd.DataFrame(
                    [
                        {"key": "experimental_design", "value": "independent"},
                        {"key": "electrode_type", "value": "silicon_probe"},
                        {"key": "sorting_mode", "value": "grouped"},
                        {"key": "sorter_name", "value": "mock_threshold"},
                        {"key": "spike_reference", "value": "cmr"},
                        {"key": "spike_reference_scope", "value": "local_geometry"},
                        {"key": "spike_reference_local_radius_um", "value": radius_str},
                    ]
                ),
                "Geometry": pd.DataFrame(
                    [{"channel_id": f"WB{i + 1:02d}", "x_um": 0.0, "y_um": float(i * 40.0)} for i in range(4)]
                ),
            },
        )

    for ok_spec in ("30, 100", "[30, 100]", "30:100"):
        _make_sheet(ok_spec)
        comp = compile_experiment_sheet(xlsx, tmp_path / "meta_ok")
        assert comp["hardware"]["spike_reference_local_radius_um"] == [30.0, 100.0]

    for bad_spec in ("100", "100, 30", "-5, 50", "50, 50"):
        _make_sheet(bad_spec)
        with pytest.raises(ValueError, match="annulus"):
            compile_experiment_sheet(xlsx, tmp_path / "meta_bad")

    errs = validate_hardware_sorting_contract(
        electrode_type="silicon_probe",
        sorting_mode="grouped",
        sorter_name="mock_threshold",
        spike_reference="cmr",
        spike_reference_scope="local_geometry",
        has_real_geometry=True,
        spike_reference_local_radius_um=(120.0, 40.0),
    )
    assert any(e["code"] == "INVALID_LOCAL_RADIUS_ANNULUS" for e in errs)


# ---------------------------------------------------------------------------
# 3. Strict 0.0-bit causality of bundle.compute_event_pre_onset_phases
#    + CustomAnalysisWriter.save_figure + analyze --inference-level both + report banner + clean + doctor
# ---------------------------------------------------------------------------
def test_strict_zero_bit_causal_1khz_phase_save_figure_sub_animal_recipe_and_clean(tmp_path: Path) -> None:
    sf = 10000.0
    dur_s = 16.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    rng = np.random.default_rng(2026)

    wf_t = np.linspace(-0.4, 0.8, 13)
    wf = (-130.0 * np.exp(-0.5 * (wf_t / 0.13) ** 2) + 40.0 * np.exp(-0.5 * ((wf_t - 0.32) / 0.17) ** 2)).astype(np.float32)

    base_sig = rng.normal(0.0, 5.0, size=(n, 2)).astype(np.float32)
    # 8 Hz oscillation + 50 Hz mains hum
    base_sig[:, 0] += (40.0 * np.cos(2 * np.pi * 8.0 * t) + 25.0 * np.sin(2 * np.pi * 50.0 * t)).astype(np.float32)
    base_sig[:, 1] += (35.0 * np.sin(2 * np.pi * 8.0 * t) + 25.0 * np.sin(2 * np.pi * 50.0 * t)).astype(np.float32)
    for st in np.arange(0.5, dur_s - 0.5, 0.25):
        k = int(round(st * sf))
        base_sig[k : k + len(wf), 0] += wf
        base_sig[k : k + len(wf), 1] += wf

    # Recording B is bit-for-bit identical for t < 8.0 s, with a HUGE post-onset artifact + 50 Hz burst for t >= 8.0 s!
    mutated_sig = base_sig.copy()
    onset_frame = int(8.0 * sf)
    mutated_sig[onset_frame : onset_frame + 5000, :] += 500_000.0
    mutated_sig[onset_frame:, :] += (2000.0 * np.sin(2 * np.pi * 50.0 * t[onset_frame:])[:, None]).astype(np.float32)

    runner = CliRunner()
    cfg_p = tmp_path / "notch_on.yaml"
    cfg_p.write_text("lfp:\n  notch_mode: 'on'\n", encoding="utf-8")

    phases_out = []
    proj_first = None
    for tag, arr in (("clean", base_sig), ("mutated", mutated_sig)):
        raw_d = tmp_path / f"raw_{tag}"
        raw_d.mkdir()
        np.save(raw_d / "R1.npy", arr)
        proj_d = tmp_path / f"proj_{tag}"
        assert runner.invoke(app, ["init", "--raw-dir", str(raw_d), "--out", str(proj_d), "--fs", "10000"]).exit_code == 0
        sh_p = proj_d / "experiment_sheet.xlsx"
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
        sh["Events"] = pd.DataFrame([{"recording_id": "R1", "event_id": "e1", "event_name": "stim", "event_time_s": "8.0"}])
        write_excel_workbook(sh_p, sh)

        assert runner.invoke(app, ["precheck", str(proj_d), "--config", str(cfg_p)]).exit_code == 0
        assert runner.invoke(app, ["upstream", str(proj_d), "--config", str(cfg_p)]).exit_code == 0

        deriv = proj_d / "derivatives"
        lay = RecordingLayout(deriv, "R1", sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
        tpl["reviewer"] = "DrCausal"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
        assert runner.invoke(app, ["resume", str(proj_d), "--config", str(cfg_p)]).exit_code == 0

        bnd = load_canonical_bundle(deriv, verify_hashes=True)
        ph = bnd.compute_event_pre_onset_phases("R1", band_hz=(6.0, 10.0), event_name="stim")
        assert ph["phase_rad"].notna().all(), ph
        phases_out.append(ph)
        if proj_first is None:
            proj_first = (proj_d, deriv, bnd, lay)

    # 0.0-bit causality check: post-onset +500,000 uV artifact + 50 Hz notch_mode='on' MUST NOT change pre-onset phase by 1 bit!
    ph_a, ph_b = phases_out
    assert np.array_equal(ph_a["phase_rad"].to_numpy(float), ph_b["phase_rad"].to_numpy(float))
    assert np.array_equal(ph_a["amplitude"].to_numpy(float), ph_b["amplitude"].to_numpy(float))
    # Verify phase accuracy on clean 8 Hz cosine on WB01 at t=8.0 s (expected 0 deg)
    ch0_deg = float(ph_a.loc[ph_a["channel_id"] == "WB01", "phase_deg"].iloc[0])
    err_deg = abs(((ch0_deg + 180.0) % 360.0) - 180.0)
    assert err_deg < 3.0, f"Causal 1 kHz 8 Hz phase error too large: {err_deg:.2f} deg"

    # Verify a genuine pre-onset artifact (< 8.0 s) IS caught and masked as unobservable_pre_onset_masked
    pre_art_sig = base_sig.copy()
    pre_art_sig[int(7.70 * sf) : int(7.80 * sf), :] += 50_000.0
    raw_pre_art = tmp_path / "raw_pre_art"
    raw_pre_art.mkdir()
    np.save(raw_pre_art / "R1.npy", pre_art_sig)
    proj_pre_art = tmp_path / "proj_pre_art"
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_pre_art), "--out", str(proj_pre_art), "--fs", "10000"]).exit_code == 0
    sh_pa_p = proj_pre_art / "experiment_sheet.xlsx"
    sh_pa = read_excel_workbook(sh_pa_p)
    sh_pa["Recordings"]["group"] = ["Control"]
    sh_pa["Recordings"]["animal_id"] = ["M01"]
    sh_pa["Recordings"]["wb_input_reference"] = "hardware_native"
    sh_pa["Recordings"]["lfp_input_reference"] = "hardware_native"
    hw_pa = sh_pa["Hardware"].set_index("key")
    hw_pa.loc["experimental_design", "value"] = "independent"
    hw_pa.loc["electrode_type", "value"] = "microwire"
    hw_pa.loc["sorting_mode", "value"] = "per_channel"
    hw_pa.loc["sorter_name", "value"] = "mock_threshold"
    hw_pa.loc["spike_reference", "value"] = "none"
    sh_pa["Hardware"] = hw_pa.reset_index()
    sh_pa["Events"] = pd.DataFrame([{"recording_id": "R1", "event_id": "e1", "event_name": "stim", "event_time_s": "8.0"}])
    write_excel_workbook(sh_pa_p, sh_pa)
    assert runner.invoke(app, ["precheck", str(proj_pre_art), "--config", str(cfg_p)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_pre_art), "--config", str(cfg_p)]).exit_code == 0
    lay_pa = RecordingLayout(proj_pre_art / "derivatives", "R1", sorting_mode="per_channel", sorter="mock_threshold")
    tpl_pa = pd.read_csv(lay_pa.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl_pa["decision"] = np.where(tpl_pa["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
    tpl_pa["reviewer"] = "DrCausal"
    tpl_pa.to_csv(lay_pa.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_pre_art), "--config", str(cfg_p)]).exit_code == 0
    bnd_pa = load_canonical_bundle(proj_pre_art / "derivatives", verify_hashes=True)
    ph_pa = bnd_pa.compute_event_pre_onset_phases("R1", band_hz=(6.0, 10.0), event_name="stim")
    assert ph_pa["phase_rad"].isna().all()
    assert (ph_pa["method"] == "unobservable_pre_onset_masked").all()

    proj_d, deriv, bnd, lay = proj_first  # type: ignore[misc]

    # CustomAnalysisWriter.save_figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    ax.plot([0, 1], [0, 1])
    custom_dir = tmp_path / "custom_fig"
    with CustomAnalysisWriter(bnd, custom_dir, command="custom:fig_test") as w:
        w.write_table("demo", pd.DataFrame([{"x": 1}]))
        saved_figs = w.save_figure("my_plot", fig)
    assert len(saved_figs) == 2
    assert (custom_dir / "figures" / "my_plot.png").is_file()
    assert (custom_dir / "figures" / "my_plot.svg").is_file()
    mf = json.loads((custom_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert "figures/my_plot.png" in mf["extra"]["produced_files"]
    assert "figures/my_plot.svg" in mf["extra"]["output_fingerprints"]

    # ephys analyze --recipe evoked-psth --inference-level both + phenotype-compare + ephys report caution banner
    r_an = runner.invoke(
        app,
        [
            "analyze", str(proj_d), "--recipe", "evoked-psth", "--event-name", "stim",
            "--pre-sec", "2", "--post-sec", "2", "--baseline-start-sec", "-2", "--baseline-stop-sec", "0",
            "--response-start-sec", "0", "--response-stop-sec", "2", "--inference-level", "both",
        ],
    )
    assert r_an.exit_code == 0, r_an.output
    assert "CAUTION" in r_an.output
    assert (deriv / "recipes" / "evoked-psth" / "sub_animal_group_comparison_statistics.parquet").is_file()

    r_rep = runner.invoke(app, ["report", str(proj_d)])
    assert r_rep.exit_code == 0, r_rep.output
    md_txt = (deriv / "methods_draft.md").read_text(encoding="utf-8")
    html_txt = (deriv / "summary_report.html").read_text(encoding="utf-8")
    assert "pseudoreplication" in md_txt.lower()
    assert "Sub-Animal Statistical Unit Caution" in html_txt

    # ephys clean removes nested recordings/*/sorting/<mode>/<sorter>/sorter_work_*
    fake_work = lay.sorting / "sorter_work_dummy"
    fake_work.mkdir(parents=True, exist_ok=True)
    (fake_work / "temp.bin").write_bytes(b"0" * 1024)
    r_cl_dry = runner.invoke(app, ["clean", str(proj_d)])
    assert r_cl_dry.exit_code == 0 and fake_work.is_dir()
    r_cl_app = runner.invoke(app, ["clean", str(proj_d), "--apply"])
    assert r_cl_app.exit_code == 0 and not fake_work.exists()

    # ephys doctor reports sorters dict cleanly
    doc = collect_doctor_report(proj_d)
    assert "sorters" in doc and "mountainsort5" in doc["sorters"] and "kilosort4" in doc["sorters"]


# ---------------------------------------------------------------------------
# 4. High-channel-count local-neighborhood PCA isolation, Spike-Field PPC pairing,
#    MUA clean-span MAD threshold & interactive review HTML UX
# ---------------------------------------------------------------------------
def test_high_channel_local_pca_ppc_same_region_other_ch_mua_clean_mad_and_review_ux(tmp_path: Path) -> None:
    rng = np.random.default_rng(777)
    sf = 10000.0
    n_ch = 32
    dur_s = 12.0
    n = int(dur_s * sf)
    sig = rng.normal(0.0, 5.0, size=(n, n_ch)).astype(np.float32)
    wf_t = np.linspace(-0.4, 0.8, 13)
    wf1 = (-120.0 * np.exp(-0.5 * (wf_t / 0.13) ** 2)).astype(np.float32)
    wf2 = (-90.0 * np.exp(-0.5 * (wf_t / 0.18) ** 2)).astype(np.float32)
    sp1 = np.arange(0.5, dur_s - 0.5, 0.15)
    sp2 = np.arange(0.55, dur_s - 0.5, 0.17)
    for st in sp1:
        k = int(st * sf)
        sig[k : k + len(wf1), 3] += wf1
    for st in sp2:
        k = int(st * sf)
        sig[k : k + len(wf2), 25] += wf2

    ch_ids = [f"CH{i:02d}" for i in range(n_ch)]
    rec = si.NumpyRecording([sig], sampling_frequency=sf, channel_ids=ch_ids)
    rec.set_dummy_probe_from_locations(np.column_stack([np.zeros(n_ch), np.arange(n_ch) * 25.0]))
    q_df, _, sp_df = _compute_unit_metrics_and_templates(
        recording_id="P32",
        sorting_mode="grouped",
        sorter_name="mock_threshold",
        mask_key="shank0",
        channel_ids=ch_ids,
        wave_recording=rec,
        unit_spikes_s={"u1": sp1, "u2": sp2},
        analysis_spans=[(0.0, dur_s)],
        curation_cfg={"max_isolation_channels": 8},
    )
    assert len(q_df) == 2 and len(sp_df) == len(sp1) + len(sp2)
    assert set(q_df["peak_channel_id"]) == {"CH03", "CH25"}
    assert np.isfinite(q_df["isolation_distance"].to_numpy(float)).all()
    assert np.isfinite(q_df["l_ratio"].to_numpy(float)).all()

    # Spike-Field PPC prefers same_region_other_channel over same_channel when >=2 contacts share a region
    sf_lfp = 1000.0
    t_lfp = np.arange(int(20.0 * sf_lfp)) / sf_lfp
    lfp3 = np.column_stack(
        [
            30.0 * np.cos(2 * np.pi * 8.0 * t_lfp),
            30.0 * np.cos(2 * np.pi * 8.0 * t_lfp),
            30.0 * np.sin(2 * np.pi * 8.0 * t_lfp),
        ]
    ).astype(np.float32)
    # Put a giant artifact in [8.0, 9.0] s (masked out via clean_spans_by_channel)
    lfp3[8000:9000, :] = 100_000.0
    clean_sp = [(0.0, 7.5), (9.5, 20.0)]
    spikes_8hz = np.arange(2.5, 17.5, 0.25)  # peaks of 8 Hz cosine
    cur_u = pd.DataFrame(
        [
            {"unit_key": "u_ca1", "peak_channel_id": "WB01"},
            {"unit_key": "u_pfc", "peak_channel_id": "WB03"},
        ]
    )
    regs = pd.DataFrame(
        [
            {"recording_id": "R1", "channel_id": "WB01", "region": "CA1"},
            {"recording_id": "R1", "channel_id": "WB02", "region": "CA1"},
            {"recording_id": "R1", "channel_id": "WB03", "region": "PFC"},
        ]
    )
    ppc_df = compute_spike_field_ppc(
        lfp3,
        sf_lfp,
        ["WB01", "WB02", "WB03"],
        recording_id="R1",
        unit_spike_trains={"u_ca1": spikes_8hz, "u_pfc": spikes_8hz},
        curated_units_df=cur_u,
        regions_df=regs,
        clean_spans_by_channel={"WB01": clean_sp, "WB02": clean_sp, "WB03": clean_sp},
        bands={"theta": (6.0, 10.0)},
        edge_trim_sec=1.0,
    )
    row_ca1 = ppc_df.loc[ppc_df["unit_key"] == "u_ca1"].iloc[0]
    row_pfc = ppc_df.loc[ppc_df["unit_key"] == "u_pfc"].iloc[0]
    assert row_ca1["lfp_pairing_scope"] == "same_region_other_channel" and row_ca1["channel_id"] == "WB02"
    assert row_pfc["lfp_pairing_scope"] == "same_channel" and row_pfc["channel_id"] == "WB03"
    assert float(row_ca1["spike_field_ppc"]) > 0.85

    # MUA threshold ignores huge masked startup artifact [0.0, 5.0] s
    sig_mua = rng.normal(0.0, 5.0, size=(int(15.0 * sf), 1)).astype(np.float32)
    sig_mua[: int(5.0 * sf), 0] += rng.normal(0.0, 500.0, size=int(5.0 * sf)).astype(np.float32)
    for st in np.arange(6.0, 14.0, 0.2):
        k = int(st * sf)
        sig_mua[k : k + len(wf1), 0] += wf1
    rec_mua = si.NumpyRecording([sig_mua], sampling_frequency=sf, channel_ids=["WB01"])
    bad_mua = pd.DataFrame([{"recording_id": "M1", "stream_id": "WBC", "channel_id": "WB01", "start_s": 0.0, "stop_s": 5.0}])
    mua_sp, mua_sum = extract_channel_mua_products(
        rec_mua, recording_id="M1", usable_channel_ids=["WB01"], bad_intervals=bad_mua, pad_s=0.2
    )
    assert int(mua_sum.loc[0, "n_mua_spikes"]) >= 25
    assert float(mua_sum.loc[0, "threshold_uV"]) < 60.0

    # Interactive unit_review.html & cohort_unit_review.html UX features
    rev_dir = tmp_path / "rev_ux"
    q_path = tmp_path / "q.parquet"
    q_ux = pd.DataFrame(
        [
            {
                "recording_id": "R1",
                "unit_key": "R1__WB01__u1",
                "unit_id": "u1",
                "auto_tier": "usable_responsive",
                "snr": 4.2,
                "isi_violation_fraction": 0.05,
                "isi_violations_ratio": 0.8,
                "presence_ratio": 0.9,
                "num_spikes": 120,
                "isi_hist_0_25ms_json": json.dumps([3] + [1] * 24),
            }
        ]
    )
    q_ux.to_parquet(q_path, index=False)
    rev_res = export_unit_review(
        review_dir=rev_dir,
        quality_metrics_path=q_path,
        waveform_templates_path=None,
        curation_cfg={"retained_tiers": ["strict_sua", "usable_responsive"]},
    )
    html_p = Path(rev_res["review_html"])
    h_txt = html_p.read_text(encoding="utf-8")
    for token in ("localStorage", "note-input", "applyFilter", "High ISI"):
        assert token in h_txt

    deriv_ux = tmp_path / "deriv_ux"
    lay_ux = RecordingLayout(deriv_ux, "R1", sorting_mode="per_channel", sorter="mock_threshold")
    lay_ux.sorting.mkdir(parents=True, exist_ok=True)
    q_ux.to_parquet(lay_ux.sorting / "quality_metrics_automatic.parquet", index=False)
    coh_p = generate_cohort_review_html(
        deriv_ux, ["R1"], sorting_mode="per_channel", sorter="mock_threshold",
        curation_cfg={"retained_tiers": ["strict_sua", "usable_responsive"]},
    )
    c_txt = coh_p.read_text(encoding="utf-8")
    for token in ("localStorage", "note-input", "applyFilter", "High ISI"):
        assert token in c_txt


# ---------------------------------------------------------------------------
# 5. v2.0.0 release audit fixes: config whitelist, pre_onset_phase_band_hz,
#    rereferenced causal pre-onset phase, 2-panel PSTH SVG, paired_t contrasts,
#    and per-channel guarded MUA fallback exposure denominators
# ---------------------------------------------------------------------------
def test_v2_release_audit_fixes_config_reref_phase_psth_svg_and_mua_exposure(tmp_path: Path) -> None:
    # 1. Config whitelist accepts all 5 code-supported keys + pre_onset_phase_band_hz
    cfg_p = tmp_path / "full_custom.yaml"
    cfg_p.write_text(
        "\n".join(
            [
                "curation:",
                "  max_isolation_channels: 12",
                "lfp:",
                "  rereference_mode: bipolar_adjacent",
                "  mains_freq_hz: 50.0",
                "  pre_onset_phase_band_hz: [6.0, 10.0]",
                "  state_window_sec: 8.0",
                "  state_step_sec: 4.0",
                "  spike_field_min_spikes: 15",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_p)
    assert loaded["curation"]["max_isolation_channels"] == 12
    assert loaded["lfp"]["mains_freq_hz"] == 50.0
    assert loaded["lfp"]["state_window_sec"] == 8.0
    assert loaded["lfp"]["state_step_sec"] == 4.0
    assert loaded["lfp"]["spike_field_min_spikes"] == 15
    assert loaded["lfp"]["pre_onset_phase_band_hz"] == [6.0, 10.0]

    # 2. Rereferenced bipolar_adjacent precheck pre-onset phase honors pre_onset_phase_band_hz=[6, 10]
    #    with 0.0-bit post-onset causality AND renders genuine 2-panel Evoked PSTH + Delta SVG!
    sf = 10000.0
    dur_s = 16.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    rng = np.random.default_rng(202605)
    wf_t = np.linspace(-0.4, 0.8, 13)
    wf = (-130.0 * np.exp(-0.5 * (wf_t / 0.13) ** 2) + 40.0 * np.exp(-0.5 * ((wf_t - 0.32) / 0.17) ** 2)).astype(np.float32)

    sig3 = rng.normal(0.0, 5.0, size=(n, 3)).astype(np.float32)
    sig3[:, 0] += (60.0 * np.cos(2.0 * np.pi * 8.0 * t)).astype(np.float32)
    sig3[:, 1] += (20.0 * np.cos(2.0 * np.pi * 8.0 * t)).astype(np.float32)
    sig3[:, 2] += (-25.0 * np.cos(2.0 * np.pi * 8.0 * t)).astype(np.float32)
    for st in np.arange(0.5, dur_s - 0.5, 0.25):
        k = int(round(st * sf))
        sig3[k : k + len(wf), 0] += wf
        sig3[k : k + len(wf), 1] += wf

    sig3_mut = sig3.copy()
    sig3_mut[int(8.0 * sf) : int(8.5 * sf), :] += 500_000.0

    runner = CliRunner()
    pre_ph_tables = []
    clean_proj: Path | None = None
    for tag, arr in (("clean", sig3), ("mut", sig3_mut)):
        raw_d = tmp_path / f"raw_bp_{tag}"
        raw_d.mkdir()
        np.save(raw_d / "R1.npy", arr)
        proj_d = tmp_path / f"proj_bp_{tag}"
        assert runner.invoke(app, ["init", "--raw-dir", str(raw_d), "--out", str(proj_d), "--fs", "10000"]).exit_code == 0
        sh_p = proj_d / "experiment_sheet.xlsx"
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
        sh["Events"] = pd.DataFrame([{"recording_id": "R1", "event_id": "e1", "event_name": "stim", "event_time_s": "8.0"}])
        write_excel_workbook(sh_p, sh)
        r_pre = runner.invoke(app, ["precheck", str(proj_d), "--config", str(cfg_p)])
        assert r_pre.exit_code == 0, r_pre.output
        lay = RecordingLayout(proj_d / "derivatives", "R1", sorting_mode="per_channel", sorter="mock_threshold")
        ph_df = pd.read_parquet(lay.lfp / "event_pre_onset_phases.parquet")
        assert ph_df["channel_id"].tolist() == ["WB01-WB02", "WB02-WB03"]
        assert np.allclose(ph_df["phase_band_lo_hz"].to_numpy(float), 6.0)
        assert np.allclose(ph_df["phase_band_hi_hz"].to_numpy(float), 10.0)
        assert ph_df["phase_rad"].notna().all()
        pre_ph_tables.append(ph_df)
        if tag == "clean":
            clean_proj = proj_d

    # Exact 0.0-bit causality under bipolar_adjacent rereferencing
    assert np.array_equal(pre_ph_tables[0]["phase_rad"].to_numpy(float), pre_ph_tables[1]["phase_rad"].to_numpy(float))

    assert clean_proj is not None
    assert runner.invoke(app, ["upstream", str(clean_proj), "--config", str(cfg_p)]).exit_code == 0
    lay_c = RecordingLayout(clean_proj / "derivatives", "R1", sorting_mode="per_channel", sorter="mock_threshold")
    tpl_c = pd.read_csv(lay_c.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl_c["decision"] = np.where(tpl_c["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
    tpl_c["reviewer"] = "DrAudit"
    tpl_c.to_csv(lay_c.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(clean_proj), "--config", str(cfg_p)]).exit_code == 0

    bnd_c = load_canonical_bundle(clean_proj / "derivatives", verify_hashes=True)
    ph_locked = bnd_c.event_pre_onset_phases("R1")
    ph_ondemand = bnd_c.compute_event_pre_onset_phases("R1", band_hz=(6.0, 10.0), event_name="stim")
    assert ph_locked is not None and ph_locked["channel_id"].tolist() == ph_ondemand["channel_id"].tolist()

    r_ev = runner.invoke(
        app,
        [
            "analyze", str(clean_proj), "--recipe", "evoked-psth", "--event-name", "stim",
            "--pre-sec", "2", "--post-sec", "2", "--baseline-start-sec", "-2", "--baseline-stop-sec", "0",
            "--response-start-sec", "0", "--response-stop-sec", "2",
        ],
    )
    assert r_ev.exit_code == 0, r_ev.output
    svg_p = clean_proj / "derivatives" / "recipes" / "evoked-psth" / "figures" / "evoked_delta_by_animal.svg"
    assert svg_p.is_file()
    svg_txt = svg_p.read_text(encoding="utf-8")
    assert "PSTH (stim)" in svg_txt and "Animal-Level Delta" in svg_txt

    # 3. SubjectInferenceEngine.paired_contrasts supports optional primary_test='paired_t' & fdr_alpha_0p05_achievable
    recs_6 = pd.DataFrame([{"recording_id": f"R{i}", "animal_id": f"A{i}", "group": "Drug"} for i in range(6)])
    rows_6 = []
    for i in range(6):
        rows_6.append({"inference_unit_id": f"A{i}", "inference_unit_type": "animal", "group": "Drug", "analysis_label": "base", "val": 1.0 + 0.05 * i})
        rows_6.append({"inference_unit_id": f"A{i}", "inference_unit_type": "animal", "group": "Drug", "analysis_label": "p1", "val": 4.0 + 0.08 * i})
        rows_6.append({"inference_unit_id": f"A{i}", "inference_unit_type": "animal", "group": "Drug", "analysis_label": "p2", "val": 5.0 + 0.06 * i})
    inf_6 = SubjectInferenceEngine(recs_6, experimental_design="paired", minimum_n_for_test=6)
    pc_w = inf_6.paired_contrasts(pd.DataFrame(rows_6), [("base", "p1"), ("base", "p2")], value_column="val")
    assert (pc_w["primary_test"] == "wilcoxon_paired").all()
    assert (pc_w["test_status"] == "tested_wilcoxon_paired").all()
    assert bool(pc_w["alpha_0p05_achievable"].all())
    assert not bool(pc_w["fdr_alpha_0p05_achievable"].any())

    pc_t = inf_6.paired_contrasts(
        pd.DataFrame(rows_6), [("base", "p1"), ("base", "p2")], value_column="val", primary_test="paired_t"
    )
    assert (pc_t["primary_test"] == "paired_t").all()
    assert (pc_t["test_status"] == "tested_paired_t").all()
    assert bool(pc_t["fdr_alpha_0p05_achievable"].all())
    assert (pc_t["fdr_q_value"].to_numpy(float) < 0.01).all()

    # 4. --use-mua-fallback uses exact per-channel guarded mask_key ('mua__WB01' vs 'mua__WB02')
    #    without cross-channel local mask leakage and labels entity_type='channel_mua'
    sig_m = rng.normal(0.0, 5.0, size=(n, 2)).astype(np.float32)
    for st in np.arange(0.4, dur_s - 0.4, 0.2):
        k = int(round(st * sf))
        sig_m[k : k + len(wf), 0] += wf
        sig_m[k : k + len(wf), 1] += wf
    # Inject a 0.2 s local WBC artifact ONLY on WB01 at [3.0, 3.2] s (1.25% < 5% demotion threshold)
    sig_m[int(3.0 * sf) : int(3.2 * sf), 0] += 5000.0

    raw_mua = tmp_path / "raw_mua_exp"
    raw_mua.mkdir()
    np.save(raw_mua / "M1.npy", sig_m)
    proj_mua = tmp_path / "proj_mua_exp"
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_mua), "--out", str(proj_mua), "--fs", "10000"]).exit_code == 0
    sh_m_p = proj_mua / "experiment_sheet.xlsx"
    sh_m = read_excel_workbook(sh_m_p)
    sh_m["Recordings"]["group"] = ["Control"]
    sh_m["Recordings"]["animal_id"] = ["M01"]
    sh_m["Recordings"]["wb_input_reference"] = "hardware_native"
    sh_m["Recordings"]["lfp_input_reference"] = "hardware_native"
    hw_m = sh_m["Hardware"].set_index("key")
    hw_m.loc["experimental_design", "value"] = "independent"
    hw_m.loc["electrode_type", "value"] = "microwire"
    hw_m.loc["sorting_mode", "value"] = "per_channel"
    hw_m.loc["sorter_name", "value"] = "mock_threshold"
    hw_m.loc["spike_reference", "value"] = "none"
    hw_m.loc["enable_channel_mua", "value"] = "true"
    sh_m["Hardware"] = hw_m.reset_index()
    sh_m["Epochs"] = pd.DataFrame(
        [
            {"recording_id": "M1", "epoch_id": "ep_base", "phase": "baseline", "start_time": "0", "stop_time": "10"},
            {"recording_id": "M1", "epoch_id": "ep_post", "phase": "treatment", "start_time": "10", "stop_time": "END"},
        ]
    )
    write_excel_workbook(sh_m_p, sh_m)
    assert runner.invoke(app, ["precheck", str(proj_mua)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_mua)]).exit_code == 0
    lay_m = RecordingLayout(proj_mua / "derivatives", "M1", sorting_mode="per_channel", sorter="mock_threshold")
    tpl_m = pd.read_csv(lay_m.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    # Exclude every unit so curated SUA == 0 and --use-mua-fallback activates!
    tpl_m["decision"] = np.where(tpl_m["auto_tier"] == "empty_cohort", "confirm_empty", "excluded")
    tpl_m["reviewer"] = "DrMUA"
    tpl_m.to_csv(lay_m.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_mua)]).exit_code == 0

    r_mua_ph = runner.invoke(app, ["analyze", str(proj_mua), "--recipe", "phase-pharmacology", "--use-mua-fallback"])
    assert r_mua_ph.exit_code == 0, r_mua_ph.output
    up_df = pd.read_parquet(proj_mua / "derivatives" / "recipes" / "phase-pharmacology" / "unit_phase_rates.parquet")
    assert not up_df.empty
    assert set(up_df["entity_type"].astype(str)) == {"channel_mua"}
    base_wb01 = float(up_df.loc[(up_df["unit_key"] == "WB01") & (up_df["phase"] == "baseline"), "valid_duration_s"].iloc[0])
    base_wb02 = float(up_df.loc[(up_df["unit_key"] == "WB02") & (up_df["phase"] == "baseline"), "valid_duration_s"].iloc[0])
    # WB02 has no local artifact -> only loses 10 ms start edge guard (~9.99 s)
    assert abs(base_wb02 - 9.99) < 0.02, f"WB02 should not be masked by WB01's local artifact: {base_wb02}"
    # WB01 loses [3.0, 3.2] + 2*0.5 s pad + 2*0.01 s edge guard (~1.22 s) -> ~8.77 s
    assert (base_wb02 - base_wb01) > 1.15 and base_wb01 < 8.85, (
        f"WB01 valid_duration_s={base_wb01:.3f}s failed to account for 0.5s mask padding + 10ms MUA edge guard"
    )


def test_v2_first_release_polish_collinearity_multitaper_fallback_and_bipolar_ppc(tmp_path: Path) -> None:
    """Verify v2.0.0 first-release polish:
    1) Relative float32 collinearity floor in `pairwise_coupling_by_band` (zero spurious Orth-AEC/WPLI on zero-lag copies).
    2) Explicit `psd_method_used` provenance when `psd_method='multitaper'` falls back to Welch on short spans.
    3) Bipolar constituent channel mask resolution (`WB01-WB02` / `CA1-1-CA1-2`) in `spike_field_ppc`.
    """
    rng = np.random.default_rng(2026)
    sf_lfp = 1000.0
    t = np.arange(0, 30.0, 1.0 / sf_lfp)
    env = 1.0 + 0.8 * np.sin(2.0 * np.pi * 0.5 * t)
    sig_cos = env * np.cos(2.0 * np.pi * 8.0 * t)
    sig_sin = env * np.sin(2.0 * np.pi * 8.0 * t)
    base = sig_sin + 0.1 * rng.standard_normal(t.size)
    bands = {"theta": (4.0, 12.0)}

    # 1. Pure zero-lag collinearity returns exact 0.0 (not spurious ~0.36 float32 quantization correlation)
    r_ident = pairwise_coupling_by_band(np.column_stack([base, base]).astype(np.float32), sf_lfp, ["c0", "c1"], bands)[0]
    r_scaled = pairwise_coupling_by_band(np.column_stack([base, 1.7 * base]).astype(np.float32), sf_lfp, ["c0", "c1"], bands)[0]
    assert r_ident["orth_amplitude_envelope_correlation"] == 0.0
    assert r_ident["wpli_debiased"] == 0.0
    assert r_scaled["orth_amplitude_envelope_correlation"] == 0.0
    assert r_scaled["wpli_debiased"] == 0.0

    # True 90-deg phase-lagged coupled signals stay strongly positive; flat dead channel stays NaN
    r_lag = pairwise_coupling_by_band(
        np.column_stack([sig_cos + 0.05 * rng.standard_normal(t.size), sig_sin + 0.05 * rng.standard_normal(t.size)]).astype(np.float32),
        sf_lfp,
        ["c0", "c1"],
        bands,
    )[0]
    assert r_lag["orth_amplitude_envelope_correlation"] > 0.95
    assert r_lag["wpli_debiased"] > 0.2

    r_flat = pairwise_coupling_by_band(np.column_stack([base, np.zeros_like(base)]).astype(np.float32), sf_lfp, ["c0", "c1"], bands)[0]
    assert np.isnan(r_flat["orth_amplitude_envelope_correlation"])
    assert np.isnan(r_flat["wpli_debiased"])

    # 2. Explicit `psd_method_used` tracks multitaper vs short-span Welch fallback
    lfp_10s = rng.normal(0.0, 10.0, size=(10000, 1)).astype(np.float32)
    dpss_cfg = {"dpss_window_sec": 6.0, "dpss_step_sec": 1.0, "dpss_nw": 3.0, "dpss_ktap": 5}
    bp_short, ap_short, _, _ = compute_recording_lfp_products(
        lfp_10s,
        sf_lfp,
        ["L1"],
        recording_id="R1",
        clean_spans_by_channel={"L1": [(0.0, 4.0)]},
        common_clean_spans=[(0.0, 4.0)],
        bands=bands,
        psd_method="multitaper",
        dpss_cfg=dpss_cfg,
    )
    assert bp_short["psd_method_used"].tolist() == ["welch_fallback_short_span"]
    assert ap_short["psd_method_used"].tolist() == ["welch_fallback_short_span"]

    bp_long, ap_long, _, _ = compute_recording_lfp_products(
        lfp_10s,
        sf_lfp,
        ["L1"],
        recording_id="R1",
        clean_spans_by_channel={"L1": [(0.0, 8.0)]},
        common_clean_spans=[(0.0, 8.0)],
        bands=bands,
        psd_method="multitaper",
        dpss_cfg=dpss_cfg,
    )
    assert bp_long["psd_method_used"].tolist() == ["multitaper"]
    assert ap_long["psd_method_used"].tolist() == ["multitaper"]

    ep_df = pd.DataFrame(
        [
            {"recording_id": "R1", "epoch_id": "ep_short", "phase": "short", "start_s": 0.0, "stop_s": 4.0},
            {"recording_id": "R1", "epoch_id": "ep_long", "phase": "long", "start_s": 0.0, "stop_s": 8.0},
        ]
    )
    ep_bp = compute_epoch_lfp_band_power(
        lfp_10s,
        sf_lfp,
        ["L1"],
        recording_id="R1",
        epochs_df=ep_df,
        clean_spans_by_channel={"L1": [(0.0, 10.0)]},
        bands=bands,
        psd_method="multitaper",
        dpss_cfg=dpss_cfg,
    )
    ep_methods = dict(zip(ep_bp["epoch_id"].astype(str), ep_bp["psd_method_used"].astype(str)))
    assert ep_methods == {"ep_short": "welch_fallback_short_span", "ep_long": "multitaper"}

    # 3. Bipolar constituent channel mask lookup (`LFP01-LFP02`, hyphenated `CA1-1-CA1-2`, and `spike_field_ppc`)
    assert _resolve_lfp_mask_constituents("LFP01-LFP02", pd.DataFrame([{"channel_id": "LFP01"}])) == ["LFP01", "LFP02"]
    assert _resolve_lfp_mask_constituents("CA1-1-CA1-2", pd.DataFrame([{"channel_id": "CA1-1"}])) == ["CA1-1", "CA1-2"]
    assert _resolve_lfp_mask_constituents("CA1-1", pd.DataFrame([{"channel_id": "CA1-1"}])) == ["CA1-1"]

    sf = 10000.0
    dur_s = 16.0
    n = int(dur_s * sf)
    t_w = np.arange(n) / sf
    wf_t = np.linspace(-0.4, 0.8, 13)
    wf = (-140.0 * np.exp(-0.5 * (wf_t / 0.14) ** 2) + 42.0 * np.exp(-0.5 * ((wf_t - 0.32) / 0.18) ** 2)).astype(np.float32)

    sig_clean = rng.normal(0.0, 5.0, size=(n, 2)).astype(np.float32)
    sig_clean[:, 0] += (55.0 * np.cos(2.0 * np.pi * 8.0 * t_w)).astype(np.float32)
    sig_clean[:, 1] += (-20.0 * np.cos(2.0 * np.pi * 8.0 * t_w)).astype(np.float32)
    for st in np.arange(0.5, dur_s - 0.5, 0.2):
        k = int(round(st * sf))
        sig_clean[k : k + len(wf), 0] += wf
        sig_clean[k : k + len(wf), 1] += wf

    # Inject a 0.3 s contact-local artifact ONLY on WB01 at [7.0, 7.3] s (< 5% demotion threshold)
    sig_masked = sig_clean.copy()
    sig_masked[int(7.0 * sf) : int(7.3 * sf), 0] += 5000.0

    cfg_bp = tmp_path / "bipolar_ppc.yaml"
    cfg_bp.write_text("lfp:\n  rereference_mode: bipolar_adjacent\n  persist_decimated_trace: true\n", encoding="utf-8")
    runner = CliRunner()
    counts_by_tag: dict[str, tuple[int, int]] = {}
    for tag, arr in (("clean", sig_clean), ("masked", sig_masked)):
        raw_d = tmp_path / f"raw_bppc_{tag}"
        raw_d.mkdir()
        np.save(raw_d / "R1.npy", arr)
        proj_d = tmp_path / f"proj_bppc_{tag}"
        assert runner.invoke(app, ["init", "--raw-dir", str(raw_d), "--out", str(proj_d), "--fs", "10000"]).exit_code == 0
        sh_p = proj_d / "experiment_sheet.xlsx"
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
        write_excel_workbook(sh_p, sh)
        assert runner.invoke(app, ["precheck", str(proj_d), "--config", str(cfg_bp)]).exit_code == 0
        assert runner.invoke(app, ["upstream", str(proj_d), "--config", str(cfg_bp)]).exit_code == 0
        lay = RecordingLayout(proj_d / "derivatives", "R1", sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
        tpl["reviewer"] = "DrAudit"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
        assert runner.invoke(app, ["resume", str(proj_d), "--config", str(cfg_bp)]).exit_code == 0

        bnd = load_canonical_bundle(proj_d / "derivatives", verify_hashes=True)
        ppc_locked = bnd.spike_field_ppc("R1")
        ppc_ondemand = bnd.compute_spike_field_ppc("R1")
        assert ppc_locked is not None and not ppc_locked.empty
        assert set(ppc_locked["channel_id"].astype(str)) == {"WB01-WB02"}
        # Inspect WB02's unit (which has NO WBC mask of its own, so only WB01's LFP mask can reduce its clean spikes!)
        u_wb02_l = ppc_locked.loc[ppc_locked["unit_key"].astype(str).str.contains("WB02") & (ppc_locked["band"] == "theta_4_8")]
        u_wb02_o = ppc_ondemand.loc[ppc_ondemand["unit_key"].astype(str).str.contains("WB02") & (ppc_ondemand["band"] == "theta_4_8")]
        assert not u_wb02_l.empty and not u_wb02_o.empty
        counts_by_tag[tag] = (int(u_wb02_l["n_spikes_clean"].iloc[0]), int(u_wb02_o["n_spikes_clean"].iloc[0]))

    assert counts_by_tag["masked"][0] < counts_by_tag["clean"][0], (
        f"Frozen bipolar spike_field_ppc failed to exclude WB01 contact-local LFP mask: {counts_by_tag}"
    )
    assert counts_by_tag["masked"][1] < counts_by_tag["clean"][1], (
        f"On-demand bipolar compute_spike_field_ppc failed to exclude WB01 contact-local LFP mask: {counts_by_tag}"
    )


def test_pandas3_string_dtype_and_si0106_private_t_start_compat(tmp_path: Path) -> None:
    """Verify compatibility with pandas >= 3.0 StringDtype workbooks and SpikeInterface >= 0.106 segment internals."""
    from types import SimpleNamespace

    from ephysflow.io import get_recording_start_time_s

    # 1. SpikeInterface 0.106+ stores segment start time / time vector on `segments[0]._t_start` / `_time_vector`
    dummy_tstart = SimpleNamespace(segments=[SimpleNamespace(_t_start=10.0, _time_vector=None)])
    assert np.isclose(get_recording_start_time_s(dummy_tstart), 10.0)
    dummy_tvec = SimpleNamespace(segments=[SimpleNamespace(_t_start=None, _time_vector=np.array([12.5, 12.6]))])
    assert np.isclose(get_recording_start_time_s(dummy_tvec), 12.5)
    dummy_pub = SimpleNamespace(get_start_time=lambda segment_index=0: 7.25)
    assert np.isclose(get_recording_start_time_s(dummy_pub), 7.25)

    # 2. `read_excel_workbook` returns object-typed columns & `compile_experiment_sheet` mutates inferred duration_s cleanly
    bin_p = tmp_path / "compat_hdrless.bin"
    bin_p.write_bytes(np.zeros((100000, 2), dtype=np.int16).tobytes())
    xlsx_p = tmp_path / "compat_sheet.xlsx"
    write_excel_workbook(
        xlsx_p,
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
                ]
            ),
            "Epochs": pd.DataFrame(
                [{"recording_id": "B1", "epoch_id": "ep1", "phase": "base", "start_time": "0", "stop_time": "END"}]
            ),
        },
    )
    loaded = read_excel_workbook(xlsx_p)
    assert loaded["Recordings"]["duration_s"].dtype == object
    meta_out = tmp_path / "meta_out"
    compile_experiment_sheet(xlsx_p, meta_out)
    ep_out = pd.read_csv(meta_out / "epochs.csv")
    assert np.isclose(float(ep_out.loc[0, "stop_s"]), 10.0)
