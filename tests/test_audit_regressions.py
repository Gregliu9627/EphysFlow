"""Comprehensive regression tests covering all 9 P1 external audit findings in EphysFlow v2.0.0."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import spikeinterface as si
from typer.testing import CliRunner

from ephysflow.cli import app
from ephysflow.cli_human.commands import _open_row_stream
from ephysflow.cli_human.excel_sheet import (
    compile_experiment_sheet,
    read_excel_workbook,
    write_excel_workbook,
)
from ephysflow.core.bundle import load_canonical_bundle
from ephysflow.downstream.exposure import ExposureClock
from ephysflow.downstream.inference import SubjectInferenceEngine
from ephysflow.lfp import extract_antialiased_lfp
from ephysflow.paths import RecordingLayout


def _make_clean_spiking_npy(
    path: Path,
    *,
    sf: float = 10000.0,
    dur_s: float = 12.0,
    n_channels: int = 2,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    sig = rng.normal(0.0, 6.0, size=(n, n_channels)).astype(np.float32)
    t_wf = np.linspace(-0.4, 0.8, 13)
    wf = (-120.0 * np.exp(-0.5 * (t_wf / 0.13) ** 2) + 40.0 * np.exp(-0.5 * ((t_wf - 0.32) / 0.17) ** 2)).astype(np.float32)
    for ch in range(n_channels):
        sig[:, ch] += (18.0 * np.sin(2.0 * np.pi * 6.0 * t)).astype(np.float32)
        for st in np.arange(0.3 + 0.05 * ch, dur_s - 0.3, 0.25):
            idx = int(st * sf)
            sig[idx : idx + len(wf), ch] += wf
    np.save(path, sig)


def _configure_valid_sheet(
    proj_dir: Path,
    *,
    sorter_name: str = "mountainsort5",
    electrode_type: str = "microwire",
    sorting_mode: str = "per_channel",
    tetrode_groups: str = "",
    lfp_paths: dict[str, Path] | None = None,
) -> pd.DataFrame:
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Control" if i % 2 == 0 else "Treatment" for i in range(len(recs))]
    recs["animal_id"] = [f"A{i + 1:02d}" for i in range(len(recs))]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    if lfp_paths:
        recs["lfp_file_path"] = [str(lfp_paths.get(str(r), "")) for r in recs["recording_id"]]
        recs["lfp_sampling_rate_hz"] = ["1000" if str(r) in lfp_paths else "" for r in recs["recording_id"]]
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = electrode_type
    hw.loc["sorting_mode", "value"] = sorting_mode
    hw.loc["sorter_name", "value"] = sorter_name
    hw.loc["spike_reference", "value"] = "none"
    if tetrode_groups:
        hw.loc["tetrode_groups", "value"] = tetrode_groups
    sheets["Hardware"] = hw.reset_index()
    write_excel_workbook(sheet_path, sheets)
    return recs


# ---------------------------------------------------------------------------
# P1-1: Default MountainSort5 CLI regression (per_channel AND tetrode modes)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("electrode_type", "sorting_mode", "n_ch", "tt_groups"),
    [
        ("microwire", "per_channel", 2, ""),
        ("tetrode", "tetrode", 4, "TT1=WB01,WB02,WB03,WB04"),
    ],
)
def test_p1_default_mountainsort5_cli_succeeds_without_invalid_params(
    tmp_path: Path,
    electrode_type: str,
    sorting_mode: str,
    n_ch: int,
    tt_groups: str,
) -> None:
    """Default mountainsort5 sorter must succeed under SI 0.103.0 in both per_channel and tetrode modes."""
    pytest.importorskip("mountainsort5")
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=8.0, n_channels=n_ch, seed=11)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(
        proj_dir,
        sorter_name="mountainsort5",
        electrode_type=electrode_type,
        sorting_mode=sorting_mode,
        tetrode_groups=tt_groups,
    )
    r_pre = runner.invoke(app, ["precheck", str(proj_dir)])
    assert r_pre.exit_code == 0, r_pre.output

    r_up = runner.invoke(app, ["upstream", str(proj_dir)])
    assert r_up.exit_code == 0, f"mountainsort5 ({sorting_mode}) failed: {r_up.output}"

    rid = str(recs["recording_id"].iloc[0])
    lay = RecordingLayout(proj_dir / "derivatives", rid, sorting_mode=sorting_mode, sorter="mountainsort5")
    assert (lay.sorting / "sorted_spikes_raw.parquet").is_file()
    assert (lay.review / "unit_review.html").is_file()

    # Complete manual review and verify bundle locks cleanly with real MountainSort5 output
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
    tpl["reviewer"] = "DrMS5"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)

    r_res = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_res.exit_code == 0, r_res.output
    bundle = load_canonical_bundle(proj_dir / "derivatives", verify_hashes=True)
    assert bundle.recording_ids == [rid]


# ---------------------------------------------------------------------------
# P1-2: Missing or truncated sorted_spikes_raw.parquet MUST fail closed
# ---------------------------------------------------------------------------
def test_p1_missing_or_corrupted_spikes_file_fails_closed(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=20.0, n_channels=2, seed=22)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0

    rid = str(recs["recording_id"].iloc[0])
    deriv = proj_dir / "derivatives"
    lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    assert (tpl["auto_tier"] != "empty_cohort").any(), "Expected real candidate units"
    tpl["decision"] = "retain"
    tpl["reviewer"] = "DrAudit"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)

    # Remove sorted_spikes_raw.parquet -> resume MUST fail closed!
    sp_path = lay.sorting / "sorted_spikes_raw.parquet"
    orig_spikes = pd.read_parquet(sp_path)
    assert len(orig_spikes) > 0
    sp_path.unlink()
    r_missing = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_missing.exit_code != 0, "resume must fail when sorted_spikes_raw.parquet is missing"

    # Write empty spikes parquet while curated units expect >0 spikes -> resume MUST fail closed!
    orig_spikes.iloc[:0].to_parquet(sp_path, index=False)
    r_empty = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_empty.exit_code != 0, "resume must fail when spike counts mismatch curated num_spikes"

    # Restore valid spikes -> resume succeeds and bundle verifies
    orig_spikes.to_parquet(sp_path, index=False)
    r_ok = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_ok.exit_code == 0, r_ok.output
    bundle = load_canonical_bundle(deriv, verify_hashes=True)
    trains = bundle.unit_spike_trains(rid)
    assert sum(len(v) for v in trains.values()) == len(orig_spikes)


# ---------------------------------------------------------------------------
# P1-3: Anti-aliased LFP decimation (994 Hz @ 10 kHz must NOT fold into 6 Hz theta)
#       AND full-length extraction (no 600 s truncation)
# ---------------------------------------------------------------------------
def test_p1_lfp_decimation_prevents_994hz_theta_aliasing_and_no_600s_cap(tmp_path: Path) -> None:
    sf = 10000.0
    dur_s = 12.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    rng = np.random.default_rng(123)
    # Strong 994 Hz tone + mild white noise; naive [::10] decimation aliases 994 Hz -> 6 Hz theta!
    sig = rng.normal(0.0, 5.0, size=(n, 2)).astype(np.float32)
    sig[:, 0] += (200.0 * np.sin(2.0 * np.pi * 994.0 * t)).astype(np.float32)
    sig[:, 1] += (200.0 * np.sin(2.0 * np.pi * 994.0 * t)).astype(np.float32)

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    np.save(raw_dir / "alias_test.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    r_pre = runner.invoke(app, ["precheck", str(proj_dir)])
    assert r_pre.exit_code == 0, r_pre.output

    rid = str(recs["recording_id"].iloc[0])
    bp = pd.read_parquet(proj_dir / "derivatives" / "recordings" / rid / "lfp" / "lfp_band_power.parquet")
    theta_rel = bp.loc[bp["band"] == "theta_4_8", "band_power_fraction"].to_numpy(float)
    assert len(theta_rel) == 2
    # Pure white noise across 1-100 Hz puts ~4% in 4-8 Hz; naive decimation gave 99.91%!
    assert np.all(theta_rel < 0.15), f"994 Hz aliased into theta! band_power_fraction={theta_rel}"

    # Verify full-recording extraction beyond 600 s (no 600 s cap!)
    # Use 2000 Hz -> 1000 Hz (step=2) for 650 s (~1.3M samples, fast in memory)
    sf2 = 2000.0
    n2 = int(650.0 * sf2)
    rec650 = si.NumpyRecording([np.zeros((n2, 1), dtype=np.float32)], sampling_frequency=sf2, channel_ids=["C0"])
    lfp650, out_sf = extract_antialiased_lfp(rec650, ["C0"], target_sf_hz=1000.0, chunk_duration_sec=200.0)
    assert np.isclose(out_sf, 1000.0)
    assert abs(lfp650.shape[0] / out_sf - 650.0) < 0.05


# ---------------------------------------------------------------------------
# P1-4: LFP spectral uses WBC masks when derived from WBC, AND runs LFP QC/scan on separate LFP file
# ---------------------------------------------------------------------------
def test_p1_lfp_uses_wbc_masks_and_qc_on_separate_lfp_file(tmp_path: Path) -> None:
    sf = 10000.0
    dur_s = 30.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    rng = np.random.default_rng(77)

    # Case A: WBC-derived LFP where CH00 stays usable (<10% bad) but has a marked 1.5 s (1.0-2.5 s)
    # WBC artifact containing a huge 600 uV 6 Hz oscillation + high-frequency noise burst.
    # WBC mask MUST be applied to WBC-derived LFP so CH00 theta power stays near baseline noise (<50 uV^2)!
    sig = rng.normal(0.0, 8.0, size=(n, 2)).astype(np.float32)
    i0, i1 = int(1.0 * sf), int(2.5 * sf)
    sig[i0:i1, 0] += (600.0 * np.sin(2.0 * np.pi * 6.0 * t[i0:i1])).astype(np.float32)
    sig[i0:i1, 0] += rng.normal(0.0, 250.0, size=i1 - i0).astype(np.float32)

    raw_dir = tmp_path / "raw_wbc"
    raw_dir.mkdir()
    proj_wbc = tmp_path / "study_wbc"
    np.save(raw_dir / "mask_test.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_wbc), "--fs", "10000"]).exit_code == 0
    recs_w = _configure_valid_sheet(proj_wbc, sorter_name="mock_threshold")
    assert runner.invoke(app, ["precheck", str(proj_wbc)]).exit_code == 0

    rid_w = str(recs_w["recording_id"].iloc[0])
    rec_dir = proj_wbc / "derivatives" / "recordings" / rid_w
    bad = pd.read_parquet(rec_dir / "artifacts" / "bad_intervals.parquet")
    wbc_ch0 = bad.loc[(bad["stream_id"] == "WBC") & (bad["channel_id"] == "WB01")]
    assert not wbc_ch0.empty, f"Expected WBC channel mask on WB01 during 1.0-2.5 s, got {bad}"
    bp = pd.read_parquet(rec_dir / "lfp" / "lfp_band_power.parquet")
    ch0_bp = bp.loc[(bp["channel_id"] == "WB01") & (bp["band"] == "theta_4_8")]
    assert not ch0_bp.empty, "WB01 should remain usable (only 5% masked)"
    # Unmasked 600 uV 6 Hz over 1.5/30 s gives ~9,000 uV^2 theta power; masked clean noise gives <5 uV^2!
    assert float(ch0_bp["band_power"].iloc[0]) < 100.0, f"WBC mask was NOT applied to LFP PSD: {ch0_bp}"

    # Case B: Separate LFP file with a flat/dead channel (LFP_1) -> must run LFP channel QC and exclude dead channel!
    raw_sep = tmp_path / "raw_sep"
    raw_sep.mkdir()
    proj_sep = tmp_path / "study_sep"
    _make_clean_spiking_npy(raw_sep / "sep_rec.npy", sf=10000.0, dur_s=12.0, n_channels=2, seed=88)
    lfp_n = int(12.0 * 1000.0)
    lfp_t = np.arange(lfp_n) / 1000.0
    lfp_arr = np.column_stack(
        [
            (30.0 * np.sin(2.0 * np.pi * 6.0 * lfp_t) + rng.normal(0.0, 4.0, lfp_n)).astype(np.float32),
            np.zeros(lfp_n, dtype=np.float32),  # Dead / flat LFP channel!
        ]
    )
    lfp_path = tmp_path / "sep_rec_lfp.npy"
    np.save(lfp_path, lfp_arr)

    assert runner.invoke(app, ["init", "--raw-dir", str(raw_sep), "--out", str(proj_sep), "--fs", "10000"]).exit_code == 0
    recs_s = _configure_valid_sheet(proj_sep, sorter_name="mock_threshold", lfp_paths={"sep_rec": lfp_path})
    r_pre_s = runner.invoke(app, ["precheck", str(proj_sep)])
    assert r_pre_s.exit_code == 0, r_pre_s.output
    rid_s = str(recs_s["recording_id"].iloc[0])
    lfp_qc_path = proj_sep / "derivatives" / "recordings" / rid_s / "artifacts" / "lfp_channel_qc_effective.parquet"
    assert lfp_qc_path.is_file(), "Separate LFP stream must produce lfp_channel_qc_effective.parquet"
    lfp_qc = pd.read_parquet(lfp_qc_path)
    assert bool(lfp_qc.loc[lfp_qc["channel_id"] == "LFP02", "is_usable"].iloc[0]) is False
    bp_s = pd.read_parquet(proj_sep / "derivatives" / "recordings" / rid_s / "lfp" / "lfp_band_power.parquet")
    assert set(bp_s["channel_id"].astype(str)) == {"LFP01"}, "Dead LFP channel must be excluded from PSD"


# ---------------------------------------------------------------------------
# P1-5: Paired-design repeated-measures stats (no doubled pairs, real paired interaction, exact vs MC naming)
# ---------------------------------------------------------------------------
def test_p1_paired_repeated_measures_counts_interaction_and_exact_vs_mc() -> None:
    """6 animals x 2 paired conditions (A/B) x 2 phases with opposite trajectories."""
    recs = pd.DataFrame(
        [
            {"recording_id": f"M{i}_{g}", "animal_id": f"M{i}", "group": g}
            for i in range(6)
            for g in ("A", "B")
        ]
    )
    rows = []
    for i in range(6):
        # Condition A rises +5 from baseline -> treatment; Condition B drops -5 from baseline -> treatment
        rows.append({"inference_unit_id": f"M{i}", "group": "A", "analysis_label": "baseline", "val": 10.0 + 0.3 * i})
        rows.append({"inference_unit_id": f"M{i}", "group": "A", "analysis_label": "treatment", "val": 15.0 + 0.3 * i})
        rows.append({"inference_unit_id": f"M{i}", "group": "B", "analysis_label": "baseline", "val": 10.0 + 0.2 * i})
        rows.append({"inference_unit_id": f"M{i}", "group": "B", "analysis_label": "treatment", "val": 5.0 + 0.2 * i})
    tbl = pd.DataFrame(rows)

    eng = SubjectInferenceEngine(recs, experimental_design="paired", minimum_n_for_test=6)

    # 1) paired_contrasts MUST stratify by group and report n_pairs == 6 per group (NEVER 12!)
    pc = eng.paired_contrasts(tbl, [("baseline", "treatment")], value_column="val")
    assert len(pc) == 2
    assert set(pc["group"].astype(str)) == {"A", "B"}
    assert (pc["n_pairs"] == 6).all(), f"Expected 6 pairs per condition, got {pc['n_pairs'].tolist()}"
    a_diff = float(pc.loc[pc["group"] == "A", "median_paired_delta"].iloc[0])
    b_diff = float(pc.loc[pc["group"] == "B", "median_paired_delta"].iloc[0])
    assert np.isclose(a_diff, 5.0)
    assert np.isclose(b_diff, -5.0)

    # 2) repeated_factor_omnibus MUST detect opposite A vs B interaction (NOT stat=0, p=1.0!)
    omni = eng.repeated_factor_omnibus(tbl, value_column="val")
    assert omni.loc[0, "test_status"] == "tested"
    assert omni.loc[0, "primary_test"] == "exact_paired_signflip_permutation_interaction"
    assert int(omni.loc[0, "n_animals"]) == 6
    assert int(omni.loc[0, "n_permutations_evaluated"]) == 64  # exact 2^6
    assert float(omni.loc[0, "statistic"]) > 0.0
    assert float(omni.loc[0, "p_value"]) < 0.05

    # 3) Large-N (>5000 permutations) MUST label honestly as monte_carlo_*
    recs_big = pd.DataFrame(
        [{"recording_id": f"M{i}_{g}", "animal_id": f"M{i}", "group": g} for i in range(14) for g in ("A", "B")]
    )
    rows_big = []
    for i in range(14):
        rows_big.append({"inference_unit_id": f"M{i}", "group": "A", "analysis_label": "p1", "val": 1.0})
        rows_big.append({"inference_unit_id": f"M{i}", "group": "A", "analysis_label": "p2", "val": 4.0 + 0.1 * i})
        rows_big.append({"inference_unit_id": f"M{i}", "group": "B", "analysis_label": "p1", "val": 1.0})
        rows_big.append({"inference_unit_id": f"M{i}", "group": "B", "analysis_label": "p2", "val": -2.0 + 0.1 * i})
    eng_big = SubjectInferenceEngine(recs_big, experimental_design="paired", minimum_n_for_test=6)
    omni_big = eng_big.repeated_factor_omnibus(pd.DataFrame(rows_big), value_column="val", n_permutations=200)
    assert omni_big.loc[0, "primary_test"] == "monte_carlo_paired_signflip_permutation_interaction"
    assert int(omni_big.loc[0, "n_permutations_evaluated"]) == 200


# ---------------------------------------------------------------------------
# P1-6: `init` placeholders MUST NOT pass `precheck` when user only confirms hardware
# ---------------------------------------------------------------------------
def test_p1_init_placeholders_rejected_at_precheck(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=5.0, n_channels=2, seed=1)
    _make_clean_spiking_npy(raw_dir / "R2.npy", sf=10000.0, dur_s=5.0, n_channels=2, seed=2)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0

    # User ONLY confirms Hardware, leaving init's default Recordings/Events untouched
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    assert all(str(g) == "UNCONFIRMED_GROUP" for g in sheets["Recordings"]["group"])
    assert all(pd.isna(a) or str(a).strip() == "" for a in sheets["Recordings"]["animal_id"])
    assert sheets["Events"].empty

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()
    write_excel_workbook(sheet_path, sheets)

    r_pre = runner.invoke(app, ["precheck", str(proj_dir)])
    assert r_pre.exit_code != 0, "precheck MUST reject unconfirmed group and blank animal_id placeholders!"


# ---------------------------------------------------------------------------
# P1-7: Clearing Events sheet removes stale events.csv, AND malformed --review-csv fails closed
# ---------------------------------------------------------------------------
def test_p1_stale_events_deleted_and_malformed_review_csv_fails_closed(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    for i in range(2):
        _make_clean_spiking_npy(raw_dir / f"R{i + 1}.npy", sf=10000.0, dur_s=8.0, n_channels=2, seed=30 + i)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")

    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Events"] = pd.DataFrame(
        [{"recording_id": str(recs["recording_id"].iloc[0]), "event_id": "e1", "event_name": "stim", "event_time_s": "4"}]
    )
    write_excel_workbook(sheet_path, sheets)

    meta_dir = proj_dir / "derivatives" / "metadata"
    res1 = compile_experiment_sheet(sheet_path, meta_dir)
    assert res1["n_events"] == 1
    assert (meta_dir / "events.csv").is_file()

    # Clear Events sheet in Excel and re-compile -> stale events.csv MUST be deleted!
    sheets["Events"] = pd.DataFrame(columns=["recording_id", "event_id", "event_name", "event_time_s"])
    write_excel_workbook(sheet_path, sheets)
    res2 = compile_experiment_sheet(sheet_path, meta_dir)
    assert res2["n_events"] == 0
    assert not (meta_dir / "events.csv").exists(), "Stale events.csv remained on disk after clearing Events sheet!"

    # Run precheck + upstream, create valid per-recording reviews, then pass a MALFORMED --review-csv to resume!
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0

    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(proj_dir / "derivatives", rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
        tpl["reviewer"] = "OldReviewer"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)

    bad_review = tmp_path / "broken_review.csv"
    bad_review.write_text("garbage_col1,garbage_col2\nfoo,bar\n", encoding="utf-8")
    r_bad = runner.invoke(app, ["resume", str(proj_dir), "--review-csv", str(bad_review)])
    assert r_bad.exit_code != 0, "resume MUST reject malformed --review-csv instead of falling back to old files!"


# ---------------------------------------------------------------------------
# P1-8: Multi-stream Plexon/Intan stream_id / stream_name / gain_to_uV forwarded by _open_row_stream
# ---------------------------------------------------------------------------
def test_p1_open_row_stream_forwards_wbc_and_lfp_stream_ids() -> None:
    row = {
        "recording_id": "PLX01",
        "file_path": "/data/session.pl2",
        "file_format": "plexon2",
        "wbc_stream_id": "WB_STREAM_0",
        "wbc_stream_name": "WB",
        "lfp_stream_id": "FP_STREAM_1",
        "lfp_stream_name": "FP",
        "wbc_gain_to_uV": "0.195",
        "lfp_gain_to_uV": "1.25",
    }
    with patch("ephysflow.cli_human.commands.open_stream_recording") as mock_open:
        _open_row_stream(row, domain="WBC")
        _, kw_wbc = mock_open.call_args
        assert kw_wbc["stream_domain"] == "WBC"
        assert kw_wbc["stream_id"] == "WB_STREAM_0"
        assert kw_wbc["stream_name"] == "WB"
        assert np.isclose(kw_wbc["gain_to_uV"], 0.195)

        _open_row_stream(row, domain="LFP")
        _, kw_lfp = mock_open.call_args
        assert kw_lfp["stream_domain"] == "LFP"
        assert kw_lfp["stream_id"] == "FP_STREAM_1"
        assert kw_lfp["stream_name"] == "FP"
        assert np.isclose(kw_lfp["gain_to_uV"], 1.25)


# ---------------------------------------------------------------------------
# P1-9: Channel A's 8 s local mask MUST NOT turn Channel B's clean 10 s sliding window into NaN
# ---------------------------------------------------------------------------
def test_p1_channel_a_mask_does_not_discard_channel_b_sliding_window() -> None:
    bad = pd.DataFrame(
        [{"recording_id": "R1", "stream_id": "WBC", "channel_id": "CH_A", "start_s": 0.0, "stop_s": 8.0}]
    )
    clock = ExposureClock("R1", 10.0, bad_intervals=bad, domain="WBC")
    windows = clock.build_sliding_windows(0.0, 10.0, window_s=10.0, step_s=10.0, min_valid_fraction=0.5)
    assert len(windows) == 1
    assert bool(windows.loc[0, "estimable"]) is True

    trains = {
        "u_on_A": np.array([9.0]),  # only 2.0 s clean (<50% of 10 s) -> NaN
        "u_on_B": np.array([5.0]),  # full 10.0 s clean with 1 spike -> 0.1 Hz!
    }
    res = clock.measure_spike_trains(
        trains,
        windows,
        mask_key_by_entity={"u_on_A": "CH_A", "u_on_B": "CH_B"},
    )
    row_a = res.loc[res["unit_key"] == "u_on_A"].iloc[0]
    row_b = res.loc[res["unit_key"] == "u_on_B"].iloc[0]
    assert np.isclose(float(row_a["valid_duration_s"]), 2.0)
    assert np.isnan(float(row_a["firing_rate_hz"]))
    assert np.isclose(float(row_b["valid_duration_s"]), 10.0)
    assert np.isclose(float(row_b["firing_rate_hz"]), 0.1)


# ===========================================================================
# Round-2 External Audit Regressions (6 core items)
# ===========================================================================
def test_r2_p1_clearing_events_deletes_stale_phases_and_bundle_blocks_stale_phases(tmp_path: Path) -> None:
    """Clearing Events and re-running precheck->resume must remove stale event_pre_onset_phases."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=20.0, n_channels=2, seed=41)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    rid = str(recs["recording_id"].iloc[0])

    # Step 1: Add 2 events and run precheck -> event_pre_onset_phases.parquet is created
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": "e1", "event_name": "stim", "event_time_s": "6"},
            {"recording_id": rid, "event_id": "e2", "event_name": "stim", "event_time_s": "14"},
        ]
    )
    write_excel_workbook(sheet_path, sheets)
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0

    deriv = proj_dir / "derivatives"
    ph_p = deriv / "recordings" / rid / "lfp" / "event_pre_onset_phases.parquet"
    assert ph_p.is_file()
    stale_ph_copy = pd.read_parquet(ph_p)
    assert len(stale_ph_copy) > 0

    # Step 2: Clear Events sheet and re-run precheck -> stale phase file MUST be deleted!
    sheets["Events"] = pd.DataFrame(columns=["recording_id", "event_id", "event_name", "event_time_s"])
    write_excel_workbook(sheet_path, sheets)
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert not ph_p.exists(), "Stale event_pre_onset_phases.parquet remained after clearing Events!"

    # Step 3: Upstream + review + resume -> bundle has 0 events and None for event_pre_onset_phases
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
    tpl["reviewer"] = "DrR2"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)

    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0
    bundle = load_canonical_bundle(deriv, verify_hashes=True)
    assert bundle.events.empty
    assert bundle.event_pre_onset_phases(rid) is None

    # Step 4: Adversarial bypass — plant stale phase file without re-running precheck -> resume MUST fail closed!
    stale_ph_copy.to_parquet(ph_p, index=False)
    r_stale = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_stale.exit_code != 0, "resume MUST fail closed when stale event_pre_onset_phases disagrees with events.csv!"


def test_r2_p1_pre_onset_phase_returns_nan_when_pre_onset_lfp_is_masked() -> None:
    """pre_onset_phase & compute_recording_lfp_products MUST return NaN if pre-onset LFP window overlaps a bad span."""
    from ephysflow.lfp import compute_recording_lfp_products, pre_onset_phase

    sf = 1000.0
    t = np.arange(0.0, 20.0, 1.0 / sf)
    lfp = np.column_stack([np.cos(2 * np.pi * 6.0 * t), np.sin(2 * np.pi * 6.0 * t)])

    # Event at t=5.0s requires [3.5, 5.0]s clean (6 cycles at 4 Hz = 1.5s).
    # Mask covers [3.0, 4.8]s -> clean spans are [(0.0, 3.0), (4.8, 20.0)].
    clean_spans = [(0.0, 3.0), (4.8, 20.0)]
    res_masked = pre_onset_phase(lfp[:, 0], sf, int(5.0 * sf), 4.0, 8.0, clean_spans=clean_spans)
    assert np.isnan(res_masked["phase_rad"])
    assert res_masked["method"] == "unobservable_pre_onset_masked"

    # Event at t=12.0s has [10.5, 12.0]s completely inside (4.8, 20.0) -> finite phase!
    res_clean = pre_onset_phase(lfp[:, 0], sf, int(12.0 * sf), 4.0, 8.0, clean_spans=clean_spans)
    assert np.isfinite(res_clean["phase_rad"])
    assert res_clean["method"] == "pre_onset_fir_ar_forecast"

    ev_df = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "e_bad", "event_name": "stim", "event_time_s": 5.0},
            {"recording_id": "R1", "event_id": "e_ok", "event_name": "stim", "event_time_s": 12.0},
        ]
    )
    _, _, _, ph_df = compute_recording_lfp_products(
        lfp,
        sf,
        ["L1", "L2"],
        recording_id="R1",
        clean_spans_by_channel={"L1": clean_spans, "L2": clean_spans},
        common_clean_spans=clean_spans,
        bands={"theta_4_8": (4.0, 8.0)},
        events_df=ev_df,
    )
    assert ph_df.loc[ph_df["event_id"] == "e_bad", "phase_rad"].isna().all()
    assert ph_df.loc[ph_df["event_id"] == "e_ok", "phase_rad"].notna().all()


def test_r2_p1_paired_interaction_omnibus_is_strictly_unit_scale_invariant() -> None:
    """Multiplying zero-residual paired (or independent) data by 0.001 or 1000 must NOT alter p_value or statistic."""
    recs = pd.DataFrame(
        [{"recording_id": f"M{i}_{g}", "animal_id": f"M{i}", "group": g} for i in range(6) for g in ("A", "B")]
    )
    base_rows = []
    for i in range(6):
        # Exact identical condition-difference trajectory across all 6 animals -> zero residual!
        base_rows.append({"inference_unit_id": f"M{i}", "group": "A", "analysis_label": "p1", "val": 10.0 + i})
        base_rows.append({"inference_unit_id": f"M{i}", "group": "A", "analysis_label": "p2", "val": 15.0 + i})
        base_rows.append({"inference_unit_id": f"M{i}", "group": "B", "analysis_label": "p1", "val": 10.0 + i})
        base_rows.append({"inference_unit_id": f"M{i}", "group": "B", "analysis_label": "p2", "val": 5.0 + i})
    base_df = pd.DataFrame(base_rows)
    eng = SubjectInferenceEngine(recs, experimental_design="paired", minimum_n_for_test=6)

    p_vals, stats_vals = [], []
    for scale in (1.0, 1e-3, 1e-6, 1e3):
        scaled = base_df.copy()
        scaled["val"] = scaled["val"] * scale
        omni = eng.repeated_factor_omnibus(scaled, value_column="val")
        p_vals.append(float(omni.loc[0, "p_value"]))
        stats_vals.append(float(omni.loc[0, "statistic"]))

    assert all(np.isclose(p, 2.0 / 64.0) for p in p_vals), f"Paired omnibus p-value varied with scale: {p_vals}"
    assert all(np.isclose(s, 1.0) for s in stats_vals), f"Paired omnibus R^2 stat varied with scale: {stats_vals}"

    # Independent zero-residual scale invariance
    recs_ind = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "A" if i < 3 else "B"} for i in range(6)]
    )
    ind_rows = []
    for i in range(6):
        g = "A" if i < 3 else "B"
        ind_rows.append({"inference_unit_id": f"M{i}", "group": g, "analysis_label": "p1", "val": 1.0})
        ind_rows.append({"inference_unit_id": f"M{i}", "group": g, "analysis_label": "p2", "val": 5.0 if g == "B" else 1.0})
    ind_df = pd.DataFrame(ind_rows)
    eng_ind = SubjectInferenceEngine(recs_ind, experimental_design="independent", minimum_n_for_test=6)
    p1 = float(eng_ind.repeated_factor_omnibus(ind_df, value_column="val").loc[0, "p_value"])
    ind_s = ind_df.copy()
    ind_s["val"] = ind_s["val"] * 1e-3
    p2 = float(eng_ind.repeated_factor_omnibus(ind_s, value_column="val").loc[0, "p_value"])
    assert np.isclose(p1, p2)


def test_r2_p1_paired_difference_in_differences_uses_paired_test_and_enforces_min_n() -> None:
    """Paired DiD must run within-animal paired test (not Welch) and respect minimum_n_for_test=6."""
    recs6 = pd.DataFrame(
        [{"recording_id": f"M{i}_{g}", "animal_id": f"M{i}", "group": g} for i in range(6) for g in ("Vehicle", "Drug")]
    )
    rows6 = []
    # Huge between-animal drift offset (100 * i) masks Drug effect under independent Welch t-test,
    # while within-animal Delta_Drug - Delta_Vehicle is tightly ~ +5.0!
    offsets = [0.0, 100.0, -80.0, 200.0, -150.0, 50.0]
    noise = [0.05, -0.04, 0.03, -0.02, 0.04, -0.03]
    for i in range(6):
        rows6.append({"inference_unit_id": f"M{i}", "group": "Vehicle", "analysis_label": "baseline", "val": 10.0})
        rows6.append({"inference_unit_id": f"M{i}", "group": "Vehicle", "analysis_label": "treatment", "val": 10.0 + offsets[i]})
        rows6.append({"inference_unit_id": f"M{i}", "group": "Drug", "analysis_label": "baseline", "val": 10.0})
        rows6.append({"inference_unit_id": f"M{i}", "group": "Drug", "analysis_label": "treatment", "val": 10.0 + offsets[i] + 5.0 + noise[i]})
    tbl6 = pd.DataFrame(rows6)

    eng6 = SubjectInferenceEngine(recs6, experimental_design="paired", minimum_n_for_test=6)
    did6 = eng6.difference_in_differences(tbl6, pre_label="baseline", post_label="treatment", value_column="val")
    assert did6.loc[0, "primary_test"] == "paired_t_did"
    assert did6.loc[0, "test_status"] == "tested_paired_did"
    assert int(did6.loc[0, "n_pairs"]) == 6
    assert float(did6.loc[0, "p_value"]) < 1e-4, f"Expected strong paired DiD p-value, got {did6.loc[0, 'p_value']}"

    # Shrink to 3 paired animals with minimum_n_for_test=6 -> MUST be underpowered (NOT tested_welch_did!)
    recs3 = recs6.loc[recs6["animal_id"].isin(["M0", "M1", "M2"])].copy()
    tbl3 = tbl6.loc[tbl6["inference_unit_id"].isin(["M0", "M1", "M2"])].copy()
    eng3 = SubjectInferenceEngine(recs3, experimental_design="paired", minimum_n_for_test=6)
    did3 = eng3.difference_in_differences(tbl3, pre_label="baseline", post_label="treatment", value_column="val")
    assert pd.isna(did3.loc[0, "p_value"])
    assert "descriptive_underpowered" in str(did3.loc[0, "test_status"])

    # Crossover data under experimental_design='independent' MUST raise ValueError!
    eng_bad = SubjectInferenceEngine(recs6, experimental_design="independent", minimum_n_for_test=6)
    with pytest.raises(ValueError, match="appear in both"):
        eng_bad.difference_in_differences(tbl6, pre_label="baseline", post_label="treatment", value_column="val")


def test_r2_p1_out_of_bounds_spike_timestamps_fail_bundle_lock(tmp_path: Path) -> None:
    """Shifting spike timestamps beyond recording duration (keeping exact row count) MUST fail closed."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=20.0, n_channels=2, seed=55)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0

    rid = str(recs["recording_id"].iloc[0])
    deriv = proj_dir / "derivatives"
    lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    assert (tpl["auto_tier"] != "empty_cohort").any()
    tpl["decision"] = "retain"
    tpl["reviewer"] = "DrBounds"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)

    sp_path = lay.sorting / "sorted_spikes_raw.parquet"
    orig_sp = pd.read_parquet(sp_path)
    shifted = orig_sp.copy()
    shifted["time_s"] = shifted["time_s"] + 1020.0  # Exact same row count, completely out of [0, 20]s!
    shifted.to_parquet(sp_path, index=False)

    r_oob = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_oob.exit_code != 0, "resume MUST reject out-of-bounds spike timestamps (> duration_s)!"

    # Restore valid spikes -> succeeds cleanly
    orig_sp.to_parquet(sp_path, index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0


def test_r2_blocker_mixed_blank_numeric_stream_ids_stay_strings(tmp_path: Path) -> None:
    """Numeric stream IDs (0, 1) mixed with blank rows MUST stay '0'/'1' (never '0.0'/'1.0') across CSV->reader."""
    from ephysflow.contracts import read_table

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=5.0, n_channels=2, seed=1)
    _make_clean_spiking_npy(raw_dir / "R2.npy", sf=10000.0, dur_s=5.0, n_channels=2, seed=2)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")

    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    # Row 0 has numeric stream IDs 0 and 1; Row 1 is blank!
    recs["wbc_stream_id"] = [0, ""]
    recs["lfp_stream_id"] = [1, ""]
    sheets["Recordings"] = recs
    write_excel_workbook(sheet_path, sheets)

    meta_dir = proj_dir / "derivatives" / "metadata"
    compile_experiment_sheet(sheet_path, meta_dir)
    loaded = read_table(meta_dir / "recordings.csv")
    row0 = loaded.iloc[0].to_dict()
    assert str(row0["wbc_stream_id"]) == "0", f"Got {row0['wbc_stream_id']!r} instead of '0'"
    assert str(row0["lfp_stream_id"]) == "1", f"Got {row0['lfp_stream_id']!r} instead of '1'"

    with patch("ephysflow.cli_human.commands.open_stream_recording") as mock_open:
        _open_row_stream(row0, domain="WBC")
        assert mock_open.call_args.kwargs["stream_id"] == "0"
        _open_row_stream(row0, domain="LFP")
        assert mock_open.call_args.kwargs["stream_id"] == "1"


# ===========================================================================
# Round-3 External Audit Regressions (Core Bundle & Raw-Stream Causality)
# ===========================================================================
def test_r3_p1_failed_precheck_or_updated_event_times_cannot_lock_old_phases(tmp_path: Path) -> None:
    """Keeping event_id while changing event_time_s (8,18 -> 9,19) + failed precheck MUST block resume."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=25.0, n_channels=2, seed=71)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    rid = str(recs["recording_id"].iloc[0])

    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": "e1", "event_name": "stim", "event_time_s": "8"},
            {"recording_id": rid, "event_id": "e2", "event_name": "stim", "event_time_s": "18"},
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
    tpl["reviewer"] = "DrR3"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    # Change event times from 8, 18 -> 9, 19 keeping event_ids e1, e2, then fail precheck with a bad config!
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": "e1", "event_name": "stim", "event_time_s": "9"},
            {"recording_id": rid, "event_id": "e2", "event_name": "stim", "event_time_s": "19"},
        ]
    )
    write_excel_workbook(sheet_path, sheets)
    bad_cfg = tmp_path / "broken_config.yaml"
    bad_cfg.write_text("qc: 'not_a_dict'\nlfp: 123\n", encoding="utf-8")

    r_bad_pre = runner.invoke(app, ["precheck", str(proj_dir), "--config", str(bad_cfg)])
    assert r_bad_pre.exit_code != 0
    r_res_after_fail = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_res_after_fail.exit_code != 0, "resume MUST fail after an aborted/failed precheck!"

    # Run a clean precheck -> phases update to 9, 19s -> resume succeeds!
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0
    b_clean = load_canonical_bundle(deriv, verify_hashes=True)
    ph_clean = b_clean.event_pre_onset_phases(rid)
    assert ph_clean is not None and set(np.round(ph_clean["event_time_s"].to_numpy(float), 3)) == {9.0, 19.0}

    # Even if someone directly edits metadata/events.csv timestamps without touching precheck, resume MUST fail!
    ev_csv = deriv / "metadata" / "events.csv"
    ev_mod = pd.read_csv(ev_csv)
    ev_mod["event_time_s"] = [10.0, 20.0]
    ev_mod.to_csv(ev_csv, index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code != 0


def test_r3_p1_missing_clean_interval_map_fails_resume_and_bundle_load(tmp_path: Path) -> None:
    """Removing clean_interval_map.parquet MUST fail both `ephys resume` and `load_canonical_bundle`."""
    import json

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=20.0, n_channels=2, seed=72)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    rid = str(recs["recording_id"].iloc[0])

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    assert (tpl["auto_tier"] != "empty_cohort").any()
    tpl["decision"] = "retain"
    tpl["reviewer"] = "DrCIM"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)

    cim_p = lay.sorting / "clean_interval_map.parquet"
    cim_backup = pd.read_parquet(cim_p)
    cim_p.unlink()

    # 1) resume MUST fail when clean_interval_map.parquet is missing!
    r_no_cim = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_no_cim.exit_code != 0, "resume MUST fail closed when clean_interval_map.parquet is missing!"

    # Restore -> resume succeeds
    cim_backup.to_parquet(cim_p, index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0
    assert load_canonical_bundle(deriv, verify_hashes=True) is not None

    # 2) Stripping clean_interval_map from bundle_lock.json MUST also fail load_canonical_bundle!
    lock_p = deriv / "bundle_lock.json"
    payload = json.loads(lock_p.read_text(encoding="utf-8"))
    del payload["recordings"][rid]["artifacts"]["clean_interval_map"]
    lock_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with pytest.raises(RuntimeError, match="clean_interval_map"):
        load_canonical_bundle(deriv, verify_hashes=True)


def test_r3_strict_raw_causality_with_10khz_decimation_and_notch_on(tmp_path: Path) -> None:
    """End-to-end 10 kHz -> 1 kHz decimation + notch_mode='on' MUST have 0.0 deg leakage from post-onset samples."""
    import yaml
    from ephysflow.config import load_config

    sf = 10000.0
    dur_s = 20.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    rng = np.random.default_rng(303)
    noise = rng.normal(0.0, 5.0, size=(n, 2))
    # Identical 6 Hz theta + strong 50 Hz line noise + white noise prior to t=10.0s
    base_sig = (
        30.0 * np.cos(2.0 * np.pi * 6.0 * t)[:, None]
        + 40.0 * np.sin(2.0 * np.pi * 50.0 * t)[:, None]
        + noise
    ).astype(np.float32)

    mut_sig = base_sig.copy()
    onset_frame = int(10.0 * sf)
    t_post = t[onset_frame:] - 10.0
    # Drastically alter LFP & 50 Hz mains AT AND AFTER t=10.0s while keeping normal amplifier thermal noise
    mut_sig[onset_frame:, :] = (
        30.0 * np.cos(2.0 * np.pi * 19.0 * t_post)[:, None]
        - 55.0 * np.sin(2.0 * np.pi * 50.0 * t_post)[:, None]
        + noise[onset_frame:, :]
    ).astype(np.float32)

    cfg = load_config()
    cfg["lfp"]["notch_mode"] = "on"
    cfg_path = tmp_path / "notch_on.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    runner = CliRunner()
    phases_out = []
    for tag, arr in (("A", base_sig), ("B", mut_sig)):
        rdir = tmp_path / f"raw_{tag}"
        rdir.mkdir()
        pdir = tmp_path / f"proj_{tag}"
        np.save(rdir / "R1.npy", arr)
        assert runner.invoke(app, ["init", "--raw-dir", str(rdir), "--out", str(pdir), "--fs", "10000"]).exit_code == 0
        _configure_valid_sheet(pdir, sorter_name="mock_threshold")
        sh = read_excel_workbook(pdir / "experiment_sheet.xlsx")
        sh["Events"] = pd.DataFrame([{"recording_id": "R1", "event_id": "e1", "event_name": "stim", "event_time_s": "10.0"}])
        write_excel_workbook(pdir / "experiment_sheet.xlsx", sh)
        r_pre = runner.invoke(app, ["precheck", str(pdir), "--config", str(cfg_path)])
        assert r_pre.exit_code == 0, r_pre.output
        ph = pd.read_parquet(pdir / "derivatives" / "recordings" / "R1" / "lfp" / "event_pre_onset_phases.parquet")
        phases_out.append(ph.sort_values("channel_id").reset_index(drop=True))

    ph_a, ph_b = phases_out
    assert ph_a["phase_deg"].notna().all()
    # Bit-for-bit identical pre-onset phase from raw 10 kHz input with notch_mode='on'!
    assert np.array_equal(ph_a["phase_rad"].to_numpy(float), ph_b["phase_rad"].to_numpy(float)), (
        f"Post-onset signal leaked into pre-onset phase: {ph_a['phase_deg'].tolist()} vs {ph_b['phase_deg'].tolist()}"
    )


# ===========================================================================
# Round-4 External Audit Regressions (Sorting Provenance, Auto-Notch Causality & Epoch Order)
# ===========================================================================
def test_r4_p1_replacing_raw_recording_blocks_resume_while_event_edits_reuse_sorting(tmp_path: Path) -> None:
    """Shifting raw recording by 160 ms and updating Excel MUST block `resume` until `upstream` re-runs,
    whereas editing ONLY Events reuses existing sorting cleanly."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    sf = 10000.0
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=sf, dur_s=20.0, n_channels=2, seed=81)

    orig_arr = np.load(raw_dir / "R1.npy")
    shift_frames = int(round(0.160 * sf))  # +160 ms shift
    shifted_arr = np.roll(orig_arr, shift_frames, axis=0)
    shifted_path = tmp_path / "R1_shifted_160ms.npy"
    np.save(shifted_path, shifted_arr)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    rid = str(recs["recording_id"].iloc[0])

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    assert (tpl["auto_tier"] != "empty_cohort").any()
    tpl["decision"] = "retain"
    tpl["reviewer"] = "DrProv"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    b1 = load_canonical_bundle(deriv, verify_hashes=True)
    first_uk = sorted(b1.unit_spike_trains(rid).keys())[0]
    t_first_old = float(b1.unit_spike_trains(rid)[first_uk][0])

    # 1) Updating ONLY Events annotations MUST still reuse sorting & manual review!
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Events"] = pd.DataFrame([{"recording_id": rid, "event_id": "e1", "event_name": "stim", "event_time_s": "10.0"}])
    write_excel_workbook(sheet_path, sheets)
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    r_reuse = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_reuse.exit_code == 0, f"Event-only edit should reuse sorting, got: {r_reuse.output}"

    # 2) Pointing Excel to the 160ms-shifted recording: precheck succeeds, resume MUST FAIL CLOSED!
    sheets = read_excel_workbook(sheet_path)
    sheets["Recordings"]["file_path"] = [str(shifted_path)]
    write_excel_workbook(sheet_path, sheets)
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    r_stale = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_stale.exit_code != 0, "resume MUST reject stale spike sorting after raw recording was replaced!"

    # 3) Re-running upstream + manual review locks the new shifted spike times (+0.160s)!
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    tpl2 = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl2["decision"] = "retain"
    tpl2["reviewer"] = "DrProv"
    tpl2.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0
    b2 = load_canonical_bundle(deriv, verify_hashes=True)
    t_first_new = float(b2.unit_spike_trains(rid)[first_uk][0])
    assert np.isclose(t_first_new - t_first_old, 0.160, atol=2e-3)


def test_r4_p1_auto_mains_notch_with_post_onset_50hz_only_does_not_alter_pre_onset_phase(tmp_path: Path) -> None:
    """With notch_mode='on' (auto detection), adding 50 Hz ONLY after t=5.0s MUST NOT change pre-onset phase at 5.0s!"""
    import yaml
    from ephysflow.config import load_config

    sf = 10000.0
    dur_s = 20.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    rng = np.random.default_rng(404)
    noise = rng.normal(0.0, 5.0, size=(n, 2))
    # NO 50 Hz anywhere prior to t=5.0s!
    sig_a = (30.0 * np.cos(2.0 * np.pi * 6.0 * t + 0.7)[:, None] + noise).astype(np.float32)
    sig_b = sig_a.copy()
    onset_frame = int(5.0 * sf)
    # Add strong 50 Hz ONLY at and after t=5.0s (causes whole-recording audit_line_noise to detect 50 Hz on B!)
    sig_b[onset_frame:, :] += (45.0 * np.sin(2.0 * np.pi * 50.0 * (t[onset_frame:] - 5.0))[:, None]).astype(np.float32)

    cfg = load_config()
    cfg["lfp"]["notch_mode"] = "on"
    cfg_path = tmp_path / "auto_notch.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    runner = CliRunner()
    phases_out = []
    for tag, arr in (("A", sig_a), ("B", sig_b)):
        rdir = tmp_path / f"raw_{tag}"
        rdir.mkdir()
        pdir = tmp_path / f"proj_{tag}"
        np.save(rdir / "R1.npy", arr)
        assert runner.invoke(app, ["init", "--raw-dir", str(rdir), "--out", str(pdir), "--fs", "10000"]).exit_code == 0
        _configure_valid_sheet(pdir, sorter_name="mock_threshold")
        sh = read_excel_workbook(pdir / "experiment_sheet.xlsx")
        sh["Events"] = pd.DataFrame([{"recording_id": "R1", "event_id": "e1", "event_name": "stim", "event_time_s": "5.0"}])
        write_excel_workbook(pdir / "experiment_sheet.xlsx", sh)
        r_pre = runner.invoke(app, ["precheck", str(pdir), "--config", str(cfg_path)])
        assert r_pre.exit_code == 0, r_pre.output
        ph = pd.read_parquet(pdir / "derivatives" / "recordings" / "R1" / "lfp" / "event_pre_onset_phases.parquet")
        phases_out.append(ph.sort_values("channel_id").reset_index(drop=True))

    ph_a, ph_b = phases_out
    assert ph_a["phase_deg"].notna().all()
    assert np.array_equal(ph_a["phase_rad"].to_numpy(float), ph_b["phase_rad"].to_numpy(float)), (
        f"Post-onset 50 Hz altered pre-onset phase via auto-notch selection: "
        f"{ph_a['phase_deg'].tolist()} vs {ph_b['phase_deg'].tolist()}"
    )


def test_r4_p1_reversed_epochs_row_order_and_explicit_phases_in_core_recipe(tmp_path: Path) -> None:
    """Reversing Excel Epochs row order MUST NOT swap baseline/treatment in core phase-pharmacology recipe."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    for i in range(2):
        _make_clean_spiking_npy(raw_dir / f"R{i + 1}.npy", sf=10000.0, dur_s=24.0, n_channels=2, seed=90 + i)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    # Intentionally put 'treatment' (12..24s) FIRST and 'baseline' (0..12s) SECOND!
    ep_rows = []
    for rid in recs["recording_id"].tolist():
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_treat", "phase": "treatment", "start_time": "12", "stop_time": "24"})
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_base", "phase": "baseline", "start_time": "0", "stop_time": "12"})
    sheets["Epochs"] = pd.DataFrame(ep_rows)
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrEpoch"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    r_ok = runner.invoke(
        app,
        ["analyze", str(proj_dir), "--recipe", "phase-pharmacology", "--vehicle-arm", "Control", "--treatment-arm", "Treatment"],
    )
    assert r_ok.exit_code == 0, r_ok.output
    did = pd.read_parquet(deriv / "recipes" / "phase-pharmacology" / "vehicle_did_statistics.parquet")
    assert did.loc[0, "pre_label"] == "baseline"
    assert did.loc[0, "post_label"] == "treatment"

    # Explicit inverted phases (--baseline-phase treatment --treatment-phase baseline) MUST fail closed!
    r_inv = runner.invoke(
        app,
        [
            "analyze", str(proj_dir), "--recipe", "phase-pharmacology",
            "--baseline-phase", "treatment", "--treatment-phase", "baseline",
        ],
    )
    assert r_inv.exit_code != 0, "Core recipe MUST reject inverted baseline/treatment chronological order!"


# ===========================================================================
# Round-5 External Audit Regressions (>64 MiB Hash, In-Place LFP, Tetrode Geom & Recipe Cleanup)
# ===========================================================================
def test_r5_p1_large_65mib_wbc_middle_modification_detected(tmp_path: Path) -> None:
    """Modifying 10,000 samples in the middle of a 65.6 MiB .npy MUST change input_fingerprint & stale_manifest_inputs."""
    from ephysflow.provenance import input_fingerprint, stale_manifest_inputs, write_run_manifest

    big_p = tmp_path / "big_wbc_65p6_mib.npy"
    # 17,200,000 float32 samples = 68,800,000 bytes (~65.61 MiB > 64 MiB)
    n_samples = 17_200_000
    arr = np.zeros((n_samples, 1), dtype=np.float32)
    np.save(big_p, arr)
    assert big_p.stat().st_size > 65 * 1024 * 1024

    fp1 = input_fingerprint(big_p)
    assert "sha256" in fp1
    mf_p = tmp_path / "sort_manifest.json"
    write_run_manifest(mf_p, command="sort", inputs=[big_p], config={})
    assert stale_manifest_inputs(mf_p) == []

    # Mutate ONLY 10,000 samples right in the middle (~32.8 MiB offset), leaving head/tail 1 MiB untouched!
    mm = np.load(big_p, mmap_mode="r+")
    mid = n_samples // 2
    mm[mid : mid + 10_000, 0] = 42.5
    mm.flush()
    del mm

    fp2 = input_fingerprint(big_p)
    assert fp2 != fp1, "65.6 MiB middle-of-file modification went undetected by input_fingerprint!"
    stale = stale_manifest_inputs(mf_p)
    assert len(stale) == 1 and stale[0]["status"] == "changed"


def test_r5_p1_in_place_separate_lfp_replacement_blocks_resume_until_precheck(tmp_path: Path) -> None:
    """Replacing an independent LFP file in-place (6 Hz -> 20 Hz) MUST block resume until precheck re-runs."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=16.0, n_channels=2, seed=501)

    lfp_n = int(16.0 * 1000.0)
    lfp_t = np.arange(lfp_n) / 1000.0
    rng = np.random.default_rng(502)
    noise = rng.normal(0.0, 0.5, size=(lfp_n, 2)).astype(np.float32)
    lfp_6hz = (80.0 * np.sin(2.0 * np.pi * 6.0 * lfp_t)[:, None] + noise).astype(np.float32)
    lfp_20hz = (80.0 * np.sin(2.0 * np.pi * 20.0 * lfp_t)[:, None] + noise).astype(np.float32)
    lfp_path = tmp_path / "R1_lfp.npy"
    np.save(lfp_path, lfp_6hz)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj_dir, sorter_name="mock_threshold", lfp_paths={"R1": lfp_path})

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    lay = RecordingLayout(deriv, "R1", sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
    tpl["reviewer"] = "DrLFP"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    b_old = load_canonical_bundle(deriv, verify_hashes=True)
    bp_old = b_old.lfp_band_power("R1")
    assert bp_old is not None
    theta_old = float(bp_old.loc[(bp_old["channel_id"] == "LFP01") & (bp_old["band"] == "theta_4_8"), "band_power_fraction"].iloc[0])
    assert theta_old > 0.95

    # Overwrite LFP file IN-PLACE at the exact same path with 20 Hz!
    np.save(lfp_path, lfp_20hz)

    # Direct `resume` without `precheck` MUST fail closed!
    r_stale = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_stale.exit_code != 0, "resume MUST reject stale LFP spectra when independent LFP file changed in-place!"

    # Re-running `precheck` updates LFP to 20 Hz while reusing intact WBC sorting!
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    r_ok = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_ok.exit_code == 0, r_ok.output
    b_new = load_canonical_bundle(deriv, verify_hashes=True)
    bp_new = b_new.lfp_band_power("R1")
    assert bp_new is not None
    theta_new = float(bp_new.loc[(bp_new["channel_id"] == "LFP01") & (bp_new["band"] == "theta_4_8"), "band_power_fraction"].iloc[0])
    assert theta_new < 0.02


def test_r5_p1_tetrode_adding_physical_geometry_blocks_resume_until_upstream(tmp_path: Path) -> None:
    """Adding physical coordinates to a tetrode project MUST invalidate computational-layout sorting."""
    pytest.importorskip("mountainsort5")
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=8.0, n_channels=4, seed=503)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(
        proj_dir,
        sorter_name="mountainsort5",
        electrode_type="tetrode",
        sorting_mode="tetrode",
        tetrode_groups="TT1=WB01,WB02,WB03,WB04",
    )
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0

    deriv = proj_dir / "derivatives"
    lay = RecordingLayout(deriv, "R1", sorting_mode="tetrode", sorter="mountainsort5")
    gprov1 = pd.read_csv(lay.sorting / "geometry_provenance.csv")
    assert (gprov1["geometry_source"] == "computational_nonphysical_tetrode_layout").all()

    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
    tpl["reviewer"] = "DrTTGeom"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    # Add physical coordinates for the 4 tetrode contacts in Geometry sheet!
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Geometry"] = pd.DataFrame(
        [
            {"channel_id": "WB01", "x_um": "0.0", "y_um": "0.0"},
            {"channel_id": "WB02", "x_um": "25.0", "y_um": "0.0"},
            {"channel_id": "WB03", "x_um": "0.0", "y_um": "25.0"},
            {"channel_id": "WB04", "x_um": "25.0", "y_um": "25.0"},
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    r_stale = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_stale.exit_code != 0, "resume MUST require re-sorting when tetrode physical coordinates are added!"

    # Re-run upstream -> adopts physical_channel_geometry -> review -> resume succeeds!
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    gprov2 = pd.read_csv(lay.sorting / "geometry_provenance.csv")
    assert (gprov2["geometry_source"] == "physical_channel_geometry").all()
    tpl2 = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl2["decision"] = np.where(tpl2["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
    tpl2["reviewer"] = "DrTTGeom"
    tpl2.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0


def test_r5_p1_core_phase_pharmacology_rerun_without_arms_purges_stale_did(tmp_path: Path) -> None:
    """Re-running `ephys analyze --recipe phase-pharmacology` without arm flags MUST remove old vehicle_did_statistics."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    for i in range(2):
        _make_clean_spiking_npy(raw_dir / f"R{i + 1}.npy", sf=10000.0, dur_s=20.0, n_channels=2, seed=510 + i)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Epochs"] = pd.DataFrame(
        [
            {"recording_id": rid, "epoch_id": "ep1", "phase": "baseline", "start_time": "0", "stop_time": "10"}
            for rid in recs["recording_id"]
        ]
        + [
            {"recording_id": rid, "epoch_id": "ep2", "phase": "treatment", "start_time": "10", "stop_time": "20"}
            for rid in recs["recording_id"]
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrDidClean"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    rec_out = deriv / "recipes" / "phase-pharmacology"
    assert runner.invoke(
        app,
        ["analyze", str(proj_dir), "--recipe", "phase-pharmacology", "--vehicle-arm", "Control", "--treatment-arm", "Treatment"],
    ).exit_code == 0
    assert (rec_out / "vehicle_did_statistics.parquet").is_file()
    assert (rec_out / "vehicle_did_statistics.csv").is_file()

    # Re-run WITHOUT --vehicle-arm / --treatment-arm -> stale DiD tables MUST be purged!
    assert runner.invoke(app, ["analyze", str(proj_dir), "--recipe", "phase-pharmacology"]).exit_code == 0
    assert not (rec_out / "vehicle_did_statistics.parquet").exists()
    assert not (rec_out / "vehicle_did_statistics.csv").exists()


# ===========================================================================
# Round-6 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r6_p1_legacy_precheck_manifest_without_source_bindings_blocks_resume_on_lfp_swap(tmp_path: Path) -> None:
    """Upgrading a legacy qc_precheck_manifest.json (lacking recording_source_bindings / raw fingerprints)
    MUST require re-running `ephys precheck` before `ephys resume` so swapped independent LFP is never locked."""
    import json

    raw_dir = tmp_path / "raw"
    lfp_dir = tmp_path / "lfp"
    raw_dir.mkdir()
    lfp_dir.mkdir()
    proj_dir = tmp_path / "study"

    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=20.0, n_channels=2, seed=601)
    sf_lfp = 1000.0
    t_lfp = np.arange(int(20.0 * sf_lfp)) / sf_lfp
    rng = np.random.default_rng(602)
    lfp_path = lfp_dir / "R1_lfp.npy"
    lfp_6hz = (120.0 * np.sin(2.0 * np.pi * 6.0 * t_lfp)[:, None] + rng.normal(0.0, 0.2, size=(t_lfp.size, 2))).astype(np.float32)
    lfp_20hz = (120.0 * np.sin(2.0 * np.pi * 20.0 * t_lfp)[:, None] + rng.normal(0.0, 0.2, size=(t_lfp.size, 2))).astype(np.float32)
    np.save(lfp_path, lfp_6hz)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj_dir, sorter_name="mock_threshold", lfp_paths={"R1": lfp_path})
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0

    deriv = proj_dir / "derivatives"
    lay = RecordingLayout(deriv, "R1", sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl["decision"] = "retain"
    tpl["reviewer"] = "DrLegacyLFP"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    # Downgrade qc_precheck_manifest.json to the older pre-Round-5 schema (metadata-only inputs, no recording_source_bindings)
    pre_mf_path = deriv / "qc_precheck_manifest.json"
    pre_mf = json.loads(pre_mf_path.read_text(encoding="utf-8"))
    meta_only = [p for p in pre_mf["inputs"] if "/metadata/" in p.replace("\\", "/")]
    pre_mf["inputs"] = meta_only
    pre_mf["input_fingerprints"] = {k: v for k, v in pre_mf["input_fingerprints"].items() if k in set(meta_only)}
    pre_mf.get("extra", {}).pop("recording_source_bindings", None)
    pre_mf_path.write_text(json.dumps(pre_mf, indent=2), encoding="utf-8")

    # Replace independent LFP in-place from 6 Hz -> 20 Hz, then run upstream -> resume WITHOUT precheck
    np.save(lfp_path, lfp_20hz)
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    tpl2 = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl2["decision"] = "retain"
    tpl2["reviewer"] = "DrLegacyLFP"
    tpl2.to_csv(lay.review / "curation_overrides.csv", index=False)

    r_legacy_resume = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_legacy_resume.exit_code != 0, "resume MUST require precheck when legacy manifest lacks raw source fingerprints!"

    # After running `ephys precheck`, `resume` succeeds and locks the updated 20 Hz LFP (< 0.1% theta)!
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0
    b_updated = load_canonical_bundle(deriv, verify_hashes=True)
    bp_updated = b_updated.lfp_band_power("R1")
    assert bp_updated is not None
    theta_frac = float(
        bp_updated.loc[(bp_updated["channel_id"] == "LFP01") & (bp_updated["band"] == "theta_4_8"), "band_power_fraction"].iloc[0]
    )
    assert theta_frac < 0.005


def test_r6_p2_legacy_phase_pharmacology_manifest_without_produced_files_purges_stale_did(tmp_path: Path) -> None:
    """Upgrading a legacy recipe run_manifest.json lacking `produced_files` MUST purge stale DiD tables
    when re-run without Vehicle/Drug arms, while preserving user-authored manual_notes.csv."""
    import json

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    for i in range(2):
        _make_clean_spiking_npy(raw_dir / f"R{i + 1}.npy", sf=10000.0, dur_s=20.0, n_channels=2, seed=610 + i)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Epochs"] = pd.DataFrame(
        [
            {"recording_id": rid, "epoch_id": "ep1", "phase": "baseline", "start_time": "0", "stop_time": "10"}
            for rid in recs["recording_id"]
        ]
        + [
            {"recording_id": rid, "epoch_id": "ep2", "phase": "treatment", "start_time": "10", "stop_time": "20"}
            for rid in recs["recording_id"]
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrLegacyDid"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    rec_out = deriv / "recipes" / "phase-pharmacology"
    assert runner.invoke(
        app,
        ["analyze", str(proj_dir), "--recipe", "phase-pharmacology", "--vehicle-arm", "Control", "--treatment-arm", "Treatment"],
    ).exit_code == 0
    assert (rec_out / "vehicle_did_statistics.parquet").is_file()
    assert (rec_out / "vehicle_did_statistics.csv").is_file()

    # Downgrade run_manifest.json to legacy schema (no produced_files / output_fingerprints) + add manual_notes.csv
    notes_p = rec_out / "manual_notes.csv"
    notes_p.write_text("note_id,comment\n1,keep this user file\n", encoding="utf-8")
    mf_path = rec_out / "run_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["extra"].pop("produced_files", None)
    mf["extra"].pop("output_fingerprints", None)
    mf_path.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    # Re-run without Vehicle/Treatment arms -> stale DiD files MUST be cleaned up, manual_notes.csv preserved!
    assert runner.invoke(app, ["analyze", str(proj_dir), "--recipe", "phase-pharmacology"]).exit_code == 0
    new_mf = json.loads(mf_path.read_text(encoding="utf-8"))
    assert new_mf["extra"]["has_vehicle_did"] is False
    assert not (rec_out / "vehicle_did_statistics.parquet").exists()
    assert not (rec_out / "vehicle_did_statistics.csv").exists()
    assert notes_p.is_file() and "keep this user file" in notes_p.read_text(encoding="utf-8")


def test_r6_p2_report_marks_stale_recipes_pending_rerun_after_bundle_relock(tmp_path: Path) -> None:
    """After updating event times (8, 18s -> 9, 19s) and re-locking bundle_lock.json, `ephys report`
    MUST NOT list stale `repeated-stim` as completed and MUST flag it as pending re-run."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    for i in range(2):
        _make_clean_spiking_npy(raw_dir / f"R{i + 1}.npy", sf=10000.0, dur_s=25.0, n_channels=2, seed=620 + i)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{idx + 1}", "event_name": "stim", "event_time_s": t_s}
            for rid in recs["recording_id"]
            for idx, t_s in enumerate(("8", "18"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrReportFresh"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    stim_flags = [
        "--event-name", "stim",
        "--pre-sec", "3", "--post-sec", "3",
        "--baseline-start-sec", "-3", "--baseline-stop-sec", "0",
        "--response-start-sec", "0", "--response-stop-sec", "3",
    ]
    assert runner.invoke(app, ["analyze", str(proj_dir), "--recipe", "repeated-stim", *stim_flags]).exit_code == 0
    assert runner.invoke(app, ["report", str(proj_dir)]).exit_code == 0
    md1 = (deriv / "methods_draft.md").read_text(encoding="utf-8")
    assert "Completed standard downstream recipes: repeated-stim." in md1

    assert "data:image/png;base64," in (deriv / "summary_report.html").read_text()
    for ext in ("png", "svg", "pdf", "csv"):
        assert (deriv / "report_figures" / f"presentations.{ext}").stat().st_size > 50

    # Change stimulus times from 8, 18 s -> 9, 19 s and re-lock (precheck -> resume) WITHOUT re-running repeated-stim!
    sheets2 = read_excel_workbook(sheet_path)
    sheets2["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{idx + 1}", "event_name": "stim", "event_time_s": t_s}
            for rid in recs["recording_id"]
            for idx, t_s in enumerate(("9", "19"))
        ]
    )
    write_excel_workbook(sheet_path, sheets2)
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    assert runner.invoke(app, ["report", str(proj_dir)]).exit_code == 0
    md2 = (deriv / "methods_draft.md").read_text(encoding="utf-8")
    html2 = (deriv / "summary_report.html").read_text(encoding="utf-8")
    assert "Completed standard downstream recipes: none yet." in md2
    assert "Outdated recipes pending re-run against current bundle_lock.json: repeated-stim." in md2
    assert '<div class="k">Completed Recipes</div><div class="v">0</div>' in html2
    assert "report_figures/presentations." not in html2
    assert not list((deriv / "report_figures").glob("presentations.*"))
    assert "PENDING RE-RUN" in html2

    # Once repeated-stim is re-run against the new bundle_lock.json, report lists it as completed again!
    assert runner.invoke(app, ["analyze", str(proj_dir), "--recipe", "repeated-stim", *stim_flags]).exit_code == 0
    assert runner.invoke(app, ["report", str(proj_dir)]).exit_code == 0
    md3 = (deriv / "methods_draft.md").read_text(encoding="utf-8")
    assert "Completed standard downstream recipes: repeated-stim." in md3
    assert "Outdated recipes pending re-run" not in md3


# ===========================================================================
# Round-7 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r7_p1_misspelled_event_name_fails_without_overwriting_valid_recipe_results(tmp_path: Path) -> None:
    """Running `repeated-stim` (or `evoked-psth`) with a misspelled --event-name `stmi` MUST fail closed
    before writing, preserving the previous valid 24-row `stim` tables and run_manifest.json."""
    from ephysflow.provenance import full_sha256

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    for i in range(6):
        _make_clean_spiking_npy(raw_dir / f"R{i + 1}.npy", sf=10000.0, dur_s=25.0, n_channels=2, seed=710 + i)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{idx + 1}", "event_name": "stim", "event_time_s": t_s}
            for rid in recs["recording_id"]
            for idx, t_s in enumerate(("8", "18"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrTypoGuard"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    win_flags = [
        "--pre-sec", "3", "--post-sec", "3",
        "--baseline-start-sec", "-3", "--baseline-stop-sec", "0",
        "--response-start-sec", "0", "--response-stop-sec", "3",
    ]
    assert runner.invoke(
        app, ["analyze", str(proj_dir), "--recipe", "repeated-stim", "--event-name", "stim", *win_flags]
    ).exit_code == 0

    rec_dir = deriv / "recipes" / "repeated-stim"
    trials_pq = rec_dir / "unit_repeated_trials.parquet"
    mf_path = rec_dir / "run_manifest.json"
    assert len(pd.read_parquet(trials_pq)) == 24
    before_trials_sha = full_sha256(trials_pq)
    before_mf_sha = full_sha256(mf_path)

    # Misspelled --event-name stmi MUST fail and MUST NOT overwrite existing 24-row results!
    r_typo = runner.invoke(
        app, ["analyze", str(proj_dir), "--recipe", "repeated-stim", "--event-name", "stmi", *win_flags]
    )
    assert r_typo.exit_code != 0
    assert len(pd.read_parquet(trials_pq)) == 24
    assert full_sha256(trials_pq) == before_trials_sha
    assert full_sha256(mf_path) == before_mf_sha

    # evoked-psth with misspelled --event-name stmi MUST likewise fail!
    r_typo_psth = runner.invoke(
        app, ["analyze", str(proj_dir), "--recipe", "evoked-psth", "--event-name", "stmi", *win_flags]
    )
    assert r_typo_psth.exit_code != 0


def test_r7_p1_after_precheck_before_resume_status_and_report_flag_pending_relock(tmp_path: Path) -> None:
    """After modifying events and running `ephys precheck` (BEFORE `ephys resume`), `load_canonical_bundle`
    fails on `events.csv` SHA-256 mismatch; `status` MUST return `bundle_locked=false` (`pending_relock`)
    and `report` MUST NOT list old recipes as completed."""
    import json

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    for i in range(2):
        _make_clean_spiking_npy(raw_dir / f"R{i + 1}.npy", sf=10000.0, dur_s=25.0, n_channels=2, seed=720 + i)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{idx + 1}", "event_name": "stim", "event_time_s": t_s}
            for rid in recs["recording_id"]
            for idx, t_s in enumerate(("8", "18"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrPendingRelock"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    stim_flags = [
        "--event-name", "stim",
        "--pre-sec", "3", "--post-sec", "3",
        "--baseline-start-sec", "-3", "--baseline-stop-sec", "0",
        "--response-start-sec", "0", "--response-stop-sec", "3",
    ]
    assert runner.invoke(app, ["analyze", str(proj_dir), "--recipe", "repeated-stim", *stim_flags]).exit_code == 0

    st1 = json.loads(runner.invoke(app, ["status", str(proj_dir), "--json"]).output)
    assert st1["bundle_locked"] is True
    assert st1["bundle_status"] == "locked"

    # Change event times 8, 18 -> 9, 19 and run ONLY `precheck` (WITHOUT `resume`)!
    sheets2 = read_excel_workbook(sheet_path)
    sheets2["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{idx + 1}", "event_name": "stim", "event_time_s": t_s}
            for rid in recs["recording_id"]
            for idx, t_s in enumerate(("9", "19"))
        ]
    )
    write_excel_workbook(sheet_path, sheets2)
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_canonical_bundle(deriv, verify_hashes=True)

    # `ephys status --json` MUST report bundle_locked=False, bundle_status="pending_relock"!
    r_st2 = runner.invoke(app, ["status", str(proj_dir), "--json"])
    assert r_st2.exit_code == 0
    st2 = json.loads(r_st2.output)
    assert st2["bundle_locked"] is False
    assert st2["bundle_status"] == "pending_relock"
    assert all(r["bundle_locked"] is False for r in st2["recordings"])

    # `ephys report` MUST NOT report repeated-stim as completed and MUST flag PENDING RE-LOCK!
    assert runner.invoke(app, ["report", str(proj_dir)]).exit_code == 0
    md_mid = (deriv / "methods_draft.md").read_text(encoding="utf-8")
    html_mid = (deriv / "summary_report.html").read_text(encoding="utf-8")
    assert "Completed standard downstream recipes: none yet." in md_mid
    assert "Bundle status: PENDING RE-LOCK" in md_mid
    assert "Outdated recipes pending re-run against current bundle_lock.json: repeated-stim." in md_mid
    assert "PENDING RE-LOCK" in html_mid
    assert '<div class="k">Completed Recipes</div><div class="v">0</div>' in html_mid


# ===========================================================================
# Round-8 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r8_p1_interaction_omnibus_gates_unidentifiable_missing_group_level_and_underpowered_cells() -> None:
    """When Control (n=4) only observes trial_01 (1 Hz) and Drug (n=4) observes trial_01 (1 Hz) & trial_02 (5 Hz),
    Group x Trial interaction is unidentifiable and MUST return p_value=NaN / not_estimable (NEVER p=0.02857, tested)."""
    recs8 = pd.DataFrame(
        [
            {"recording_id": f"RC{i}", "animal_id": f"C{i}", "group": "Control"}
            for i in range(1, 5)
        ]
        + [
            {"recording_id": f"RD{i}", "animal_id": f"D{i}", "group": "Drug"}
            for i in range(1, 5)
        ]
    )
    rows = [
        {"inference_unit_id": f"C{i}", "group": "Control", "analysis_label": "trial_01", "val": 1.0}
        for i in range(1, 5)
    ] + [
        {"inference_unit_id": f"D{i}", "group": "Drug", "analysis_label": "trial_01", "val": 1.0}
        for i in range(1, 5)
    ] + [
        {"inference_unit_id": f"D{i}", "group": "Drug", "analysis_label": "trial_02", "val": 5.0}
        for i in range(1, 5)
    ]
    eng = SubjectInferenceEngine(recs8, experimental_design="independent", minimum_n_for_test=6)
    res = eng.repeated_factor_omnibus(pd.DataFrame(rows), value_column="val")
    assert pd.isna(res.loc[0, "p_value"]), f"Unidentifiable interaction emitted finite p_value: {res.to_dict(orient='records')}"
    assert pd.isna(res.loc[0, "statistic"])
    assert str(res.loc[0, "test_status"]).startswith("not_estimable")

    # Partial-group underpowered variant: only 1 of 4 Control animals observed trial_02 -> MUST gate as underpowered!
    rows_partial = rows + [{"inference_unit_id": "C1", "group": "Control", "analysis_label": "trial_02", "val": 1.2}]
    res_partial = eng.repeated_factor_omnibus(pd.DataFrame(rows_partial), value_column="val")
    assert pd.isna(res_partial.loc[0, "p_value"])
    assert str(res_partial.loc[0, "test_status"]).startswith("descriptive_underpowered")

    # GEE range (N=12: 6 Control + 6 Drug) missing Control trial_02 -> MUST likewise gate as not_estimable!
    recs12 = pd.DataFrame(
        [{"recording_id": f"RC{i}", "animal_id": f"C{i}", "group": "Control"} for i in range(1, 7)]
        + [{"recording_id": f"RD{i}", "animal_id": f"D{i}", "group": "Drug"} for i in range(1, 7)]
    )
    rows12 = (
        [{"inference_unit_id": f"C{i}", "group": "Control", "analysis_label": "trial_01", "val": 1.0 + 0.01 * i} for i in range(1, 7)]
        + [{"inference_unit_id": f"D{i}", "group": "Drug", "analysis_label": "trial_01", "val": 1.0 + 0.01 * i} for i in range(1, 7)]
        + [{"inference_unit_id": f"D{i}", "group": "Drug", "analysis_label": "trial_02", "val": 5.0 + 0.01 * i} for i in range(1, 7)]
    )
    eng12 = SubjectInferenceEngine(recs12, experimental_design="independent", minimum_n_for_test=6)
    res12 = eng12.repeated_factor_omnibus(pd.DataFrame(rows12), value_column="val")
    assert pd.isna(res12.loc[0, "p_value"])
    assert str(res12.loc[0, "test_status"]).startswith("not_estimable")


def test_r8_p1_relocking_bundle_mid_recipe_aborts_commit_and_never_stamps_new_bundle_hash_on_old_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If another process updates Events (8, 18 s -> 9, 19 s) and runs `precheck -> resume` AFTER a recipe
    loaded the 8, 18 s bundle and computed tables, the recipe MUST abort commit instead of stamping the new
    9, 19 s bundle_lock.json SHA-256 onto 8, 18 s tables."""
    import ephysflow.recipes.standard_recipes as sr_mod

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    for i in range(2):
        _make_clean_spiking_npy(raw_dir / f"R{i + 1}.npy", sf=10000.0, dur_s=25.0, n_channels=2, seed=810 + i)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{idx + 1}", "event_name": "stim", "event_time_s": t_s}
            for rid in recs["recording_id"]
            for idx, t_s in enumerate(("8", "18"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrMidRelock"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    real_write_mf = sr_mod.write_run_manifest
    relocked_once = False

    def _relock_before_manifest_write(*args, **kwargs):
        nonlocal relocked_once
        if not relocked_once:
            relocked_once = True
            sh_new = read_excel_workbook(sheet_path)
            sh_new["Events"] = pd.DataFrame(
                [
                    {"recording_id": rid, "event_id": f"{rid}_e{idx + 1}", "event_name": "stim", "event_time_s": t_s}
                    for rid in recs["recording_id"]
                    for idx, t_s in enumerate(("9", "19"))
                ]
            )
            write_excel_workbook(sheet_path, sh_new)
            assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
            assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0
        return real_write_mf(*args, **kwargs)

    monkeypatch.setattr(sr_mod, "write_run_manifest", _relock_before_manifest_write)
    with pytest.raises(RuntimeError, match="while analysis was running"):
        sr_mod.run_standard_recipe(
            deriv,
            "repeated-stim",
            event_name="stim",
            pre_s=3.0,
            post_s=3.0,
            baseline_start_s=-3.0,
            baseline_stop_s=0.0,
            response_start_s=0.0,
            response_stop_s=3.0,
        )
    monkeypatch.undo()

    # Stale 8, 18 s tables were NOT published, and `ephys report` does NOT list repeated-stim as completed!
    assert not (deriv / "recipes" / "repeated-stim").exists()
    assert runner.invoke(app, ["report", str(proj_dir)]).exit_code == 0
    md = (deriv / "methods_draft.md").read_text(encoding="utf-8")
    assert "Completed standard downstream recipes: none yet." in md


def test_r8_p1_disjoint_baseline_and_response_windows_do_not_falsely_overlap_across_gap(tmp_path: Path) -> None:
    """Events at 8, 18 s with baseline=[-7, -6]s and response=[5, 6]s use segments [1,2], [13,14], [11,12], [23,24]s,
    which are pairwise disjoint. `audit_event_overlaps` MUST report 0 conflicts and retain all 24 rows."""
    from ephysflow.downstream.events import EventEpochEngine

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"
    for i in range(6):
        _make_clean_spiking_npy(raw_dir / f"R{i + 1}.npy", sf=10000.0, dur_s=30.0, n_channels=2, seed=820 + i)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{idx + 1}", "event_name": "stim", "event_time_s": t_s}
            for rid in recs["recording_id"]
            for idx, t_s in enumerate(("8", "18"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrDisjointWin"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    r_an = runner.invoke(
        app,
        [
            "analyze", str(proj_dir), "--recipe", "repeated-stim",
            "--event-name", "stim",
            "--pre-sec", "7", "--post-sec", "6",
            "--baseline-start-sec", "-7", "--baseline-stop-sec", "-6",
            "--response-start-sec", "5", "--response-stop-sec", "6",
        ],
    )
    assert r_an.exit_code == 0, r_an.output
    trials_df = pd.read_parquet(deriv / "recipes" / "repeated-stim" / "unit_repeated_trials.parquet")
    assert len(trials_df) == 24

    # Conversely, if event 2 is at 19.5 s (so B2=[12.5, 13.5] actually intersects R1=[13.0, 14.0] by 0.5 s), it IS detected!
    clk = ExposureClock("R1", 30.0)
    ev_true_ov = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "e1", "event_name": "stim", "event_time_s": 8.0},
            {"recording_id": "R1", "event_id": "e2", "event_name": "stim", "event_time_s": 19.5},
        ]
    )
    ret_ov, qc_ov = EventEpochEngine(clk, overlap_policy="exclude").audit_event_overlaps(
        ev_true_ov, event_name="stim", baseline_start_s=-7.0, baseline_stop_s=-6.0, response_start_s=5.0, response_stop_s=6.0
    )
    assert ret_ov.empty
    assert len(qc_ov) == 1 and np.isclose(float(qc_ov.loc[0, "overlap_s"]), 0.5)


# ===========================================================================
# Round-9 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r9_p1_partial_missingness_in_one_group_never_creates_fake_interaction_p000999(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two groups of 12 animals across 3 trials with identical group means (1.2, 2.2, 30.2 Hz):
    removing trial_03 from 9 of 12 Control animals (keeping all group means at 1.2, 2.2, 30.2 Hz)
    MUST yield p_value = 1.0 (statistic = 0.0), NEVER fake p = 0.000999 from missingness-skewed row centering,
    both with optional statsmodels available and in the no-statsmodels permutation branch!"""
    import sys

    recs24 = pd.DataFrame(
        [{"recording_id": f"RC{i}", "animal_id": f"C{i:02d}", "group": "Control"} for i in range(1, 13)]
        + [{"recording_id": f"RD{i}", "animal_id": f"D{i:02d}", "group": "Drug"} for i in range(1, 13)]
    )
    means = {"trial_01": 1.2, "trial_02": 2.2, "trial_03": 30.2}
    # Give animals distinct baseline offsets AND non-zero within-animal trial variance canceling to 0 within
    # C01..C03, C04..C12, and D01..D12 so all 3 group means = 1.2, 2.2, 30.2 in both complete & partial data!
    c_offsets_3 = [-0.2, 0.0, 0.2]
    c_offsets_9 = [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4]
    d_offsets_12 = [-0.55, -0.45, -0.35, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55]
    # Zero-sum within-subgroup trial jitter so SS_within > 0 while true Group x Trial interaction == 0.0
    c_jit_3 = {"trial_01": [0.0, 0.0, 0.0], "trial_02": [-0.15, 0.0, 0.15], "trial_03": [0.25, 0.0, -0.25]}
    c_jit_9 = {
        "trial_01": [0.0] * 9,
        "trial_02": [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20],
        "trial_03": [0.20, 0.15, 0.10, 0.05, 0.0, -0.05, -0.10, -0.15, -0.20],
    }
    d_jit_12 = {
        "trial_01": [0.0] * 12,
        "trial_02": [-0.22, -0.18, -0.14, -0.10, -0.06, -0.02, 0.02, 0.06, 0.10, 0.14, 0.18, 0.22],
        "trial_03": [0.22, 0.18, 0.14, 0.10, 0.06, 0.02, -0.02, -0.06, -0.10, -0.14, -0.18, -0.22],
    }

    complete_rows: list[dict[str, object]] = []
    noiseless_rows: list[dict[str, object]] = []
    for idx in range(12):
        off_c = c_offsets_3[idx] if idx < 3 else c_offsets_9[idx - 3]
        off_d = d_offsets_12[idx]
        for tr_name, base_v in means.items():
            jc = c_jit_3[tr_name][idx] if idx < 3 else c_jit_9[tr_name][idx - 3]
            jd = d_jit_12[tr_name][idx]
            complete_rows.append({"inference_unit_id": f"C{idx + 1:02d}", "group": "Control", "analysis_label": tr_name, "val": base_v + off_c + jc})
            complete_rows.append({"inference_unit_id": f"D{idx + 1:02d}", "group": "Drug", "analysis_label": tr_name, "val": base_v + off_d + jd})
            noiseless_rows.append({"inference_unit_id": f"C{idx + 1:02d}", "group": "Control", "analysis_label": tr_name, "val": base_v + off_c})
            noiseless_rows.append({"inference_unit_id": f"D{idx + 1:02d}", "group": "Drug", "analysis_label": tr_name, "val": base_v + off_d})

    eng = SubjectInferenceEngine(recs24, experimental_design="independent", minimum_n_for_test=6, random_seed=1729)
    full_df = pd.DataFrame(complete_rows)
    noiseless_df = pd.DataFrame(noiseless_rows)

    # 1. Verify noiseless complete panel skips singular 0/0 GEE and yields exact statistic=0.0, p_value=1.0
    res_noiseless = eng.repeated_factor_omnibus(noiseless_df, value_column="val", n_permutations=1000)
    assert res_noiseless.loc[0, "test_status"] == "tested"
    assert np.isclose(float(res_noiseless.loc[0, "statistic"]), 0.0, atol=1e-12)
    assert np.isclose(float(res_noiseless.loc[0, "p_value"]), 1.0, atol=1e-12)

    # 2. Verify realistic noisy complete panel & partial-missingness panel with statsmodels enabled
    res_full_gee = eng.repeated_factor_omnibus(full_df, value_column="val", n_permutations=1000)
    assert res_full_gee.loc[0, "test_status"] == "tested"
    assert np.isclose(float(res_full_gee.loc[0, "statistic"]), 0.0, atol=1e-9)
    assert np.isclose(float(res_full_gee.loc[0, "p_value"]), 1.0, atol=1e-9)

    drop_c_ids = {f"C{i:02d}" for i in range(4, 13)}
    partial_df = full_df.loc[~((full_df["inference_unit_id"].isin(drop_c_ids)) & (full_df["analysis_label"] == "trial_03"))].copy()
    for grp_nm in ("Control", "Drug"):
        for tr_nm, exp_m in means.items():
            obs_m = float(partial_df.loc[(partial_df["group"] == grp_nm) & (partial_df["analysis_label"] == tr_nm), "val"].mean())
            assert np.isclose(obs_m, exp_m, atol=1e-12)

    # 3. Explicitly force the no-statsmodels permutation branch (exact branch cited by auditor)
    monkeypatch.setitem(sys.modules, "statsmodels.formula.api", None)
    res_full_perm = eng.repeated_factor_omnibus(full_df, value_column="val", n_permutations=1000)
    assert res_full_perm.loc[0, "test_status"] == "tested"
    assert "permutation" in str(res_full_perm.loc[0, "primary_test"])
    assert np.isclose(float(res_full_perm.loc[0, "statistic"]), 0.0, atol=1e-12)
    assert np.isclose(float(res_full_perm.loc[0, "p_value"]), 1.0, atol=1e-12)

    res_partial = eng.repeated_factor_omnibus(partial_df, value_column="val", n_permutations=1000)
    assert res_partial.loc[0, "test_status"] == "tested"
    assert "permutation" in str(res_partial.loc[0, "primary_test"])
    assert np.isclose(float(res_partial.loc[0, "statistic"]), 0.0, atol=1e-12)
    assert np.isclose(float(res_partial.loc[0, "p_value"]), 1.0, atol=1e-12), (
        f"Partial missingness induced fake interaction: {res_partial.to_dict(orient='records')}"
    )

    # 4. True interaction under the exact same 9-animal missingness pattern MUST still be detected (p < 0.01)!
    true_inter_df = partial_df.copy()
    true_inter_df.loc[(true_inter_df["group"] == "Drug") & (true_inter_df["analysis_label"] == "trial_02"), "val"] += 6.0
    true_inter_df.loc[(true_inter_df["group"] == "Drug") & (true_inter_df["analysis_label"] == "trial_03"), "val"] += 15.0
    res_true = eng.repeated_factor_omnibus(true_inter_df, value_column="val", n_permutations=1000)
    assert res_true.loc[0, "test_status"] == "tested"
    assert float(res_true.loc[0, "p_value"]) < 0.01


def test_r9_p1_evoked_psth_covers_full_requested_post_s_tail_bin_and_captures_trailing_spikes(tmp_path: Path) -> None:
    """With pre_s=0.25, post_s=0.35, and default bin_s=0.25, `evoked-psth` MUST extend the final PSTH bin
    to +0.35 s ([0.25, 0.35) s, dividing by actual 0.10 s valid exposure) so 12 spikes in the last 100 ms
    are preserved in `unit_psth_curves` rather than dropped at +0.25 s."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study_psth_tail"

    sf = 10000.0
    dur_s = 25.0
    n = int(dur_s * sf)
    t_wf = np.linspace(-0.4, 0.8, 13)
    wf = (-155.0 * np.exp(-0.5 * (t_wf / 0.13) ** 2) + 46.0 * np.exp(-0.5 * ((t_wf - 0.32) / 0.17) ** 2)).astype(np.float32)

    # 6 single-contact recordings x 2 events (at 8.0s, 18.0s); place 1 response spike per event strictly at t0 + 0.30s
    # (inside the trailing [0.25, 0.35)s 100ms segment -> 6 * 2 = 12 trailing response spikes total!)
    # Also place ~48 outside-window background spikes (>= 20 min_spikes SUA gate, strictly outside [7.4, 8.7] and [17.4, 18.7]).
    bg_spikes = [
        float(t)
        for t in np.arange(0.5, 24.5, 0.45)
        if not (7.4 <= float(t) <= 8.7 or 17.4 <= float(t) <= 18.7)
    ]
    for idx in range(6):
        rng = np.random.default_rng(910 + idx)
        sig = rng.normal(0.0, 3.0, size=(n, 1)).astype(np.float32)
        for st in [*bg_spikes, 8.30, 18.30]:
            k = int(round(st * sf))
            sig[k : k + len(wf), 0] += wf
        np.save(raw_dir / f"R{idx + 1}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold", electrode_type="single", sorting_mode="per_channel")
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{ti}", "event_name": "stim", "event_time_s": ts}
            for rid in recs["recording_id"]
            for ti, ts in ((1, "8.0"), (2, "18.0"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrPsthTail"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    r_an = runner.invoke(
        app,
        [
            "analyze", str(proj_dir), "--recipe", "evoked-psth",
            "--event-name", "stim",
            "--pre-sec", "0.25", "--post-sec", "0.35",
            "--baseline-start-sec", "-0.25", "--baseline-stop-sec", "0.0",
            "--response-start-sec", "0.0", "--response-stop-sec", "0.35",
        ],
    )
    assert r_an.exit_code == 0, r_an.output

    psth_dir = deriv / "recipes" / "evoked-psth"
    trials_df = pd.read_parquet(psth_dir / "unit_event_trials.parquet")
    psth_df = pd.read_parquet(psth_dir / "unit_psth_curves.parquet")

    assert int(trials_df["response_n_spikes"].sum()) == 12
    # Verify bins cover [-0.25, 0.0], [0.0, 0.25], and the trailing [0.25, 0.35] 100 ms segment!
    assert np.isclose(float(psth_df["bin_start_s"].min()), -0.25)
    assert np.isclose(float(psth_df["bin_stop_s"].max()), 0.35)
    tail_bins = psth_df.loc[np.isclose(psth_df["bin_start_s"], 0.25) & np.isclose(psth_df["bin_stop_s"], 0.35)]
    assert len(tail_bins) == 6
    # 1 spike in a 0.10 s clean bin on every trial -> exact 10.0 Hz across all 6 units!
    assert np.allclose(tail_bins["mean_rate_hz"].to_numpy(float), 10.0, atol=1e-3)
    # Reconstructed total response spikes across post-onset PSTH bins == 12.0 spikes!
    post_bins = psth_df.loc[psth_df["bin_start_s"] >= -1e-9]
    reconstructed_spikes = float((post_bins["mean_rate_hz"] * post_bins["bin_width_s"] * post_bins["n_trials_valid"]).sum())
    assert np.isclose(reconstructed_spikes, 12.0, atol=1e-3)


# ===========================================================================
# Round-10 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r10_p1_rank_deficient_gee_constraint_covariance_falls_back_to_exact_924_permutation() -> None:
    """Two groups of 6 animals across 3 trials where every Control animal increases by +0.24 Hz from first to last
    trial and every Drug animal increases by +5.24 Hz (while trial_02 has non-zero within-group animal variance
    with zero interaction): GEE's 2x2 interaction constraint covariance has rank 1 (< 2), which previously caused
    GEE Wald pseudo-inverse to drop the deterministic +5.0 Hz contrast and emit p ~ 1.0.
    `repeated_factor_omnibus` MUST detect rank deficiency and fall back to exact C(12,6)=924 animal permutation
    yielding p = 2 / 924 = 0.0021645!"""
    recs12 = pd.DataFrame(
        [{"recording_id": f"RC{i}", "animal_id": f"C{i:02d}", "group": "Control"} for i in range(1, 7)]
        + [{"recording_id": f"RD{i}", "animal_id": f"D{i:02d}", "group": "Drug"} for i in range(1, 7)]
    )
    baselines = [-0.5, -0.3, -0.1, 0.1, 0.3, 0.5]
    mid_jitter_c = [-0.40, -0.20, -0.05, 0.05, 0.20, 0.40]
    mid_jitter_d = [-0.35, -0.25, -0.05, 0.05, 0.25, 0.35]

    rows: list[dict[str, object]] = []
    for idx in range(6):
        b0 = baselines[idx]
        # Control: trial_01 -> trial_03 increases by exact +0.24 Hz for every animal; trial_02 has noisy +1.0 Hz mean shift
        rows.append({"inference_unit_id": f"C{idx + 1:02d}", "group": "Control", "analysis_label": "trial_01", "val": 2.0 + b0})
        rows.append({"inference_unit_id": f"C{idx + 1:02d}", "group": "Control", "analysis_label": "trial_02", "val": 3.0 + b0 + mid_jitter_c[idx]})
        rows.append({"inference_unit_id": f"C{idx + 1:02d}", "group": "Control", "analysis_label": "trial_03", "val": 2.0 + b0 + 0.24})

        # Drug: trial_01 -> trial_03 increases by exact +5.24 Hz for every animal; trial_02 has same +1.0 Hz mean shift
        rows.append({"inference_unit_id": f"D{idx + 1:02d}", "group": "Drug", "analysis_label": "trial_01", "val": 2.0 + b0})
        rows.append({"inference_unit_id": f"D{idx + 1:02d}", "group": "Drug", "analysis_label": "trial_02", "val": 3.0 + b0 + mid_jitter_d[idx]})
        rows.append({"inference_unit_id": f"D{idx + 1:02d}", "group": "Drug", "analysis_label": "trial_03", "val": 2.0 + b0 + 5.24})

    eng = SubjectInferenceEngine(recs12, experimental_design="independent", minimum_n_for_test=6, random_seed=42)
    res = eng.repeated_factor_omnibus(pd.DataFrame(rows), value_column="val", n_permutations=1000)
    assert res.loc[0, "test_status"] == "tested"
    assert res.loc[0, "primary_test"] == "exact_animal_permutation_interaction"
    assert int(res.loc[0, "n_permutations_evaluated"]) == 924
    assert np.isclose(float(res.loc[0, "p_value"]), 2.0 / 924.0, atol=1e-7)


def test_r10_p1_short_100ms_baseline_with_250ms_psth_bins_subtracts_true_baseline_minus_3hz(tmp_path: Path) -> None:
    """When baseline is [-0.10, 0.0) s (100 ms pre-onset) and PSTH bin width is 0.25 s (250 ms), no bin center falls
    inside [-0.10, 0.0). A unit with measured baseline 5.0 Hz and 150-400 ms post-onset rate 2.0 Hz MUST export
    baseline_centered_rate_hz = -3.0 Hz (NEVER +2.0 Hz from setting base_mu = 0.0!)."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study_short_base_psth"

    sf = 10000.0
    dur_s = 25.0
    n = int(dur_s * sf)
    t_wf = np.linspace(-0.4, 0.8, 13)
    wf = (-155.0 * np.exp(-0.5 * (t_wf / 0.13) ** 2) + 46.0 * np.exp(-0.5 * ((t_wf - 0.32) / 0.17) ** 2)).astype(np.float32)

    # Events at 8.0 s and 18.0 s; pre_s=0.10, post_s=0.40, bin_s=0.25 -> bins [-0.10, +0.15) and [+0.15, +0.40).
    # Trial 1 (8.0 s): 1 baseline spike at 7.95 s ([-0.10, 0.0) -> 1 / 0.10 = 10.0 Hz)
    #                  1 post spike at 8.25 s ([+0.15, +0.40) -> 1 / 0.25 = 4.0 Hz)
    # Trial 2 (18.0 s): 0 baseline spikes (0.0 Hz) and 0 post spikes (0.0 Hz)
    # Across the 2 valid trials: true baseline = (10 + 0) / 2 = 5.0 Hz; 150-400 ms bin = (4 + 0) / 2 = 2.0 Hz -> centered = -3.0 Hz!
    bg_spikes = [
        float(t)
        for t in np.arange(0.5, 24.5, 0.45)
        if not (7.5 <= float(t) <= 8.8 or 17.5 <= float(t) <= 18.8)
    ]
    for idx in range(6):
        rng = np.random.default_rng(1010 + idx)
        sig = rng.normal(0.0, 3.0, size=(n, 1)).astype(np.float32)
        for st in [*bg_spikes, 7.95, 8.25]:
            k = int(round(st * sf))
            sig[k : k + len(wf), 0] += wf
        np.save(raw_dir / f"R{idx + 1}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold", electrode_type="single", sorting_mode="per_channel")
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{ti}", "event_name": "stim", "event_time_s": ts}
            for rid in recs["recording_id"]
            for ti, ts in ((1, "8.0"), (2, "18.0"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrShortBaseline"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    r_an = runner.invoke(
        app,
        [
            "analyze", str(proj_dir), "--recipe", "evoked-psth",
            "--event-name", "stim",
            "--pre-sec", "0.10", "--post-sec", "0.40",
            "--baseline-start-sec", "-0.10", "--baseline-stop-sec", "0.0",
            "--response-start-sec", "0.15", "--response-stop-sec", "0.40",
        ],
    )
    assert r_an.exit_code == 0, r_an.output

    psth_dir = deriv / "recipes" / "evoked-psth"
    sum_df = pd.read_parquet(psth_dir / "unit_event_summary.parquet")
    psth_df = pd.read_parquet(psth_dir / "unit_psth_curves.parquet")

    assert np.allclose(sum_df["baseline_rate_hz"].to_numpy(float), 5.0, atol=1e-2)
    assert np.allclose(sum_df["response_rate_hz"].to_numpy(float), 2.0, atol=1e-2)
    assert np.allclose(sum_df["delta_rate_hz"].to_numpy(float), -3.0, atol=1e-2)

    bin_150_400 = psth_df.loc[np.isclose(psth_df["bin_start_s"], 0.15) & np.isclose(psth_df["bin_stop_s"], 0.40)]
    assert len(bin_150_400) == 6
    assert np.allclose(bin_150_400["mean_rate_hz"].to_numpy(float), 2.0, atol=1e-2)
    assert np.allclose(bin_150_400["baseline_centered_rate_hz"].to_numpy(float), -3.0, atol=1e-2)


def test_r10_p2_paired_omnibus_preserves_actual_5_paired_animals_and_reports_threshold_6() -> None:
    """In a 6-animal paired experiment (Vehicle + Drug x trial_01, trial_02) where 1 animal lacks one condition's
    final observation, 5 animals still have complete within-animal Condition x Trial contrasts.
    `repeated_factor_omnibus` MUST skip inference (`descriptive_underpowered_n<6`, p_value=NaN) while reporting
    `n_animals == 5` (NEVER 0) alongside `minimum_n_for_test == 6`."""
    recs_p6 = pd.DataFrame(
        [
            {"recording_id": f"R_{aid}_{grp}", "animal_id": aid, "group": grp}
            for aid in (f"P0{i}" for i in range(1, 7))
            for grp in ("Vehicle", "Drug")
        ]
    )
    rows: list[dict[str, object]] = []
    for i in range(1, 7):
        aid = f"P0{i}"
        for grp in ("Vehicle", "Drug"):
            for tr in ("trial_01", "trial_02"):
                if aid == "P06" and grp == "Drug" and tr == "trial_02":
                    continue  # 1 animal misses one condition's final trial -> 5 complete paired animals remain!
                val = 1.0 + 0.1 * i + (2.5 if (grp == "Drug" and tr == "trial_02") else 0.0)
                rows.append({"inference_unit_id": aid, "group": grp, "analysis_label": tr, "val": val})

    eng = SubjectInferenceEngine(recs_p6, experimental_design="paired", minimum_n_for_test=6)
    res = eng.repeated_factor_omnibus(pd.DataFrame(rows), value_column="val")
    assert pd.isna(res.loc[0, "p_value"])
    assert res.loc[0, "test_status"] == "descriptive_underpowered_n<6"
    assert int(res.loc[0, "n_animals"]) == 5
    assert int(res.loc[0, "minimum_n_for_test"]) == 6


# ===========================================================================
# Round-11 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r11_p1_paired_interaction_and_did_invariant_from_spike_counts_to_hz_on_3s_windows() -> None:
    """8 paired animals x two 3-second windows: every animal increases from 1 to 2 spikes in Vehicle and
    from 3 to 4 spikes in Drug (both conditions increase by +1 spike -> exact zero interaction!).
    Dividing by 3.0 s into Hz leaves `(4/3 - 2/3) - (3/3 - 1/3) == -1.110223e-16` IEEE-754 residue, which
    previously normalized to R^2 = 1.0 and emitted fake p = 2/256 = 0.0078125.
    Both spike-count and Hz representations MUST yield statistic = 0.0 and p_value = 1.0!"""
    # Confirm exact IEEE-754 float64 residue cited by auditor
    ieee_residue = (4.0 / 3.0 - 2.0 / 3.0) - (3.0 / 3.0 - 1.0 / 3.0)
    assert ieee_residue != 0.0 and abs(ieee_residue) < 1e-15

    recs_p8 = pd.DataFrame(
        [
            {"recording_id": f"R_{aid}_{grp}", "animal_id": aid, "group": grp}
            for aid in (f"P{i:02d}" for i in range(1, 9))
            for grp in ("Vehicle", "Drug")
        ]
    )
    count_rows: list[dict[str, object]] = []
    hz_rows: list[dict[str, object]] = []
    for i in range(1, 9):
        aid = f"P{i:02d}"
        for grp, (c1, c2) in (("Vehicle", (1.0, 2.0)), ("Drug", (3.0, 4.0))):
            count_rows.append({"inference_unit_id": aid, "group": grp, "analysis_label": "win_1", "val": c1})
            count_rows.append({"inference_unit_id": aid, "group": grp, "analysis_label": "win_2", "val": c2})
            hz_rows.append({"inference_unit_id": aid, "group": grp, "analysis_label": "win_1", "val": c1 / 3.0})
            hz_rows.append({"inference_unit_id": aid, "group": grp, "analysis_label": "win_2", "val": c2 / 3.0})

    eng = SubjectInferenceEngine(recs_p8, experimental_design="paired", minimum_n_for_test=6)
    df_counts = pd.DataFrame(count_rows)
    df_hz = pd.DataFrame(hz_rows)

    omni_counts = eng.repeated_factor_omnibus(df_counts, value_column="val")
    omni_hz = eng.repeated_factor_omnibus(df_hz, value_column="val")
    assert omni_counts.loc[0, "test_status"] == "tested"
    assert omni_hz.loc[0, "test_status"] == "tested"
    assert np.isclose(float(omni_counts.loc[0, "statistic"]), 0.0, atol=1e-15)
    assert np.isclose(float(omni_hz.loc[0, "statistic"]), 0.0, atol=1e-15)
    assert np.isclose(float(omni_counts.loc[0, "p_value"]), 1.0, atol=1e-15)
    assert np.isclose(float(omni_hz.loc[0, "p_value"]), 1.0, atol=1e-15)

    did_counts = eng.difference_in_differences(df_counts, pre_label="win_1", post_label="win_2", value_column="val")
    did_hz = eng.difference_in_differences(df_hz, pre_label="win_1", post_label="win_2", value_column="val")
    assert np.isclose(float(did_counts.loc[0, "did_mean"]), 0.0, atol=1e-15)
    assert np.isclose(float(did_hz.loc[0, "did_mean"]), 0.0, atol=1e-15)
    assert did_counts.loc[0, "test_status"] == "not_estimable_zero_variance"
    assert did_hz.loc[0, "test_status"] == "not_estimable_zero_variance"
    assert pd.isna(did_counts.loc[0, "p_value"])
    assert pd.isna(did_hz.loc[0, "p_value"])


def test_r11_p2_zero_variance_welch_and_anova_mark_not_estimable_preserving_means_and_zero_diff() -> None:
    """Two independent groups of 3 animals each where all animals have response probability 0.5 (zero variance in
    both groups): Welch's t-test cannot estimate a p-value (p_value=NaN, fdr_q_value=NaN).
    `compare_groups` MUST preserve group means (0.5, 0.5) and mean_diff (0.0) while marking
    `test_status == 'not_estimable_zero_variance'`, NEVER `'tested'`!"""
    recs6 = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "Vehicle" if i < 3 else "Drug"} for i in range(6)]
    )
    tbl6 = pd.DataFrame(
        [
            {
                "inference_unit_id": f"M{i}",
                "group": "Vehicle" if i < 3 else "Drug",
                "analysis_label": "pre_onset_theta_evoked__stim",
                "evoked_response_probability": 0.5,
            }
            for i in range(6)
        ]
    )
    eng = SubjectInferenceEngine(recs6, experimental_design="independent", minimum_n_for_test=6)
    res = eng.compare_groups(tbl6, value_column="evoked_response_probability")
    assert np.isclose(float(res.loc[0, "mean_Vehicle"]), 0.5)
    assert np.isclose(float(res.loc[0, "mean_Drug"]), 0.5)
    assert np.isclose(float(res.loc[0, "mean_diff"]), 0.0)
    assert np.isclose(float(res.loc[0, "effect_size"]), 0.0)
    assert pd.isna(res.loc[0, "p_value"])
    assert pd.isna(res.loc[0, "fdr_q_value"])
    assert res.loc[0, "test_status"] == "not_estimable_zero_variance"

    # Also verify 3-group zero-variance ANOVA and Kruskal-Wallis mark not_estimable_zero_variance without crashing
    recs9 = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": f"G{i // 3}"} for i in range(9)]
    )
    tbl9 = pd.DataFrame(
        [{"inference_unit_id": f"M{i}", "group": f"G{i // 3}", "analysis_label": "const", "val": 0.5} for i in range(9)]
    )
    eng9 = SubjectInferenceEngine(recs9, experimental_design="independent", minimum_n_for_test=6)
    for mode in ("auto", "nonparametric"):
        res9 = eng9.compare_groups(tbl9, value_column="val", primary_test=mode)
        assert pd.isna(res9.loc[0, "p_value"])
        assert res9.loc[0, "test_status"] == "not_estimable_zero_variance"


# ===========================================================================
# Round-12 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r12_p1_p2_psth_subtracts_per_trial_baseline_and_first_trial_delta_stays_nan_when_trial0_masked() -> None:
    """(a) P1: Two trials maintain steady 8 -> 8 Hz and 0 -> 0 Hz (zero response change!). When trial 2's 0..0.5 s
    post-onset bin is masked, only trial 1 contributes to [0, 0.5) s: `baseline_centered_rate_hz` MUST be 0.0 Hz
    (subtracting trial 1's own 8 Hz baseline, NEVER +4.0 Hz from subtracting the 2-trial mean baseline 4 Hz!) and
    `n_trials_valid` for that bin MUST be 1 (NEVER 2!).
    (b) P2: When stimulus 1 (`trial_index=0`) is unobservable (NaN) across 4 units while stimulus 2 (`trial_index=1`)
    has `delta_rate_hz = 0.0 Hz`, `unit_event_summary['first_trial_delta_rate_hz']` MUST stay NaN (NEVER 0.0 Hz!)."""
    from ephysflow.downstream import EventEpochEngine

    # (a) Per-trial baseline subtraction & per-bin contributing trial count on partially masked PSTH
    bad_a = pd.DataFrame(
        [{"recording_id": "R1", "stream_id": "WBC", "channel_id": "", "start_s": 25.0, "stop_s": 25.5}]
    )
    clock_a = ExposureClock("R1", 35.0, bad_intervals=bad_a, domain="WBC")
    ev_a = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "e1", "event_name": "stim", "event_time_s": 10.0},
            {"recording_id": "R1", "event_id": "e2", "event_name": "stim", "event_time_s": 25.0},
        ]
    )
    # Trial 1 (10.0 s): steady 8 Hz across [9.0, 15.0) s (8 spikes/s spaced by 0.125 s); Trial 2 (25.0 s): 0 Hz!
    t1_spikes = np.arange(9.05, 15.0, 0.125, dtype=float)
    _, sum_a, psth_a = EventEpochEngine(clock_a).measure_event_responses(
        {"u1": t1_spikes},
        ev_a,
        event_name="stim",
        pre_s=1.0,
        post_s=5.0,
        baseline_start_s=-1.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=5.0,
        bin_s=0.5,
    )
    assert int(sum_a.loc[0, "n_trials_valid"]) == 2
    bin_0_0p5 = psth_a.loc[np.isclose(psth_a["bin_start_s"], 0.0) & np.isclose(psth_a["bin_stop_s"], 0.5)].iloc[0]
    assert np.isclose(float(bin_0_0p5["mean_rate_hz"]), 8.0)
    assert np.isclose(float(bin_0_0p5["baseline_centered_rate_hz"]), 0.0)
    assert int(bin_0_0p5["n_trials_valid"]) == 1

    bin_1_1p5 = psth_a.loc[np.isclose(psth_a["bin_start_s"], 1.0) & np.isclose(psth_a["bin_stop_s"], 1.5)].iloc[0]
    assert np.isclose(float(bin_1_1p5["mean_rate_hz"]), 4.0)
    assert np.isclose(float(bin_1_1p5["baseline_centered_rate_hz"]), 0.0)
    assert int(bin_1_1p5["n_trials_valid"]) == 2

    # (b) Unobservable trial_index=0 across 4 units MUST keep first_trial_delta_rate_hz == NaN (not trial_index=1's 0 Hz!)
    bad_b = pd.DataFrame(
        [{"recording_id": "R2", "stream_id": "WBC", "channel_id": "", "start_s": 8.0, "stop_s": 13.0}]
    )
    clock_b = ExposureClock("R2", 30.0, bad_intervals=bad_b, domain="WBC")
    ev_b = pd.DataFrame(
        [
            {"recording_id": "R2", "event_id": "e1_masked", "event_name": "stim", "event_time_s": 8.0},
            {"recording_id": "R2", "event_id": "e2_clean", "event_name": "stim", "event_time_s": 20.0},
        ]
    )
    trains_4u = {f"u{k}": np.array([17.5, 22.5], dtype=float) for k in range(1, 5)}  # 0 Hz delta on trial 2
    tr_b, sum_b, _ = EventEpochEngine(clock_b).measure_event_responses(
        trains_4u,
        ev_b,
        event_name="stim",
        pre_s=5.0,
        post_s=5.0,
        baseline_start_s=-5.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=5.0,
    )
    assert tr_b.loc[tr_b["trial_index"] == 0, "delta_rate_hz"].isna().all()
    assert np.allclose(tr_b.loc[tr_b["trial_index"] == 1, "delta_rate_hz"].to_numpy(float), 0.0)
    assert len(sum_b) == 4
    assert sum_b["first_trial_delta_rate_hz"].isna().all()


def test_r12_p1_p2_min_valid_fraction_zero_preserves_all_120_sliding_rates_and_rejects_nonfinite_step() -> None:
    """(a) P1: Across 120 unit-window cells with 2.98..3.00 s valid exposure and 1,008 total spikes, relaxing
    `min_valid_fraction` from 0.5 to 0.0 MUST preserve all 120 finite firing rates (NEVER wiping them to NaN),
    while still emitting NaN on truly 0-exposure windows.
    (b) P2: Non-finite `window_s` or `step_s` (`NaN`, `inf`, `-inf`) MUST raise ValueError immediately rather
    than silently truncating a 15 s phase to only its first 3 s window."""
    # 20 ms seam guards at 0.00..0.02 and 29.98..30.00 give 2.98 s on edge windows and 3.00 s on interior windows!
    bad_seams = pd.DataFrame(
        [
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "", "start_s": 0.0, "stop_s": 0.02},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "", "start_s": 29.98, "stop_s": 30.0},
        ]
    )
    clock = ExposureClock("R1", 30.0, bad_intervals=bad_seams, domain="WBC")
    # 10 windows of 3.0 s across two 15 s phases x 12 units = 120 unit-windows; 7 spikes/window/unit * 12 = 84/win -> 84*12?
    # Let's place 84 spikes per unit across 30 s (7 spikes in 6 windows + 10.5 -> exact 84 spikes * 12 units = 1,008 spikes!)
    unit_spikes = {
        f"u{u:02d}": np.linspace(0.25, 29.65, 84, dtype=float)
        for u in range(1, 13)
    }

    for mvf in (0.5, 0.0):
        w_base = clock.build_sliding_windows(0.0, 15.0, window_s=3.0, step_s=3.0, min_valid_fraction=mvf, phase="base", prefix="b")
        w_trt = clock.build_sliding_windows(15.0, 30.0, window_s=3.0, step_s=3.0, min_valid_fraction=mvf, phase="trt", prefix="t")
        all_w = pd.concat([w_base, w_trt], ignore_index=True)
        assert len(all_w) == 10
        assert all_w["estimable"].all()
        measured = clock.measure_spike_trains(unit_spikes, all_w)
        assert len(measured) == 120
        assert int(measured["n_spikes"].sum()) == 1008
        assert measured["firing_rate_hz"].notna().all(), f"min_valid_fraction={mvf} wiped observable rates to NaN!"

    # Zero-exposure window MUST still emit NaN even when min_valid_fraction == 0.0!
    bad_full = pd.DataFrame(
        [{"recording_id": "R1", "stream_id": "WBC", "channel_id": "", "start_s": 0.0, "stop_s": 3.0}]
    )
    clock_z = ExposureClock("R1", 6.0, bad_intervals=bad_full, domain="WBC")
    w_z = clock_z.build_sliding_windows(0.0, 6.0, window_s=3.0, step_s=3.0, min_valid_fraction=0.0, phase="p", prefix="z")
    m_z = clock_z.measure_spike_trains({"u1": np.array([4.0])}, w_z)
    assert pd.isna(m_z.loc[m_z["window_id"] == "z_0001", "firing_rate_hz"].iloc[0])
    assert np.isclose(float(m_z.loc[m_z["window_id"] == "z_0002", "firing_rate_hz"].iloc[0]), 1.0 / 3.0)

    # Non-finite step_s / window_s MUST fail closed with ValueError (never silently emitting 1 window!)
    for bad_step in (float("nan"), float("inf"), -float("inf"), 0.0, -1.0):
        with pytest.raises(ValueError, match="step_s"):
            clock.build_sliding_windows(0.0, 15.0, window_s=3.0, step_s=bad_step)
    for bad_win in (float("nan"), float("inf"), -float("inf"), 0.0, -3.0):
        with pytest.raises(ValueError, match="window_s"):
            clock.build_sliding_windows(0.0, 15.0, window_s=bad_win, step_s=3.0)


def test_r12_p1_unified_zero_variance_paired_t_across_compare_groups_and_difference_in_differences() -> None:
    """8 paired animals, all with Vehicle 1 -> 2 Hz (+1 Hz) and Drug 3 -> 5 Hz (+2 Hz), so every animal's
    Difference-in-Differences is identically +1.0 Hz (zero variance across animals).
    `compare_groups` (on per-arm deltas) and `difference_in_differences` MUST give the EXACT SAME conclusion:
    preserving the +1.0 Hz effect estimate while marking `test_status == 'not_estimable_zero_variance'` and
    `p_value = fdr_q_value = NaN` (NEVER `tested_paired_did` with `p = q = 0`!)."""
    recs_p8 = pd.DataFrame(
        [
            {"recording_id": f"R_{aid}_{grp}", "animal_id": aid, "group": grp}
            for aid in (f"P{i:02d}" for i in range(1, 9))
            for grp in ("Vehicle", "Drug")
        ]
    )
    phase_rows: list[dict[str, object]] = []
    delta_rows: list[dict[str, object]] = []
    for i in range(1, 9):
        aid = f"P{i:02d}"
        phase_rows.append({"inference_unit_id": aid, "group": "Vehicle", "analysis_label": "pre", "rate_hz": 1.0})
        phase_rows.append({"inference_unit_id": aid, "group": "Vehicle", "analysis_label": "post", "rate_hz": 2.0})
        phase_rows.append({"inference_unit_id": aid, "group": "Drug", "analysis_label": "pre", "rate_hz": 3.0})
        phase_rows.append({"inference_unit_id": aid, "group": "Drug", "analysis_label": "post", "rate_hz": 5.0})

        delta_rows.append({"inference_unit_id": aid, "group": "Vehicle", "analysis_label": "post_minus_pre", "delta_hz": 1.0})
        delta_rows.append({"inference_unit_id": aid, "group": "Drug", "analysis_label": "post_minus_pre", "delta_hz": 2.0})

    eng = SubjectInferenceEngine(recs_p8, experimental_design="paired", minimum_n_for_test=6)
    cg = eng.compare_groups(pd.DataFrame(delta_rows), value_column="delta_hz")
    did = eng.difference_in_differences(pd.DataFrame(phase_rows), pre_label="pre", post_label="post", value_column="rate_hz")

    assert np.isclose(float(cg.loc[0, "effect_size"]), 1.0)
    assert np.isclose(float(did.loc[0, "did_mean"]), 1.0)
    assert cg.loc[0, "test_status"] == "not_estimable_zero_variance"
    assert did.loc[0, "test_status"] == "not_estimable_zero_variance"
    assert pd.isna(cg.loc[0, "p_value"]) and pd.isna(cg.loc[0, "fdr_q_value"])
    assert pd.isna(did.loc[0, "p_value"]) and pd.isna(did.loc[0, "fdr_q_value"])


# ===========================================================================
# Round-13 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r13_p1_constant_unit_responses_give_exact_zero_slope_and_not_estimable_group_test() -> None:
    """Flat per-unit trial responses MUST give an exact 0.0 adaptation slope (centered closed form, no
    `np.polyfit` round-off), so a cohort of flat units yields zero-variance slopes and a NOT-estimable
    group test (never p = 0.00206 / Hedges' g = -14.37 manufactured from 1e-16 residues)."""
    from ephysflow.downstream import compute_unit_adaptation_slopes, fit_centered_slope

    rng = np.random.default_rng(1313)
    for n_tr in range(2, 12):
        for val in rng.uniform(-37.0, 37.0, size=25).tolist() + [0.1, 1.0 / 3.0, 2.0 / 3.0, 4.666666666666667]:
            assert fit_centered_slope(np.arange(n_tr, dtype=float), np.full(n_tr, val)) == 0.0
    # Genuine trends are still recovered exactly
    assert np.isclose(fit_centered_slope([0.0, 1.0, 2.0], [3.0, 2.0, 1.0]), -1.0)
    assert np.isnan(fit_centered_slope([1.0, 1.0], [2.0, 3.0]))

    recs = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"{i + 1:03d}", "group": "Vehicle" if i < 3 else "Drug"} for i in range(6)]
    )
    trial_rows = []
    for i in range(6):
        for u in range(2):
            flat = (2.0 / 3.0 if i < 3 else 4.666666666666667) + 0.1 * u
            for ti in range(2):
                trial_rows.append(
                    {
                        "recording_id": f"R{i}",
                        "unit_key": f"R{i}_u{u}",
                        "trial_index": ti,
                        "trial_label": f"trial_{ti + 1:02d}",
                        "delta_rate_hz": flat,
                        "included_for_paired_response": True,
                    }
                )
    slopes = compute_unit_adaptation_slopes(pd.DataFrame(trial_rows))
    assert len(slopes) == 12
    assert (slopes["adaptation_slope_hz_per_trial"] == 0.0).all()
    assert (slopes["last_minus_first_delta_hz"] == 0.0).all()

    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)
    anim = eng.aggregate_to_inference_units(slopes, label_column="analysis_scope")
    stats_df = eng.compare_groups(anim, value_column="adaptation_slope_hz_per_trial")
    assert stats_df.loc[0, "test_status"] == "not_estimable_zero_variance"
    assert pd.isna(stats_df.loc[0, "p_value"]) and pd.isna(stats_df.loc[0, "fdr_q_value"])
    assert float(stats_df.loc[0, "effect_size"]) == 0.0


def test_r13_p1_copied_project_commands_never_read_or_write_the_original_project(tmp_path: Path) -> None:
    """Copy fully-locked project A to B (both with the new relative `project.yaml` AND a legacy absolute
    `project.yaml` pointing into A), edit B's experiment sheet, then run precheck/upstream/resume on B.
    B MUST read B's sheet and write only B/derivatives; every file of project A MUST stay byte-identical."""
    import shutil

    import yaml

    from ephysflow.core.bundle import load_canonical_bundle as _load_bundle
    from ephysflow.provenance import full_sha256

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_a = tmp_path / "project_A"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=20.0, n_channels=2, seed=55)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_a), "--fs", "10000"]).exit_code == 0
    meta_a = yaml.safe_load((proj_a / "project.yaml").read_text(encoding="utf-8"))
    assert meta_a["sheet_path"] == "experiment_sheet.xlsx" and meta_a["derivatives_dir"] == "derivatives"
    recs = _configure_valid_sheet(proj_a, sorter_name="mock_threshold")

    def _review(proj: Path, reviewer: str) -> None:
        for rid in recs["recording_id"].astype(str).tolist():
            lay = RecordingLayout(proj / "derivatives", rid, sorting_mode="per_channel", sorter="mock_threshold")
            tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
            is_sentinel = tpl["auto_tier"].astype(str) == "empty_cohort" if "auto_tier" in tpl.columns else False
            tpl["decision"] = np.where(is_sentinel, "confirm_empty", "retain")
            tpl["reviewer"] = reviewer
            tpl.to_csv(lay.review / "curation_overrides.csv", index=False)

    assert runner.invoke(app, ["precheck", str(proj_a)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_a)]).exit_code == 0
    _review(proj_a, "DrA")
    assert runner.invoke(app, ["resume", str(proj_a)]).exit_code == 0
    assert _load_bundle(proj_a / "derivatives", verify_hashes=True).events.empty

    def _snapshot(root: Path) -> dict[str, str]:
        return {str(p.relative_to(root)): full_sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}

    for legacy in (False, True):
        proj_b = tmp_path / f"project_B_{'legacy' if legacy else 'relative'}"
        shutil.copytree(proj_a, proj_b)
        if legacy:
            # Old-format project.yaml with ABSOLUTE paths into project A (as written by previous `ephys init`).
            meta_b = dict(meta_a)
            meta_b["sheet_path"] = str((proj_a / "experiment_sheet.xlsx").resolve())
            meta_b["derivatives_dir"] = str((proj_a / "derivatives").resolve())
            (proj_b / "project.yaml").write_text(yaml.safe_dump(meta_b, sort_keys=False), encoding="utf-8")
        snap_a_before = _snapshot(proj_a)

        sheet_b = proj_b / "experiment_sheet.xlsx"
        sheets_b = read_excel_workbook(sheet_b)
        sheets_b["Events"] = pd.DataFrame(
            [{"recording_id": str(recs["recording_id"].iloc[0]), "event_id": "b_stim_1", "event_name": "stim", "event_time_s": "6.0"}]
        )
        write_excel_workbook(sheet_b, sheets_b)

        r_pre = runner.invoke(app, ["precheck", str(proj_b)])
        assert r_pre.exit_code == 0, r_pre.output
        assert runner.invoke(app, ["upstream", str(proj_b)]).exit_code == 0
        _review(proj_b, "DrB")
        r_res = runner.invoke(app, ["resume", str(proj_b)])
        assert r_res.exit_code == 0, r_res.output

        bundle_b = _load_bundle(proj_b / "derivatives", verify_hashes=True)
        assert set(bundle_b.events["event_id"].astype(str)) == {"b_stim_1"}
        assert _snapshot(proj_a) == snap_a_before, "Commands on project B modified files inside project A!"
        assert _load_bundle(proj_a / "derivatives", verify_hashes=True).events.empty


def test_r13_p1_lfp_band_integration_is_additive_across_band_edges_for_pure_8hz_sine() -> None:
    """A 30 s pure 8 Hz sine with the default bands previously put only 8.33% in theta and 50.00% in alpha
    (the 7.5-8 Hz segment between half-open bands was dropped). Adjacent band powers MUST now sum to the
    merged band, and theta + alpha MUST capture essentially all of the 1-100 Hz power."""
    from scipy import signal

    from ephysflow.lfp import integrate_band_power, integrate_psd_interval

    sf = 1000.0
    t = np.arange(int(30.0 * sf)) / sf
    x = np.sin(2.0 * np.pi * 8.0 * t)
    f, pxx = signal.welch(x, fs=sf, nperseg=int(2.0 * sf), noverlap=int(1.0 * sf))
    default_bands = {
        "delta_1_4": (1.0, 4.0),
        "theta_4_8": (4.0, 8.0),
        "alpha_8_12": (8.0, 12.0),
        "beta_12_30": (12.0, 30.0),
        "low_gamma_30_45": (30.0, 45.0),
        "high_gamma_55_90": (55.0, 90.0),
        "theta_alpha_4_12": (4.0, 12.0),
    }
    rows = {r["band"]: r for r in integrate_band_power(f, pxx, default_bands)}
    theta, alpha, merged = rows["theta_4_8"], rows["alpha_8_12"], rows["theta_alpha_4_12"]
    assert np.isclose(theta["band_power"] + alpha["band_power"], merged["band_power"], rtol=1e-12, atol=0.0)
    assert theta["band_power_fraction"] + alpha["band_power_fraction"] > 0.99
    assert 0.3 < theta["band_power_fraction"] < 0.7 and 0.3 < alpha["band_power_fraction"] < 0.7

    # Contiguous chain 1-45 Hz equals the single interval integral on an arbitrary PSD
    rng = np.random.default_rng(13)
    p_rand = rng.uniform(0.1, 5.0, size=f.size)
    chain = sum(
        integrate_psd_interval(f, p_rand, lo, hi)
        for lo, hi in ((1.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 30.0), (30.0, 45.0))
    )
    assert np.isclose(chain, integrate_psd_interval(f, p_rand, 1.0, 45.0), rtol=1e-12)


def test_r13_p2_phase_order_respects_within_recording_precedence_over_cross_recording_medians() -> None:
    """Only R1 contains both phases (baseline 10-11 s, drug 12-13 s); single-phase recordings have early
    drug / late baseline epochs whose medians would invert the order. The observed within-recording
    precedence MUST win (baseline -> drug); a genuinely cyclic precedence MUST still fail closed."""
    from ephysflow.downstream import resolve_ordered_epoch_phases

    epochs = pd.DataFrame(
        [
            {"recording_id": "R1", "epoch_id": "e1", "phase": "baseline", "start_s": 10.0, "stop_s": 11.0},
            {"recording_id": "R1", "epoch_id": "e2", "phase": "drug", "start_s": 12.0, "stop_s": 13.0},
            {"recording_id": "R2", "epoch_id": "e1", "phase": "drug", "start_s": 2.0, "stop_s": 3.0},
            {"recording_id": "R3", "epoch_id": "e1", "phase": "drug", "start_s": 2.0, "stop_s": 3.0},
            {"recording_id": "R4", "epoch_id": "e1", "phase": "drug", "start_s": 1.0, "stop_s": 2.0},
            {"recording_id": "R5", "epoch_id": "e1", "phase": "baseline", "start_s": 40.0, "stop_s": 41.0},
            {"recording_id": "R6", "epoch_id": "e1", "phase": "baseline", "start_s": 45.0, "stop_s": 46.0},
        ]
    )
    assert resolve_ordered_epoch_phases(epochs) == ["baseline", "drug"]
    assert resolve_ordered_epoch_phases(epochs.iloc[::-1].reset_index(drop=True)) == ["baseline", "drug"]
    assert resolve_ordered_epoch_phases(epochs, baseline_phase="baseline", treatment_phase="drug") == ["baseline", "drug"]

    cyclic = pd.DataFrame(
        [
            {"recording_id": "R1", "phase": "A", "start_s": 0.0, "stop_s": 1.0},
            {"recording_id": "R1", "phase": "B", "start_s": 2.0, "stop_s": 3.0},
            {"recording_id": "R2", "phase": "B", "start_s": 0.0, "stop_s": 1.0},
            {"recording_id": "R2", "phase": "C", "start_s": 2.0, "stop_s": 3.0},
            {"recording_id": "R3", "phase": "C", "start_s": 0.0, "stop_s": 1.0},
            {"recording_id": "R3", "phase": "A", "start_s": 2.0, "stop_s": 3.0},
        ]
    )
    with pytest.raises(ValueError, match="Inconsistent chronological phase order"):
        resolve_ordered_epoch_phases(cyclic)


def test_r13_p2_csv_twin_preserves_leading_zero_inference_unit_ids(tmp_path: Path) -> None:
    """Animal IDs "001".."006" written to a Parquet/CSV pair MUST read back from CSV as the same strings."""
    from ephysflow.contracts import read_table, write_table_pair

    df = pd.DataFrame(
        {
            "inference_unit_id": [f"{i:03d}" for i in range(1, 7)],
            "group": ["Vehicle"] * 3 + ["Drug"] * 3,
            "analysis_label": ["001"] * 6,
            "delta_rate_hz": np.linspace(0.0, 1.0, 6),
        }
    )
    pq_p, csv_p = write_table_pair(tmp_path, "animal_table", df)
    back_csv = read_table(csv_p)
    back_pq = read_table(pq_p)
    assert back_csv["inference_unit_id"].tolist() == [f"{i:03d}" for i in range(1, 7)]
    assert back_csv["analysis_label"].tolist() == ["001"] * 6
    assert back_csv["inference_unit_id"].tolist() == back_pq["inference_unit_id"].tolist()


# ===========================================================================
# Round-14 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r14_p1_blank_optional_treatment_arm_preserves_entire_control_group_in_animal_aggregation(
    tmp_path: Path,
) -> None:
    """When optional `treatment_arm` is left blank (NaN / empty string) for all 3 Vehicle animals while
    populated for 3 Drug animals, animal-level aggregation and `evoked-psth` MUST retain all 6 animals
    (`n_Vehicle == 3`, `n_Drug == 3`), NEVER dropping the Vehicle group via `groupby(..., dropna=True)`."""
    recs = pd.DataFrame(
        [
            {"recording_id": f"V{i}", "animal_id": f"AV{i}", "group": "Vehicle", "treatment_arm": np.nan}
            for i in range(1, 4)
        ]
        + [
            {"recording_id": f"D{i}", "animal_id": f"AD{i}", "group": "Drug", "treatment_arm": "Drug"}
            for i in range(1, 4)
        ]
    )
    unit_tbl = pd.DataFrame(
        [
            {"recording_id": f"V{i}", "unit_key": f"V{i}_u0", "event_name": "stim", "delta_rate_hz": 1.0 + 0.2 * i}
            for i in range(1, 4)
        ]
        + [
            {"recording_id": f"D{i}", "unit_key": f"D{i}_u0", "event_name": "stim", "delta_rate_hz": 4.0 + 0.3 * i}
            for i in range(1, 4)
        ]
    )
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)
    anim = eng.aggregate_to_inference_units(unit_tbl, label_column="event_name")
    assert len(anim) == 6
    assert set(anim["group"].astype(str)) == {"Vehicle", "Drug"}
    assert (anim.loc[anim["group"] == "Vehicle", "treatment_arm"] == "").all()
    assert (anim.loc[anim["group"] == "Drug", "treatment_arm"] == "Drug").all()

    stats_df = eng.compare_groups(anim, value_column="delta_rate_hz")
    assert int(stats_df.loc[0, "n_Vehicle"]) == 3
    assert int(stats_df.loc[0, "n_Drug"]) == 3
    assert stats_df.loc[0, "test_status"] == "tested"

    # End-to-end CLI check: 6 recordings (3 Vehicle with blank treatment_arm, 3 Drug with treatment_arm='Drug')
    raw_dir = tmp_path / "raw_blank_arm"
    raw_dir.mkdir()
    proj_dir = tmp_path / "proj_blank_arm"
    for idx in range(6):
        grp = "Vehicle" if idx < 3 else "Drug"
        _make_clean_spiking_npy(raw_dir / f"M0{idx + 1}_{grp}.npy", sf=10000.0, dur_s=20.0, n_channels=1, seed=1400 + idx)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    r_df = sheets["Recordings"]
    r_df["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in r_df["recording_id"]]
    r_df["animal_id"] = [str(r).split("_")[0] for r in r_df["recording_id"]]
    r_df["treatment_arm"] = ["" if "Vehicle" in str(r) else "Drug" for r in r_df["recording_id"]]
    r_df["wb_input_reference"] = "hardware_native"
    r_df["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = r_df

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "single"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e1", "event_name": "stim", "event_time_s": "10.0"}
            for rid in r_df["recording_id"].tolist()
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in r_df["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrBlankArm"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    r_an = runner.invoke(
        app,
        [
            "analyze", str(proj_dir), "--recipe", "evoked-psth",
            "--event-name", "stim",
            "--pre-sec", "2.0", "--post-sec", "2.0",
            "--baseline-start-sec", "-2.0", "--baseline-stop-sec", "0.0",
            "--response-start-sec", "0.0", "--response-stop-sec", "2.0",
        ],
    )
    assert r_an.exit_code == 0, r_an.output
    psth_dir = deriv / "recipes" / "evoked-psth"
    anim_out = pd.read_parquet(psth_dir / "animal_event_summary.parquet")
    stat_out = pd.read_parquet(psth_dir / "group_comparison_statistics.parquet")
    assert len(anim_out) == 6
    assert int(stat_out.loc[0, "n_Vehicle"]) == 3
    assert int(stat_out.loc[0, "n_Drug"]) == 3


def test_r14_p1_duplicate_group_order_is_rejected_and_never_fabricates_three_group_anova() -> None:
    """Passing duplicate group names such as `['Vehicle', 'Drug', 'Drug']` to `compare_groups` previously
    counted the same 3 Drug animals twice and switched to a fake 3-group ANOVA (`p = 0.02913` vs true
    2-group `p = 0.12169`). `compare_groups` MUST fail closed with `ValueError` on duplicate or blank names."""
    recs = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "Vehicle" if i < 3 else "Drug"} for i in range(6)]
    )
    anim = pd.DataFrame(
        [
            {"inference_unit_id": "M0", "group": "Vehicle", "analysis_label": "stim", "val": 1.0},
            {"inference_unit_id": "M1", "group": "Vehicle", "analysis_label": "stim", "val": 2.0},
            {"inference_unit_id": "M2", "group": "Vehicle", "analysis_label": "stim", "val": 3.0},
            {"inference_unit_id": "M3", "group": "Drug", "analysis_label": "stim", "val": 3.2},
            {"inference_unit_id": "M4", "group": "Drug", "analysis_label": "stim", "val": 3.5},
            {"inference_unit_id": "M5", "group": "Drug", "analysis_label": "stim", "val": 3.8},
        ]
    )
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)
    res_valid = eng.compare_groups(anim, value_column="val", group_order=["Vehicle", "Drug"])
    assert int(res_valid.loc[0, "n_groups"]) == 2
    assert float(res_valid.loc[0, "p_value"]) > 0.05

    with pytest.raises(ValueError, match="duplicate"):
        eng.compare_groups(anim, value_column="val", group_order=["Vehicle", "Drug", "Drug"])
    with pytest.raises(ValueError, match="non-empty"):
        eng.compare_groups(anim, value_column="val", group_order=["Vehicle", "  "])
    with pytest.raises(ValueError, match="non-empty"):
        eng.compare_groups(anim, value_column="val", group_order=[])


def test_r14_p1_project_relative_config_path_loads_identically_from_any_cwd_and_fails_closed_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `project.yaml` declares `config_path: config/default.yaml` (custom bands, e.g. 4-12 Hz),
    running `ephys precheck .` from inside the project AND `ephys precheck <proj>` from its parent
    directory MUST both load `<proj>/config/default.yaml` (NEVER falling back to bundled `default.yaml`),
    and a missing `config/default.yaml` MUST raise `FileNotFoundError`."""
    import json
    import yaml

    from ephysflow.config import resolve_config_path

    raw_dir = tmp_path / "raw_cfg"
    raw_dir.mkdir()
    proj_dir = tmp_path / "proj_rel_cfg"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=12.0, n_channels=1, seed=1414)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")

    custom_cfg_p = proj_dir / "config" / "default.yaml"
    custom_cfg_p.parent.mkdir(parents=True, exist_ok=True)
    custom_cfg_p.write_text(
        yaml.safe_dump({"lfp": {"bands": {"custom_theta_alpha_4_12": [4.0, 12.0]}}}, sort_keys=False),
        encoding="utf-8",
    )
    pyaml = proj_dir / "project.yaml"
    meta = yaml.safe_load(pyaml.read_text(encoding="utf-8"))
    meta["config_path"] = "config/default.yaml"
    pyaml.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    # Run from INSIDE project_dir (`ephys precheck .`)
    monkeypatch.chdir(proj_dir)
    r_in = runner.invoke(app, ["precheck", "."])
    assert r_in.exit_code == 0, r_in.output
    mf_in = json.loads((proj_dir / "derivatives" / "qc_precheck_manifest.json").read_text(encoding="utf-8"))
    assert "custom_theta_alpha_4_12" in mf_in["config"]["lfp"]["bands"]

    # Run from PARENT directory (`ephys precheck <proj_dir>`) — MUST load the EXACT SAME custom config!
    monkeypatch.chdir(tmp_path)
    r_out = runner.invoke(app, ["precheck", str(proj_dir)])
    assert r_out.exit_code == 0, r_out.output
    mf_out = json.loads((proj_dir / "derivatives" / "qc_precheck_manifest.json").read_text(encoding="utf-8"))
    assert "custom_theta_alpha_4_12" in mf_out["config"]["lfp"]["bands"]
    bp_df = pd.read_parquet(proj_dir / "derivatives" / "recordings" / "R1" / "lfp" / "lfp_band_power.parquet")
    assert "custom_theta_alpha_4_12" in set(bp_df["band"].astype(str))

    # Deleting `config/default.yaml` MUST fail closed (FileNotFoundError), NEVER silently use bundled default.yaml!
    custom_cfg_p.unlink()
    with pytest.raises(FileNotFoundError):
        resolve_config_path("config/default.yaml", base_dir=proj_dir)
    r_miss = runner.invoke(app, ["precheck", str(proj_dir)])
    assert r_miss.exit_code != 0


def test_r14_p2_lfp_bands_beyond_nyquist_marked_uncovered_and_bundle_lock_records_algorithm_version(
    tmp_path: Path,
) -> None:
    """(a) A 128 Hz LFP signal (60 Hz sine, Nyquist = 64 Hz) MUST mark `high_gamma_55_90` (`hi=90 > 64`)
    and `total_power_1_100` (`hi=100 > 64`) as uncovered (`band_fully_covered=False`,
    `total_range_fully_covered=False`) with `NaN` power/fraction — never silently clipping to 64 Hz
    while keeping `band_power_fraction = 1.0` and `total_power_1_100`. Fully covered bands (`<= 45 Hz`)
    still report finite absolute `band_power`.
    (b) `bundle_lock.json` and `qc_precheck_manifest.json` MUST record `lfp_band_algorithm_version`."""
    import json
    from scipy import signal

    from ephysflow.core.bundle import load_canonical_bundle as _load_bundle
    from ephysflow.lfp import (
        LFP_BAND_ALGORITHM_VERSION,
        LFP_BAND_INTEGRATION_ALGORITHM,
        integrate_band_power,
    )

    sf = 128.0
    t = np.arange(int(30.0 * sf)) / sf
    x = np.sin(2.0 * np.pi * 60.0 * t)
    f, pxx = signal.welch(x, fs=sf, nperseg=int(2.0 * sf), noverlap=int(1.0 * sf))
    assert np.isclose(float(f[-1]), 64.0)

    default_bands = {
        "delta_1_4": (1.0, 4.0),
        "theta_4_8": (4.0, 8.0),
        "alpha_8_12": (8.0, 12.0),
        "beta_12_30": (12.0, 30.0),
        "low_gamma_30_45": (30.0, 45.0),
        "high_gamma_55_90": (55.0, 90.0),
    }
    rows = {r["band"]: r for r in integrate_band_power(f, pxx, default_bands)}
    hg = rows["high_gamma_55_90"]
    assert hg["band_fully_covered"] is False
    assert hg["total_range_fully_covered"] is False
    assert np.isclose(float(hg["nyquist_hz"]), 64.0)
    assert np.isnan(hg["band_power"])
    assert np.isnan(hg["band_power_fraction"])
    assert np.isnan(hg["total_power_1_100"])

    # Covered bands retain finite absolute power, while fraction remains NaN because 1-100 Hz exceeds 64 Hz Nyquist
    for b_cov in ("delta_1_4", "theta_4_8", "alpha_8_12", "beta_12_30", "low_gamma_30_45"):
        assert rows[b_cov]["band_fully_covered"] is True
        assert np.isfinite(rows[b_cov]["band_power"])
        assert np.isnan(rows[b_cov]["band_power_fraction"])

    # Verify bundle_lock.json & qc_precheck_manifest.json record the LFP band algorithm version
    raw_dir = tmp_path / "raw_ver"
    raw_dir.mkdir()
    proj_dir = tmp_path / "proj_ver"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=12.0, n_channels=1, seed=1420)
    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        is_sentinel = tpl["auto_tier"].astype(str) == "empty_cohort" if "auto_tier" in tpl.columns else False
        tpl["decision"] = np.where(is_sentinel, "confirm_empty", "retain")
        tpl["reviewer"] = "DrVersion"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    pre_mf = json.loads((deriv / "qc_precheck_manifest.json").read_text(encoding="utf-8"))
    lock_json = json.loads((deriv / "bundle_lock.json").read_text(encoding="utf-8"))
    assert pre_mf["extra"]["lfp_band_algorithm_version"] == LFP_BAND_ALGORITHM_VERSION
    assert pre_mf["extra"]["lfp_band_integration_algorithm"] == LFP_BAND_INTEGRATION_ALGORITHM
    assert lock_json["lfp_band_algorithm_version"] == LFP_BAND_ALGORITHM_VERSION
    assert lock_json["lfp_band_integration_algorithm"] == LFP_BAND_INTEGRATION_ALGORITHM
    bnd = _load_bundle(deriv, verify_hashes=True)
    assert bnd.lfp_band_algorithm_version == LFP_BAND_ALGORITHM_VERSION


def test_r14_p2_manual_phase_override_rejects_inverted_transitive_cross_recording_precedence() -> None:
    """Batch 1 records `baseline -> infusion`; Batch 2 records `infusion -> recovery` (no single recording
    contains both `baseline` and `recovery`). Default ordering is `['baseline', 'infusion', 'recovery']`.
    Passing manual `baseline_phase='recovery', treatment_phase='baseline'` MUST raise `ValueError` citing
    the transitive precedence chain instead of inverting chronological order."""
    from ephysflow.downstream import resolve_ordered_epoch_phases

    epochs = pd.DataFrame(
        [
            {"recording_id": "B1", "epoch_id": "e1", "phase": "baseline", "start_s": 0.0, "stop_s": 10.0},
            {"recording_id": "B1", "epoch_id": "e2", "phase": "infusion", "start_s": 10.0, "stop_s": 20.0},
            {"recording_id": "B2", "epoch_id": "e1", "phase": "infusion", "start_s": 0.0, "stop_s": 10.0},
            {"recording_id": "B2", "epoch_id": "e2", "phase": "recovery", "start_s": 10.0, "stop_s": 20.0},
        ]
    )
    assert resolve_ordered_epoch_phases(epochs) == ["baseline", "infusion", "recovery"]
    # Forward non-adjacent selection is valid
    assert resolve_ordered_epoch_phases(epochs, baseline_phase="baseline", treatment_phase="recovery") == [
        "baseline",
        "recovery",
        "infusion",
    ]
    # Reversed transitive override MUST fail closed!
    with pytest.raises(ValueError, match="Chronological phase order violation"):
        resolve_ordered_epoch_phases(epochs, baseline_phase="recovery", treatment_phase="baseline")


# ===========================================================================
# Round-15 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r15_p1_resume_on_legacy_band_tables_preserves_legacy_algorithm_version_until_reprecheck(
    tmp_path: Path,
) -> None:
    """Running ONLY `ephys resume` on a legacy project copy whose `lfp_band_power.parquet` and
    `qc_precheck_manifest.json` predate v2.1 MUST keep `bundle_lock.json['lfp_band_algorithm_version'] == '2.0.0-legacy'`
    (NEVER relabeling old tables as `'2.1.0'`). Re-running `ephys precheck` then `ephys resume` upgrades the
    band tables and records `'2.1.0'`."""
    import json

    from ephysflow.core.bundle import load_canonical_bundle as _load_bundle
    from ephysflow.lfp import LFP_BAND_ALGORITHM_VERSION, LFP_BAND_INTEGRATION_ALGORITHM
    from ephysflow.provenance import full_sha256

    raw_dir = tmp_path / "raw_128"
    raw_dir.mkdir()
    proj_dir = tmp_path / "proj_legacy_128"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=12.0, n_channels=1, seed=1501)
    # Independent 128 Hz LFP file (60 Hz sine, Nyquist = 64 Hz)
    sf_lfp = 128.0
    t_lfp = np.arange(int(12.0 * sf_lfp)) / sf_lfp
    lfp_sig = (50.0 * np.sin(2.0 * np.pi * 60.0 * t_lfp)).astype(np.float32)[:, None]
    lfp_path = raw_dir / "R1_lfp.npy"
    np.save(lfp_path, lfp_sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir / "R1.npy"), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    sheet_p = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_p)
    sheets["Recordings"]["lfp_file_path"] = str(lfp_path)
    sheets["Recordings"]["lfp_file_format"] = "npy"
    sheets["Recordings"]["lfp_sampling_rate_hz"] = 128.0
    write_excel_workbook(sheet_p, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    rid = str(recs["recording_id"].iloc[0])
    lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    is_sentinel = tpl["auto_tier"].astype(str) == "empty_cohort" if "auto_tier" in tpl.columns else False
    tpl["decision"] = np.where(is_sentinel, "confirm_empty", "retain")
    tpl["reviewer"] = "DrLegacy"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)

    # Simulate a legacy v2.0.0 precheck output (old 4-column lfp_band_power + no algorithm version in precheck manifest)
    bp_pq = lay.lfp / "lfp_band_power.parquet"
    bp_csv = lay.lfp / "lfp_band_power.csv"
    legacy_bp = pd.DataFrame(
        [
            {"recording_id": rid, "channel_id": "0", "band": "high_gamma_55_90", "band_power": 1200.0, "band_power_fraction": 0.999, "total_power_1_100": 1201.0}
        ]
    )
    legacy_bp.to_parquet(bp_pq, index=False)
    legacy_bp.to_csv(bp_csv, index=False)
    legacy_sha = full_sha256(bp_pq)
    pre_mf_p = deriv / "qc_precheck_manifest.json"
    pre_mf = json.loads(pre_mf_p.read_text(encoding="utf-8"))
    pre_mf["extra"].pop("precheck_schema")
    pre_mf["extra"].pop("precheck_manifests_sha256")
    pre_mf["extra"].pop("lfp_band_algorithm_version", None)
    pre_mf["extra"].pop("lfp_band_integration_algorithm", None)
    pre_mf_p.write_text(json.dumps(pre_mf, indent=2), encoding="utf-8")

    # Resume ONLY -> MUST NOT relabel unchanged legacy table as 2.1.0!
    r_res_leg = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_res_leg.exit_code == 0, r_res_leg.output
    assert full_sha256(bp_pq) == legacy_sha
    lock_leg = json.loads((deriv / "bundle_lock.json").read_text(encoding="utf-8"))
    assert lock_leg["lfp_band_algorithm_version"] == "2.0.0-legacy"
    assert lock_leg["lfp_band_integration_algorithm"] == "legacy_half_open_trapezoid"
    assert _load_bundle(deriv, verify_hashes=True).lfp_band_algorithm_version == "2.0.0-legacy"

    # Re-run precheck + resume -> updates band table to v2.1 (NaN on 55-90 Hz) and locks version 2.1.0!
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0
    lock_new = json.loads((deriv / "bundle_lock.json").read_text(encoding="utf-8"))
    assert lock_new["lfp_band_algorithm_version"] == LFP_BAND_ALGORITHM_VERSION
    assert lock_new["lfp_band_integration_algorithm"] == LFP_BAND_INTEGRATION_ALGORITHM
    new_bp = pd.read_parquet(bp_pq)
    hg_row = new_bp.loc[new_bp["band"] == "high_gamma_55_90"].iloc[0]
    assert bool(hg_row["band_fully_covered"]) is False
    assert np.isnan(float(hg_row["band_power_fraction"]))


def test_r15_p1_single_phase_protocol_rejects_self_contrast_and_keeps_descriptive_without_treatment_flag() -> None:
    """When all recordings contain only a single phase (`infusion`), passing `--treatment-phase infusion`
    MUST fail closed (NEVER resolving `['infusion', 'infusion']` and emitting `infusion_vs_infusion`).
    Omitting `--treatment-phase` returns `['infusion']` cleanly for single-phase descriptive summaries."""
    from ephysflow.downstream import resolve_ordered_epoch_phases

    epochs = pd.DataFrame(
        [
            {"recording_id": f"R{i}", "epoch_id": "e1", "phase": "infusion", "start_s": 0.0, "stop_s": 20.0}
            for i in range(1, 7)
        ]
    )
    assert resolve_ordered_epoch_phases(epochs) == ["infusion"]
    assert resolve_ordered_epoch_phases(epochs, baseline_phase="infusion") == ["infusion"]
    with pytest.raises(ValueError, match="single phase|distinct"):
        resolve_ordered_epoch_phases(epochs, treatment_phase="infusion")
    with pytest.raises(ValueError, match="distinct"):
        resolve_ordered_epoch_phases(epochs, baseline_phase="infusion", treatment_phase="infusion")

    # SubjectInferenceEngine also blocks self-contrasts directly
    recs = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "Vehicle" if i <= 3 else "Drug"} for i in range(1, 7)]
    )
    anim = pd.DataFrame(
        [
            {"inference_unit_id": f"M{i}", "group": "Vehicle" if i <= 3 else "Drug", "analysis_label": "infusion", "rate": float(i)}
            for i in range(1, 7)
        ]
    )
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)
    with pytest.raises(ValueError, match="Self-contrast"):
        eng.paired_contrasts(anim, [("infusion", "infusion")], value_column="rate")
    with pytest.raises(ValueError, match="distinct"):
        eng.difference_in_differences(anim, pre_label="infusion", post_label="infusion", value_column="rate")


def test_r15_p2_low_rate_64hz_aperiodic_records_actual_1_32hz_range_and_never_pools_mismatched_fit_ranges() -> None:
    """For a 64 Hz LFP signal (Nyquist = 32 Hz), `fit_aperiodic_1f` MUST record `fit_lo_hz == 1.0`,
    `fit_hi_hz == 32.0`, `nyquist_hz == 32.0`, `fit_range_fully_covered == False`, and label
    `'aperiodic_1_32Hz'` (NEVER `'aperiodic_1_45Hz'`). In a mixed-rate cohort (64 Hz vs 1000 Hz),
    recordings with different fit ranges are NEVER pooled into one group comparison."""
    from scipy import signal

    from ephysflow.lfp import fit_aperiodic_1f, resolve_aperiodic_fit_labels

    rng = np.random.default_rng(1515)
    # 64 Hz 1/f-like signal -> Nyquist = 32 Hz
    sf64 = 64.0
    x64 = np.cumsum(rng.normal(0.0, 1.0, size=int(30.0 * sf64)))
    f64, p64 = signal.welch(x64, fs=sf64, nperseg=int(2.0 * sf64), noverlap=int(sf64))
    res64 = fit_aperiodic_1f(f64, p64, lo_hz=1.0, hi_hz=45.0)
    assert np.isclose(res64["fit_lo_hz"], 1.0)
    assert np.isclose(res64["fit_hi_hz"], 32.0)
    assert np.isclose(res64["nyquist_hz"], 32.0)
    assert res64["fit_range_fully_covered"] is False
    assert res64["aperiodic_fit_range"] == "aperiodic_1_32Hz"

    # 1000 Hz signal -> full 1-45 Hz coverage
    sf1000 = 1000.0
    x1000 = np.cumsum(rng.normal(0.0, 1.0, size=int(30.0 * sf1000)))
    f1000, p1000 = signal.welch(x1000, fs=sf1000, nperseg=int(2.0 * sf1000), noverlap=int(sf1000))
    res1000 = fit_aperiodic_1f(f1000, p1000, lo_hz=1.0, hi_hz=45.0)
    assert np.isclose(res1000["fit_lo_hz"], 1.0)
    assert np.isclose(res1000["fit_hi_hz"], 45.0)
    assert res1000["fit_range_fully_covered"] is True
    assert res1000["aperiodic_fit_range"] == "aperiodic_1_45Hz"

    # Mixed-rate cohort: Vehicle at 64 Hz (1-32 Hz), Drug at 1000 Hz (1-45 Hz) -> NEVER compared together!
    recs = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "Vehicle" if i < 3 else "Drug"} for i in range(6)]
    )
    ap_rows = [
        {"recording_id": f"R{i}", "channel_id": "0", **(res64 if i < 3 else res1000)}
        for i in range(6)
    ]
    ap_df = pd.DataFrame(ap_rows)
    ap_df["aperiodic_fit_range"] = resolve_aperiodic_fit_labels(ap_df)
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)
    anim_ap = eng.aggregate_to_inference_units(ap_df, label_column="aperiodic_fit_range")
    assert set(anim_ap["analysis_label"].astype(str)) == {"aperiodic_1_32Hz", "aperiodic_1_45Hz"}
    ap_stats = eng.compare_groups(anim_ap, value_column="aperiodic_exponent")
    assert ap_stats["p_value"].isna().all()
    assert (ap_stats["test_status"] != "tested").all()


def test_r15_p2_missing_project_config_allows_explicit_config_override_and_non_config_commands(
    tmp_path: Path,
) -> None:
    """When a project's `project.yaml` points to a config file that has been moved/removed:
    - `ephys status <proj>` and `ephys analyze <proj> --recipe lfp-spectral` MUST still succeed;
    - `ephys precheck <proj>` (without `--config`) MUST still fail closed;
    - `ephys precheck <proj> --config <valid_override.yaml>` MUST succeed using the override."""
    import json
    import yaml

    raw_dir = tmp_path / "raw_cfg_mv"
    raw_dir.mkdir()
    proj_dir = tmp_path / "proj_cfg_mv"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=12.0, n_channels=1, seed=1520)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")

    orig_cfg = proj_dir / "config" / "default.yaml"
    orig_cfg.parent.mkdir(parents=True, exist_ok=True)
    orig_cfg.write_text(yaml.safe_dump({"lfp": {"bands": {"alpha_8_12": [8.0, 12.0]}}}, sort_keys=False), encoding="utf-8")
    pyaml = proj_dir / "project.yaml"
    meta = yaml.safe_load(pyaml.read_text(encoding="utf-8"))
    meta["config_path"] = "config/default.yaml"
    pyaml.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        is_sentinel = tpl["auto_tier"].astype(str) == "empty_cohort" if "auto_tier" in tpl.columns else False
        tpl["decision"] = np.where(is_sentinel, "confirm_empty", "retain")
        tpl["reviewer"] = "DrCfgMove"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    # Move project config away; place a valid external override config elsewhere
    alt_cfg = tmp_path / "external_override.yaml"
    alt_cfg.write_text(yaml.safe_dump({"lfp": {"bands": {"override_band_4_12": [4.0, 12.0]}}}, sort_keys=False), encoding="utf-8")
    orig_cfg.unlink()

    # Non-config commands MUST succeed on project_dir even when project config is missing
    r_st = runner.invoke(app, ["status", str(proj_dir), "--json"])
    assert r_st.exit_code == 0, r_st.output
    assert json.loads(r_st.output)["bundle_locked"] is True

    r_an = runner.invoke(app, ["analyze", str(proj_dir), "--recipe", "lfp-spectral"])
    assert r_an.exit_code == 0, r_an.output

    # precheck WITHOUT --config still fails closed
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code != 0

    # precheck WITH valid --config override succeeds and loads the override!
    r_pre_ov = runner.invoke(app, ["precheck", str(proj_dir), "--config", str(alt_cfg)])
    assert r_pre_ov.exit_code == 0, r_pre_ov.output
    pre_mf = json.loads((deriv / "qc_precheck_manifest.json").read_text(encoding="utf-8"))
    assert "override_band_4_12" in pre_mf["config"]["lfp"]["bands"]


def test_r15_p2_group_order_rejects_unknown_group_names_while_allowing_valid_subsets() -> None:
    """Misspelled/unknown group names in `group_order` MUST raise `ValueError` (never returning 0-count
    underpowered rows), while selecting a valid subset of real cohort groups remains allowed."""
    recs = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": ("Vehicle", "Drug", "Sham")[i // 3]} for i in range(9)]
    )
    anim = pd.DataFrame(
        [
            {"inference_unit_id": f"M{i}", "group": ("Vehicle", "Drug", "Sham")[i // 3], "analysis_label": "stim", "val": float(i)}
            for i in range(9)
        ]
    )
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)

    # Valid subset of real groups works cleanly
    sub_res = eng.compare_groups(anim, value_column="val", group_order=["Vehicle", "Drug"])
    assert int(sub_res.loc[0, "n_groups"]) == 2
    assert int(sub_res.loc[0, "n_Vehicle"]) == 3
    assert int(sub_res.loc[0, "n_Drug"]) == 3
    assert sub_res.loc[0, "test_status"] == "tested"

    # Misspelled group names MUST fail closed!
    with pytest.raises(ValueError, match="unknown group"):
        eng.compare_groups(anim, value_column="val", group_order=["Vehcile", "Durg"])
    with pytest.raises(ValueError, match="unknown group"):
        eng.compare_groups(anim, value_column="val", group_order=["Vehicle", "Durg"])


# ===========================================================================
# Round-16 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r16_p1_tied_cross_recording_epoch_starts_require_explicit_phase_order_never_worksheet_row_order() -> None:
    """When `before` and `after` appear in separate recordings and both start at `0.0 s`, reversing
    Epochs worksheet row order MUST NEVER silently flip the comparison direction (`-0.402 Hz` -> `+0.402 Hz`).
    Omitting `--baseline-phase` / `--treatment-phase` MUST fail closed on both row orders; passing explicit
    phases MUST return the exact same order regardless of row order."""
    from ephysflow.downstream import resolve_ordered_epoch_phases

    ep_fwd = pd.DataFrame(
        [
            {"recording_id": f"R{i}_b", "epoch_id": "e1", "phase": "before", "start_s": 0.0, "stop_s": 10.0}
            for i in range(1, 4)
        ]
        + [
            {"recording_id": f"R{i}_a", "epoch_id": "e1", "phase": "after", "start_s": 0.0, "stop_s": 10.0}
            for i in range(1, 4)
        ]
    )
    ep_rev = ep_fwd.iloc[::-1].reset_index(drop=True)

    for df_ep in (ep_fwd, ep_rev):
        with pytest.raises(ValueError, match="Ambiguous chronological phase order"):
            resolve_ordered_epoch_phases(df_ep)
        assert resolve_ordered_epoch_phases(df_ep, baseline_phase="before", treatment_phase="after") == [
            "before",
            "after",
        ]
        assert resolve_ordered_epoch_phases(df_ep, baseline_phase="before") == ["before", "after"]
        assert resolve_ordered_epoch_phases(df_ep, treatment_phase="after") == ["before", "after"]

    # 3 tied phases starting at 0 s: specifying only baseline_phase still leaves 2 tied treatment phases -> fails closed!
    ep_3 = pd.DataFrame(
        [
            {"recording_id": "R1", "phase": "A", "start_s": 0.0, "stop_s": 10.0},
            {"recording_id": "R2", "phase": "B", "start_s": 0.0, "stop_s": 10.0},
            {"recording_id": "R3", "phase": "C", "start_s": 0.0, "stop_s": 10.0},
        ]
    )
    with pytest.raises(ValueError, match="Ambiguous chronological treatment phase"):
        resolve_ordered_epoch_phases(ep_3, baseline_phase="A")
    assert resolve_ordered_epoch_phases(ep_3, baseline_phase="A", treatment_phase="B") == ["A", "B", "C"]
    assert resolve_ordered_epoch_phases(ep_3.iloc[::-1].reset_index(drop=True), baseline_phase="A", treatment_phase="B") == [
        "A",
        "B",
        "C",
    ]


def test_r16_p2_legacy_aperiodic_without_fit_range_verifies_from_locked_bundle_or_marks_unknown(
    tmp_path: Path,
) -> None:
    """A legacy spectrum with no verified fit bounds remains unknown, even at a known Nyquist."""
    from types import SimpleNamespace

    from ephysflow.lfp import resolve_aperiodic_fit_labels

    # 1. Without bundle -> unverifiable -> 'aperiodic_range_unknown'
    legacy_ap = pd.DataFrame(
        [{"recording_id": "R1", "channel_id": "0", "method": "robust_loglog_1f", "aperiodic_offset": 1.0, "aperiodic_exponent": 1.5, "r_squared": 0.9}]
    )
    assert resolve_aperiodic_fit_labels(legacy_ap).tolist() == ["aperiodic_range_unknown"]

    # 2. Separate LFP stream with blank lfp_sampling_rate_hz & legacy band power (no nyquist_hz) -> 'aperiodic_range_unknown'
    unverifiable_bundle = SimpleNamespace(
        recordings=pd.DataFrame([{"recording_id": "R1", "sampling_rate_hz": 10000.0, "lfp_sampling_rate_hz": np.nan}]),
        lfp_source_domain=lambda rid: "LFP",
        lfp_band_power=lambda rid: pd.DataFrame([{"recording_id": rid, "band": "theta_4_8", "band_power": 1.0}]),
    )
    assert resolve_aperiodic_fit_labels(legacy_ap, bundle=unverifiable_bundle).tolist() == ["aperiodic_range_unknown"]

    # 3. A known 64 Hz sampling rate alone cannot establish which bins were fitted.
    raw_dir = tmp_path / "raw_64_leg"
    raw_dir.mkdir()
    proj_dir = tmp_path / "proj_64_leg"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=12.0, n_channels=1, seed=1601)
    rng = np.random.default_rng(1602)
    lfp64 = np.cumsum(rng.normal(0.0, 1.0, size=(int(12.0 * 64.0), 1))).astype(np.float32)
    lfp_path = raw_dir / "R1_lfp64.npy"
    np.save(lfp_path, lfp64)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir / "R1.npy"), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    recs = _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    sheet_p = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_p)
    sheets["Recordings"]["lfp_file_path"] = str(lfp_path)
    sheets["Recordings"]["lfp_file_format"] = "npy"
    sheets["Recordings"]["lfp_sampling_rate_hz"] = 64.0
    write_excel_workbook(sheet_p, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    rid = str(recs["recording_id"].iloc[0])
    lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    is_sentinel = tpl["auto_tier"].astype(str) == "empty_cohort" if "auto_tier" in tpl.columns else False
    tpl["decision"] = np.where(is_sentinel, "confirm_empty", "retain")
    tpl["reviewer"] = "DrLegacy64"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)

    # Strip v2.1 range columns from lfp_aperiodic & lfp_band_power to simulate a legacy v2.0.0 precheck
    ap_pq, ap_csv = lay.lfp / "lfp_aperiodic.parquet", lay.lfp / "lfp_aperiodic.csv"
    old_ap = pd.read_parquet(ap_pq)[["recording_id", "channel_id", "method", "aperiodic_offset", "aperiodic_exponent", "r_squared"]]
    old_ap.to_parquet(ap_pq, index=False)
    old_ap.to_csv(ap_csv, index=False)
    bp_pq, bp_csv = lay.lfp / "lfp_band_power.parquet", lay.lfp / "lfp_band_power.csv"
    old_bp = pd.read_parquet(bp_pq)[["recording_id", "channel_id", "band", "band_power", "band_power_fraction", "total_power_1_100"]]
    old_bp.to_parquet(bp_pq, index=False)
    old_bp.to_csv(bp_csv, index=False)

    import json

    # A current seal must reject these edits. Only the legacy non-PLX format
    # predating the product inventory can legitimately carry the old tables.
    rejected = runner.invoke(app, ["resume", str(proj_dir)])
    assert rejected.exit_code != 0 and "modified QC/LFP products" in str(rejected.exception)
    seal = deriv / "qc_precheck_manifest.json"
    legacy = json.loads(seal.read_text(encoding="utf-8"))
    legacy["extra"].pop("precheck_schema")
    legacy["extra"].pop("precheck_manifests_sha256")
    seal.write_text(json.dumps(legacy), encoding="utf-8")
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0
    r_spec = runner.invoke(app, ["analyze", str(proj_dir), "--recipe", "lfp-spectral"])
    assert r_spec.exit_code == 0, r_spec.output
    anim_ap = pd.read_parquet(deriv / "recipes" / "lfp-spectral" / "lfp_aperiodic_animal.parquet")
    # Legacy lfp_aperiodic lacking fit_lo_hz/fit_hi_hz cannot verify actual Welch bins -> 'aperiodic_range_unknown'
    assert set(anim_ap["analysis_label"].astype(str)) == {"aperiodic_range_unknown"}
    ap_st = pd.read_parquet(deriv / "recipes" / "lfp-spectral" / "lfp_aperiodic_statistics.parquet")
    assert ap_st.loc[0, "test_status"] == "not_estimable_unverified_fit_range"
    assert pd.isna(ap_st.loc[0, "p_value"])


# ===========================================================================
# Round-17 External Audit Regressions (EphysFlow Core)
# ===========================================================================
def test_r17_p1_unverified_aperiodic_fit_range_keeps_descriptive_values_without_inferential_p_value() -> None:
    """When legacy animals have unverifiable 1/f fit ranges (`aperiodic_range_unknown`),
    `SubjectInferenceEngine.compare_groups` MUST preserve descriptive counts/means/medians while
    refusing inferential group testing (`test_status == 'not_estimable_unverified_fit_range'`,
    `p_value = fdr_q_value = NaN`), NEVER pooling unknown ranges into a significant p-value."""
    recs = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "Vehicle" if i < 3 else "Drug"} for i in range(6)]
    )
    anim = pd.DataFrame(
        [
            {"inference_unit_id": f"M{i}", "group": "Vehicle" if i < 3 else "Drug", "analysis_label": "aperiodic_range_unknown", "aperiodic_exponent": (1.0 + 0.02 * i) if i < 3 else (2.5 + 0.02 * i)}
            for i in range(6)
        ]
    )
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)
    res = eng.compare_groups(anim, value_column="aperiodic_exponent")
    assert int(res.loc[0, "n_Vehicle"]) == 3
    assert int(res.loc[0, "n_Drug"]) == 3
    assert np.isfinite(float(res.loc[0, "mean_Vehicle"]))
    assert np.isfinite(float(res.loc[0, "mean_Drug"]))
    assert res.loc[0, "primary_test"] == "not_estimable"
    assert res.loc[0, "test_status"] == "not_estimable_unverified_fit_range"
    assert pd.isna(res.loc[0, "p_value"])
    assert pd.isna(res.loc[0, "fdr_q_value"])


def test_r17_p1_independent_headerless_lfp_npy_missing_sampling_rate_fails_closed_in_precheck(
    tmp_path: Path,
) -> None:
    """If a recording specifies an independent headerless LFP `.npy` file without `lfp_sampling_rate_hz`,
    `ephys precheck` MUST fail closed naming that recording — NEVER silently inheriting the WBC
    `sampling_rate_hz` (10 kHz) and silently dropping the animal from LFP spectral tables."""
    raw_dir = tmp_path / "raw_missing_lfp_fs"
    raw_dir.mkdir()
    proj_dir = tmp_path / "proj_missing_lfp_fs"
    _make_clean_spiking_npy(raw_dir / "R1.npy", sf=10000.0, dur_s=12.0, n_channels=1, seed=1701)
    lfp64 = np.sin(2.0 * np.pi * 6.0 * (np.arange(int(12.0 * 64.0)) / 64.0)).astype(np.float32)[:, None]
    lfp_path = raw_dir / "R1_lfp64.npy"
    np.save(lfp_path, lfp64)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir / "R1.npy"), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj_dir, sorter_name="mock_threshold")
    sheet_p = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_p)
    sheets["Recordings"]["lfp_file_path"] = str(lfp_path)
    sheets["Recordings"]["lfp_file_format"] = "npy"
    sheets["Recordings"]["lfp_sampling_rate_hz"] = ""  # Omitted!
    write_excel_workbook(sheet_p, sheets)

    r_pre = runner.invoke(app, ["precheck", str(proj_dir)])
    assert r_pre.exit_code != 0
    err_text = f"{r_pre.output}\n{r_pre.exception!r}"
    assert "lfp_sampling_rate_hz" in err_text
    assert "R1" in err_text


def test_r17_p2_three_tied_phases_reject_single_baseline_or_treatment_override_for_A_B_and_C() -> None:
    """When phases A, B, and C each start at 0.0 s in separate recordings (no precedence edges),
    specifying ONLY `baseline_phase` for ANY of A, B, or C (or ONLY `treatment_phase` for ANY of A, B, or C)
    MUST fail closed regardless of row order — NEVER auto-selecting C when `baseline_phase='B'`."""
    from ephysflow.downstream import resolve_ordered_epoch_phases

    ep_fwd = pd.DataFrame(
        [
            {"recording_id": "R1", "phase": "A", "start_s": 0.0, "stop_s": 10.0},
            {"recording_id": "R2", "phase": "B", "start_s": 0.0, "stop_s": 10.0},
            {"recording_id": "R3", "phase": "C", "start_s": 0.0, "stop_s": 10.0},
        ]
    )
    ep_rev = ep_fwd.iloc[::-1].reset_index(drop=True)

    for df_ep in (ep_fwd, ep_rev):
        with pytest.raises(ValueError, match="Ambiguous chronological phase order"):
            resolve_ordered_epoch_phases(df_ep)
        for ph in ("A", "B", "C"):
            with pytest.raises(ValueError, match="Ambiguous chronological treatment phase"):
                resolve_ordered_epoch_phases(df_ep, baseline_phase=ph)
            with pytest.raises(ValueError, match="Ambiguous chronological baseline phase"):
                resolve_ordered_epoch_phases(df_ep, treatment_phase=ph)
        # Explicit pair succeeds identically on both row orders
        assert resolve_ordered_epoch_phases(df_ep, baseline_phase="B", treatment_phase="A") == ["B", "A", "C"]
        assert resolve_ordered_epoch_phases(df_ep, baseline_phase="B", treatment_phase="C") == ["B", "C", "A"]


# ===========================================================================
# Round-18 External Audit Regressions (EphysFlow Core — 20-Item Sweep)
# ===========================================================================
def test_r18_a1_legacy_aperiodic_with_0p3s_welch_never_merges_distinct_bin_ranges() -> None:
    """With 0.3 s Welch windows on different sampling rates, actual fit bins differ (`2-44 Hz` vs
    `3.325-43.22 Hz`) even when Nyquist >= 45 Hz. Legacy tables lacking explicit fit bounds MUST
    receive `'aperiodic_range_unknown'` and `not_estimable_unverified_fit_range` (p=NaN)."""
    from ephysflow.lfp import resolve_aperiodic_fit_labels

    recs = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "Vehicle" if i < 3 else "Drug", "sampling_rate_hz": 1000.0} for i in range(6)]
    )
    legacy_ap = pd.DataFrame(
        [
            {"recording_id": f"R{i}", "channel_id": "0", "method": "robust_loglog_1f", "aperiodic_offset": 1.0 + i, "aperiodic_exponent": 1.0 if i < 3 else 2.5, "r_squared": 0.95}
            for i in range(6)
        ]
    )
    legacy_ap["aperiodic_fit_range"] = resolve_aperiodic_fit_labels(legacy_ap)
    assert set(legacy_ap["aperiodic_fit_range"]) == {"aperiodic_range_unknown"}
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)
    anim = eng.aggregate_to_inference_units(legacy_ap, label_column="aperiodic_fit_range")
    st = eng.compare_groups(anim, value_column="aperiodic_exponent")
    assert st.loc[0, "test_status"] == "not_estimable_unverified_fit_range"
    assert pd.isna(st.loc[0, "p_value"])


def test_r18_b1_b3_b4_c10_c11_inference_core_invariants() -> None:
    """Verify 5 core SubjectInferenceEngine invariants:
    - B1: Independent design refuses the same animal appearing in multiple groups;
    - B3: Passing exported `'wilcoxon_paired'` or `'nonparametric'` runs Wilcoxon (NEVER paired_t!);
    - B4: Units with 3 windows @ 1 Hz vs 1 window @ 9 Hz average to equal-weight 5.0 Hz (NEVER 3.0 Hz);
    - C10: 3-group ANOVA with zero within-group variance marks `not_estimable_zero_variance` (NEVER p=0);
    - C11: Duplicate unit rows in `aggregate_composition` never exceed 100% (1.0) and conflicting clusters fail."""
    # B1: Independent design animal overlap
    recs6 = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": "Vehicle" if i < 3 else "Drug"} for i in range(6)]
    )
    eng_ind = SubjectInferenceEngine(recs6, experimental_design="independent", minimum_n_for_test=6)
    duped_anim = pd.DataFrame(
        [
            {"inference_unit_id": f"M{i}", "group": g, "analysis_label": "stim", "val": 1.0 if g == "Vehicle" else 5.0}
            for i in range(6)
            for g in ("Vehicle", "Drug")
        ]
    )
    with pytest.raises(ValueError, match="Independent design violation"):
        eng_ind.compare_groups(duped_anim, value_column="val")
    duped_omni = pd.DataFrame(
        [
            {"inference_unit_id": f"M{i}", "group": g, "analysis_label": lv, "val": float(i + (2 if g == "Drug" else 0))}
            for i in range(6)
            for g in ("Vehicle", "Drug")
            for lv in ("t1", "t2")
        ]
    )
    with pytest.raises(ValueError, match="Independent design violation"):
        eng_ind.repeated_factor_omnibus(duped_omni, value_column="val")

    # B3: Exported primary_test names round-trip identically on 2-group paired design
    recs_p6 = pd.DataFrame(
        [{"recording_id": f"P{i}_{g}", "animal_id": f"P{i}", "group": g} for i in range(6) for g in ("Vehicle", "Drug")]
    )
    paired_tbl = pd.DataFrame(
        [
            {"inference_unit_id": f"P{i}", "group": "Vehicle", "analysis_label": "stim", "val": 1.0 + 0.1 * i}
            for i in range(6)
        ]
        + [
            {"inference_unit_id": f"P{i}", "group": "Drug", "analysis_label": "stim", "val": 2.0 + 0.3 * i}
            for i in range(6)
        ]
    )
    eng_p = SubjectInferenceEngine(recs_p6, experimental_design="paired", minimum_n_for_test=6)
    w1 = eng_p.compare_groups(paired_tbl, value_column="val", primary_test="wilcoxon")
    w2 = eng_p.compare_groups(paired_tbl, value_column="val", primary_test=str(w1.loc[0, "primary_test"]))
    w3 = eng_p.compare_groups(paired_tbl, value_column="val", primary_test="nonparametric")
    pt = eng_p.compare_groups(paired_tbl, value_column="val", primary_test="paired_t")
    assert w1.loc[0, "primary_test"] == "wilcoxon_paired"
    assert w2.loc[0, "primary_test"] == "wilcoxon_paired"
    assert w3.loc[0, "primary_test"] == "wilcoxon_paired"
    assert np.isclose(float(w1.loc[0, "p_value"]), float(w2.loc[0, "p_value"]))
    assert np.isclose(float(w1.loc[0, "p_value"]), float(w3.loc[0, "p_value"]))
    assert pt.loc[0, "primary_test"] == "paired_t"
    assert not np.isclose(float(pt.loc[0, "p_value"]), float(w1.loc[0, "p_value"]))
    with pytest.raises(ValueError, match="Unsupported primary_test"):
        eng_p.compare_groups(paired_tbl, value_column="val", primary_test="not_a_real_test")

    # B4: Equal-weight per unit across uneven sliding window counts (3 windows @ 1 Hz + 1 window @ 9 Hz -> 5.0 Hz!)
    rec1 = pd.DataFrame([{"recording_id": "R1", "animal_id": "M1", "group": "Vehicle"}])
    win_tbl = pd.DataFrame(
        [
            {"recording_id": "R1", "unit_key": "uA", "window_id": "w1", "phase": "base", "firing_rate_hz": 1.0},
            {"recording_id": "R1", "unit_key": "uA", "window_id": "w2", "phase": "base", "firing_rate_hz": 1.0},
            {"recording_id": "R1", "unit_key": "uA", "window_id": "w3", "phase": "base", "firing_rate_hz": 1.0},
            {"recording_id": "R1", "unit_key": "uB", "window_id": "w1", "phase": "base", "firing_rate_hz": 9.0},
        ]
    )
    anim_eq = SubjectInferenceEngine(rec1, experimental_design="independent").aggregate_to_inference_units(
        win_tbl, label_column="phase"
    )
    assert np.isclose(float(anim_eq.loc[0, "firing_rate_hz"]), 5.0)

    # C10: 3-group ANOVA with zero within-group variance (1,1,1 vs 2,2,2 vs 3,3,3) -> not_estimable_zero_variance!
    recs9 = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M{i}", "group": ("G1", "G2", "G3")[i // 3]} for i in range(9)]
    )
    anim9 = pd.DataFrame(
        [{"inference_unit_id": f"M{i}", "group": ("G1", "G2", "G3")[i // 3], "analysis_label": "x", "val": float(1 + i // 3)} for i in range(9)]
    )
    st9 = SubjectInferenceEngine(recs9, experimental_design="independent", minimum_n_for_test=6).compare_groups(anim9, value_column="val")
    assert st9.loc[0, "test_status"] == "not_estimable_zero_variance"
    assert pd.isna(st9.loc[0, "p_value"]) and pd.isna(st9.loc[0, "fdr_q_value"])

    # C11: Duplicate rows in aggregate_composition stay <= 1.0; conflicting clusters fail closed
    dup_u = pd.DataFrame(
        [
            {"recording_id": "R1", "unit_key": "u1", "cluster": "W1"},
            {"recording_id": "R1", "unit_key": "u1", "cluster": "W1"},
            {"recording_id": "R1", "unit_key": "u1", "cluster": "W1"},
            {"recording_id": "R1", "unit_key": "u2", "cluster": "W2"},
        ]
    )
    comp = SubjectInferenceEngine(rec1, experimental_design="independent").aggregate_composition(dup_u, cluster_column="cluster")
    assert np.allclose(comp["cluster_fraction"].to_numpy(float), [0.5, 0.5])
    assert np.isclose(float(comp["cluster_fraction"].sum()), 1.0)
    conflict_u = pd.DataFrame(
        [
            {"recording_id": "R1", "unit_key": "u1", "cluster": "W1"},
            {"recording_id": "R1", "unit_key": "u1", "cluster": "W2"},
        ]
    )
    with pytest.raises(ValueError, match="multiple"):
        SubjectInferenceEngine(rec1, experimental_design="independent").aggregate_composition(conflict_u, cluster_column="cluster")


def test_r18_b2_b5_b6_c14_c15_c16_io_contracts_events_and_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 6 I/O, contract, event, and init invariants:
    - B2: Relative `file_path='sample.npy'` in `experiment_sheet.xlsx` binds `<proj>/sample.npy` from ANY CWD;
    - B5: Misspelled `recording_id` in `Epochs` fails contract validation;
    - B6: Out-of-bounds event `25.1 s` in a `25.0 s` recording fails validation and `audit_event_overlaps`;
    - C14: Raw `.bin` with workbook column `n_channels=2` (without `num_channels`) passes `precheck`;
    - C15: Event trial table has `n_spikes / valid_duration_s == firing_rate_hz` (`valid_duration_s == response_valid_duration_s`);
    - C16: `ephys init` on `a/session.npy` and `b/session.npy` produces unique `recording_id`s."""
    import json

    from ephysflow.contracts import validate_analysis_contracts
    from ephysflow.downstream import EventEpochEngine
    from ephysflow.provenance import full_sha256

    # C16: Disambiguated recording_ids for same filename in different subdirectories
    nested = tmp_path / "nested_raw"
    (nested / "a").mkdir(parents=True)
    (nested / "b").mkdir(parents=True)
    _make_clean_spiking_npy(nested / "a" / "session.npy", sf=10000.0, dur_s=6.0, n_channels=1, seed=1801)
    _make_clean_spiking_npy(nested / "b" / "session.npy", sf=10000.0, dur_s=6.0, n_channels=1, seed=1802)
    proj_nested = tmp_path / "proj_nested"
    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(nested), "--out", str(proj_nested), "--fs", "10000"]).exit_code == 0
    recs_nested = read_excel_workbook(proj_nested / "experiment_sheet.xlsx")["Recordings"]
    assert len(recs_nested) == 2
    assert recs_nested["recording_id"].nunique() == 2
    assert set(recs_nested["recording_id"].astype(str)) == {"a__session", "b__session"}

    # B2: Relative `file_path='sample.npy'` binds project's file even when CWD has a different `sample.npy`!
    proj_rel = tmp_path / "proj_rel_raw"
    proj_rel.mkdir()
    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    _make_clean_spiking_npy(proj_rel / "sample.npy", sf=10000.0, dur_s=8.0, n_channels=1, seed=1810)
    _make_clean_spiking_npy(other_cwd / "sample.npy", sf=10000.0, dur_s=8.0, n_channels=1, seed=9999)
    proj_sha = full_sha256(proj_rel / "sample.npy")
    other_sha = full_sha256(other_cwd / "sample.npy")
    assert proj_sha != other_sha
    assert runner.invoke(app, ["init", "--raw-dir", str(proj_rel / "sample.npy"), "--out", str(proj_rel), "--fs", "10000", "--overwrite"]).exit_code == 0
    _configure_valid_sheet(proj_rel, sorter_name="mock_threshold")
    sh_rel = read_excel_workbook(proj_rel / "experiment_sheet.xlsx")
    sh_rel["Recordings"]["file_path"] = "sample.npy"  # relative to project_dir!
    write_excel_workbook(proj_rel / "experiment_sheet.xlsx", sh_rel)
    monkeypatch.chdir(other_cwd)
    r_pre_rel = runner.invoke(app, ["precheck", str(proj_rel)])
    assert r_pre_rel.exit_code == 0, r_pre_rel.output
    pre_mf = json.loads((proj_rel / "derivatives" / "qc_precheck_manifest.json").read_text(encoding="utf-8"))
    bind_sample = pre_mf["extra"]["recording_source_bindings"]["sample"]
    assert Path(bind_sample["wbc_source_path"]).resolve() == (proj_rel / "sample.npy").resolve()
    assert bind_sample["wbc_source_fingerprint"]["sha256"] == proj_sha

    # B5 & B6: Unknown epoch recording_id & out-of-bounds event fail contracts & EventEpochEngine
    rec_c = pd.DataFrame([{"recording_id": "R1", "animal_id": "M1", "group": "Vehicle", "duration_s": 25.0}])
    bad_ep = pd.DataFrame([{"recording_id": "R1x", "phase": "post", "start_s": 0.0, "stop_s": 10.0}])
    _, _, iss_ep, rep_ep = validate_analysis_contracts(rec_c, experimental_design="independent", epochs=bad_ep)
    assert not rep_ep["valid"] and "UNKNOWN_EPOCH_RECORDING" in set(iss_ep["code"])

    bad_ev = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "e1", "event_name": "stim", "event_time_s": 23.0},
            {"recording_id": "R1", "event_id": "e2", "event_name": "stim", "event_time_s": 25.1},
        ]
    )
    _, _, iss_ev, rep_ev = validate_analysis_contracts(rec_c, bad_ev, experimental_design="independent")
    assert not rep_ev["valid"] and "OUT_OF_BOUNDS_EVENT_TIME" in set(iss_ev["code"])
    clk25 = ExposureClock("R1", 25.0, domain="WBC")
    with pytest.raises(ValueError, match="out-of-bounds"):
        EventEpochEngine(clk25).audit_event_overlaps(
            bad_ev, event_name="stim", baseline_start_s=-2.0, baseline_stop_s=0.0, response_start_s=0.0, response_stop_s=2.0
        )

    # C15: Trial table n_spikes / valid_duration_s == firing_rate_hz (response window!)
    good_ev = pd.DataFrame([{"recording_id": "R1", "event_id": "e1", "event_name": "stim", "event_time_s": 10.0}])
    tr_df, _, _ = EventEpochEngine(clk25).measure_event_responses(
        {"u1": np.array([10.5])},
        good_ev,
        event_name="stim",
        pre_s=1.0,
        post_s=1.0,
        baseline_start_s=-1.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=1.0,
    )
    assert int(tr_df.loc[0, "n_spikes"]) == 1
    assert np.isclose(float(tr_df.loc[0, "valid_duration_s"]), 1.0)
    assert np.isclose(float(tr_df.loc[0, "total_valid_duration_s"]), 2.0)
    assert np.isclose(float(tr_df.loc[0, "firing_rate_hz"]), float(tr_df.loc[0, "n_spikes"]) / float(tr_df.loc[0, "valid_duration_s"]))

    # C14: Raw .bin file with template column `n_channels=2` (without `num_channels`) passes precheck
    bin_dir = tmp_path / "raw_bin"
    bin_dir.mkdir()
    rng_b = np.random.default_rng(1814)
    bin_arr = (rng_b.normal(0.0, 10.0, size=(int(6.0 * 10000), 2))).astype(np.float32)
    bin_path = bin_dir / "B1.bin"
    bin_arr.tofile(bin_path)
    proj_bin = tmp_path / "proj_bin"
    assert runner.invoke(app, ["init", "--raw-dir", str(bin_path), "--out", str(proj_bin), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj_bin, sorter_name="mock_threshold")
    sh_bin = read_excel_workbook(proj_bin / "experiment_sheet.xlsx")
    sh_bin["Recordings"]["file_format"] = "binary"
    sh_bin["Recordings"]["dtype"] = "float32"
    sh_bin["Recordings"]["n_channels"] = 2
    assert "num_channels" not in sh_bin["Recordings"].columns
    write_excel_workbook(proj_bin / "experiment_sheet.xlsx", sh_bin)
    r_bin = runner.invoke(app, ["precheck", str(proj_bin)])
    assert r_bin.exit_code == 0, r_bin.output


def test_r18_a3_b8_c9_c12_lfp_notch_auto_separate_stream_and_pac_nyquist(tmp_path: Path) -> None:
    """Verify 4 LFP signal-processing & provenance invariants:
    - B8: Separate LFP auto-notch detects 60 Hz from the LFP stream (ignoring WBC's 50 Hz mains!);
    - C9: Unquoted YAML `notch_mode: on` (bool True) and `notch_mode: auto` both activate notch;
    - A3: `compute_precheck_source_bindings` records actual opened LFP sampling rate (NEVER WBC's 10,000 Hz);
    - C12: `window_lzc_pac_states` on 64 Hz signal requesting 30-80 Hz amp band marks uncovered and emits NaN."""
    import yaml

    from ephysflow.core.bundle import compute_precheck_source_bindings
    from ephysflow.lfp import window_lzc_pac_states

    # C12: PAC / LZC Nyquist gating on 64 Hz signal (Nyquist = 32 Hz)
    rng_p = np.random.default_rng(1812)
    seg64 = [{"start_sec": 0.0, "data": rng_p.normal(0.0, 1.0, size=(int(30.0 * 64.0), 1))}]
    pac_df = window_lzc_pac_states(
        seg64,
        sf=64.0,
        window_sec=10.0,
        step_sec=5.0,
        lzc_band=(1.0, 45.0),
        pac_phase_band=(4.0, 8.0),
        pac_amp_band=(30.0, 80.0),
        edge_trim_sec=2.0,
    )
    assert not pac_df.empty
    assert (pac_df["pac_bands_fully_covered"] == False).all()
    assert (pac_df["lzc_band_fully_covered"] == False).all()
    assert pac_df["pac_mi"].isna().all()
    assert pac_df["lzc_norm_shuffle"].isna().all()
    assert np.allclose(pac_df["nyquist_hz"].to_numpy(float), 32.0)

    # A3: Separate LFP stream with blank lfp_sampling_rate_hz records actual rate (64/256 Hz), NEVER WBC 10,000 Hz
    rec_edf_like = pd.DataFrame(
        [
            {"recording_id": "E1", "file_path": str(tmp_path / "w1.npy"), "sampling_rate_hz": 10000.0, "lfp_file_path": str(tmp_path / "l1.edf"), "lfp_sampling_rate_hz": ""},
            {"recording_id": "E2", "file_path": str(tmp_path / "w2.npy"), "sampling_rate_hz": 10000.0, "lfp_file_path": str(tmp_path / "l2.edf"), "lfp_sampling_rate_hz": ""},
        ]
    )
    _, binds = compute_precheck_source_bindings(
        rec_edf_like,
        actual_stream_rates={
            "E1": {"wbc_sampling_rate_hz": 10000.0, "lfp_sampling_rate_hz": 64.0},
            "E2": {"wbc_sampling_rate_hz": 10000.0, "lfp_sampling_rate_hz": 256.0},
        },
    )
    assert binds["E1"]["lfp_stream_spec"]["sampling_rate_hz"] == "64.000000"
    assert binds["E2"]["lfp_stream_spec"]["sampling_rate_hz"] == "256.000000"

    # B8 & C9: WBC has 50 Hz mains, separate LFP has 60 Hz mains -> unquoted `notch_mode: on` and `auto` crush 58-62 Hz!
    raw_dir = tmp_path / "raw_notch"
    raw_dir.mkdir()
    sf_wbc = 10000.0
    sf_lfp = 500.0
    dur_s = 12.0
    t_wbc = np.arange(int(dur_s * sf_wbc)) / sf_wbc
    t_lfp = np.arange(int(dur_s * sf_lfp)) / sf_lfp
    rng_n = np.random.default_rng(1808)
    wbc_50 = (rng_n.normal(0.0, 5.0, size=(len(t_wbc), 1)) + 80.0 * np.sin(2.0 * np.pi * 50.0 * t_wbc)[:, None]).astype(np.float32)
    lfp_60 = (rng_n.normal(0.0, 2.0, size=(len(t_lfp), 1)) + 18.0 * np.sin(2.0 * np.pi * 60.0 * t_lfp)[:, None]).astype(np.float32)
    np.save(raw_dir / "N1.npy", wbc_50)
    np.save(raw_dir / "N1_lfp.npy", lfp_60)

    proj_n = tmp_path / "proj_notch"
    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir / "N1.npy"), "--out", str(proj_n), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj_n, sorter_name="mock_threshold")
    sh_n = read_excel_workbook(proj_n / "experiment_sheet.xlsx")
    sh_n["Recordings"]["lfp_file_path"] = str(raw_dir / "N1_lfp.npy")
    sh_n["Recordings"]["lfp_file_format"] = "npy"
    sh_n["Recordings"]["lfp_sampling_rate_hz"] = sf_lfp
    write_excel_workbook(proj_n / "experiment_sheet.xlsx", sh_n)

    def _run_with_notch_yaml(yaml_text: str) -> float:
        cfg_f = tmp_path / "notch_test.yaml"
        cfg_f.write_text(yaml_text, encoding="utf-8")
        r = runner.invoke(app, ["precheck", str(proj_n), "--config", str(cfg_f)])
        assert r.exit_code == 0, r.output
        bp = pd.read_parquet(proj_n / "derivatives" / "recordings" / "N1" / "lfp" / "lfp_band_power.parquet")
        return float(bp.loc[bp["band"] == "mains_60", "band_power"].iloc[0])

    # Unquoted `notch_mode: off` vs unquoted `notch_mode: on` (YAML bool True!) vs `notch_mode: auto`
    p_off = _run_with_notch_yaml("lfp:\n  notch_mode: off\n  bands:\n    mains_60: [58.0, 62.0]\n")
    p_on_unquoted = _run_with_notch_yaml("lfp:\n  notch_mode: on\n  bands:\n    mains_60: [58.0, 62.0]\n")
    p_auto = _run_with_notch_yaml("lfp:\n  notch_mode: auto\n  bands:\n    mains_60: [58.0, 62.0]\n")
    assert p_off > 100.0
    assert p_on_unquoted < 2.0, f"Unquoted YAML `notch_mode: on` failed to notch LFP 60 Hz (power={p_on_unquoted})"
    assert p_auto < 2.0, f"`notch_mode: auto` failed to notch LFP 60 Hz (power={p_auto})"


# ===========================================================================
# Round-19 External Audit Regressions (13 Core EphysFlow items: #1, #2, #4-#14)
# ===========================================================================


def _write_minimal_plx(path: Path, *, sf_hz: int = 1000, tick_hz: int = 40000, gap_after_10s: float = 0.0) -> None:
    """Write a valid binary Plexon `.plx` file with 2 slow channels (`WB01`, `WB02`),
    optionally inserting a physical acquisition gap of `gap_after_10s` seconds after t = 10 s."""
    import neo.rawio.plexonrawio as pr

    gh = np.zeros(1, dtype=np.dtype(pr.GlobalHeader))
    gh["MagicNumber"] = 0x58454C50  # 'PLEX'
    gh["Version"] = 105
    gh["ADFrequency"] = tick_hz
    gh["NumSlowChannels"] = 2
    gh["Year"], gh["Month"], gh["Day"] = 2026, 1, 1
    gh["WaveformFreq"] = tick_hz
    gh["BitsPerSpikeSample"] = 16
    gh["BitsPerSlowSample"] = 16
    gh["SpikeMaxMagnitudeMV"] = 5000
    gh["SlowMaxMagnitudeMV"] = 5000
    gh["SpikePreAmpGain"] = 1000

    sh = np.zeros(2, dtype=np.dtype(pr.SlowChannelHeader))
    for i, nm in enumerate((b"WB01", b"WB02")):
        sh[i]["Name"] = nm
        sh[i]["Channel"] = i
        sh[i]["ADFreq"] = sf_hz
        sh[i]["Gain"] = 1000
        sh[i]["Enabled"] = 1
        sh[i]["PreampGain"] = 1000
        sh[i]["SrcId"] = 1
        sh[i]["ChanId"] = i + 1

    # 25 seconds total in 5 chunks of 5000 samples (5 s each); insert pause after chunk 1 (t=10 s)
    rng = np.random.default_rng(1901)
    chunk_n = 5 * sf_hz
    chunks_data = [rng.integers(-500, 500, size=(chunk_n, 2), dtype=np.int16) for _ in range(5)]

    with open(path, "wb") as fh:
        fh.write(gh.tobytes())
        fh.write(sh.tobytes())
        t_cur_s = 0.0
        for ci, arr in enumerate(chunks_data):
            if ci == 2 and gap_after_10s > 0.0:
                t_cur_s += float(gap_after_10s)
            ts_ticks = int(round(t_cur_s * tick_hz))
            for ch_i in range(2):
                bh = np.zeros(1, dtype=np.dtype(pr.DataBlockHeader))
                bh["Type"] = 5
                bh["UpperByteOf5ByteTimestamp"] = (ts_ticks >> 32) & 0xFFFF
                bh["TimeStamp"] = ts_ticks & 0xFFFFFFFF
                bh["Channel"] = ch_i
                bh["NumberOfWaveforms"] = 1
                bh["NumberOfWordsInWaveform"] = chunk_n
                fh.write(bh.tobytes())
                fh.write(arr[:, ch_i].tobytes())
            t_cur_s += chunk_n / float(sf_hz)


def test_r19_1_2_discontinuous_plx_and_multisegment_recordings_fail_closed(tmp_path: Path) -> None:
    """(#1) Paused Plexon `.plx` file (5 s gap after 10 s) MUST fail closed instead of flattening timestamps;
    (#2) Multi-segment recordings (e.g., 25 s + 35 s Open Ephys segments) MUST fail closed instead of locking only seg 0;
    Explicit non-uniform time vectors also fail closed."""
    import spikeinterface as si

    from ephysflow.io import _validate_recording_timeline, open_stream_recording

    # #1: Continuous .plx opens cleanly; identical .plx with 5 s pause after 10 s fails closed!
    plx_cont = tmp_path / "continuous.plx"
    plx_gap = tmp_path / "paused_5s.plx"
    _write_minimal_plx(plx_cont, sf_hz=1000, gap_after_10s=0.0)
    _write_minimal_plx(plx_gap, sf_hz=1000, gap_after_10s=5.0)

    rec_ok = open_stream_recording(plx_cont, stream_domain="WBC")
    assert rec_ok.get_num_frames(segment_index=0) == 25000

    with pytest.raises(ValueError, match="acquisition gap/discontinuity"):
        open_stream_recording(plx_gap, stream_domain="WBC")

    # #2: Multi-segment recording (25 s + 35 s) MUST fail closed instead of silently dropping segment 1!
    seg1 = np.zeros((2500, 2), dtype=np.float32)
    seg2 = np.zeros((3500, 2), dtype=np.float32)
    multi_rec = si.NumpyRecording([seg1, seg2], sampling_frequency=100.0, channel_ids=["WB01", "WB02"])
    with pytest.raises(ValueError, match="multi-segment recording detected"):
        _validate_recording_timeline(multi_rec, tmp_path / "openephys_2seg", "openephys")

    # Explicit non-uniform / gapped time vector also fails closed
    single_rec = si.NumpyRecording([np.zeros((200, 1), dtype=np.float32)], sampling_frequency=100.0, channel_ids=["WB01"])
    gapped_times = np.arange(200, dtype=float) / 100.0
    gapped_times[100:] += 5.0
    single_rec.set_times(gapped_times, segment_index=0)
    with pytest.raises(ValueError, match="discontinuous or non-uniform sample timestamps"):
        _validate_recording_timeline(single_rec, tmp_path / "gapped_tv.npy", "npy")


def test_r19_4_atomic_cohort_review_failure_leaves_prior_recordings_untouched(tmp_path: Path) -> None:
    """(#4) When `ephys resume --review-csv` fails on a later recording (e.g., missing reviewer on rec 2),
    recording 1's review outputs MUST NOT be persisted to disk, so a subsequent `ephys resume` cannot
    lock recording 1 with stale/partial decisions from the failed run."""
    import json

    raw_dir = tmp_path / "raw_atomic_rev"
    raw_dir.mkdir()
    for i in range(2):
        _make_clean_spiking_npy(raw_dir / f"R{i + 1}.npy", dur_s=12.0, sf=10000.0, seed=1904 + i)

    proj = tmp_path / "proj_atomic_rev"
    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj, sorter_name="mock_threshold")
    assert runner.invoke(app, ["precheck", str(proj)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj)]).exit_code == 0

    deriv = proj / "derivatives"
    lay1 = RecordingLayout(deriv, "R1", sorting_mode="per_channel", sorter="mock_threshold")
    lay2 = RecordingLayout(deriv, "R2", sorting_mode="per_channel", sorter="mock_threshold")
    tpl1 = pd.read_csv(lay1.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl2 = pd.read_csv(lay2.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl1["recording_id"] = "R1"
    tpl1["decision"] = "excluded"
    tpl1["reviewer"] = "DrAlice"
    tpl2["recording_id"] = "R2"
    tpl2["decision"] = "retain"
    tpl2["reviewer"] = ""  # Invalid: blank reviewer on recording 2!

    bad_cohort_csv = tmp_path / "bad_cohort_review.csv"
    pd.concat([tpl1, tpl2], ignore_index=True).to_csv(bad_cohort_csv, index=False)

    res_fail = runner.invoke(app, ["resume", str(proj), "--review-csv", str(bad_cohort_csv)])
    assert res_fail.exit_code != 0

    # Recording 1 MUST remain completely un-mutated!
    assert not (lay1.review / "curated_sua_units.parquet").exists()
    assert not (lay1.review / "curation_overrides.csv").exists()
    assert not (lay1.review / "_staged_from_cohort_review.csv").exists()
    st1 = json.loads((lay1.review / "curation_status.json").read_text(encoding="utf-8"))
    assert st1["manual_curation_complete"] is False

    # A subsequent bare `ephys resume` still fails closed rather than locking R1 with 0 units!
    res_bare = runner.invoke(app, ["resume", str(proj)])
    assert res_bare.exit_code != 0


def test_r19_5_causal_auto_notch_ignores_post_stimulus_mains(tmp_path: Path) -> None:
    """(#5) With `notch_mode: auto`, two recordings identical before t=8 s (clean theta, no 60 Hz)
    that differ ONLY in post-stimulus 60 Hz mains MUST emit identical pre-onset phase at t=8 s."""
    sf_lfp = 1000.0
    dur_s = 16.0
    t = np.arange(int(dur_s * sf_lfp)) / sf_lfp
    rng = np.random.default_rng(1905)
    base_sig = 30.0 * np.sin(2.0 * np.pi * 6.0 * t + 0.4) + rng.normal(0.0, 1.5, size=t.size)
    sig_clean = np.column_stack([base_sig, base_sig * 0.8 + 0.5]).astype(np.float32)
    sig_post60 = sig_clean.copy()
    post_mask = t >= 8.0
    sig_post60[post_mask, :] += (45.0 * np.sin(2.0 * np.pi * 60.0 * t[post_mask]))[:, None]

    cfg_p = tmp_path / "auto_notch.yaml"
    cfg_p.write_text("lfp:\n  notch_mode: auto\n", encoding="utf-8")

    phases_out = []
    runner = CliRunner()
    for tag, arr in (("clean", sig_clean), ("post60", sig_post60)):
        raw_d = tmp_path / f"raw_{tag}"
        raw_d.mkdir()
        np.save(raw_d / "S1.npy", arr)
        proj_d = tmp_path / f"proj_{tag}"
        assert runner.invoke(app, ["init", "--raw-dir", str(raw_d), "--out", str(proj_d), "--fs", str(int(sf_lfp))]).exit_code == 0
        _configure_valid_sheet(proj_d, sorter_name="mock_threshold")
        sh = read_excel_workbook(proj_d / "experiment_sheet.xlsx")
        sh["Events"] = pd.DataFrame(
            [{"recording_id": "S1", "event_id": "ev_01", "event_name": "stim", "event_time_s": 8.0}]
        )
        write_excel_workbook(proj_d / "experiment_sheet.xlsx", sh)
        r = runner.invoke(app, ["precheck", str(proj_d), "--config", str(cfg_p)])
        assert r.exit_code == 0, r.output
        ph = pd.read_parquet(proj_d / "derivatives" / "recordings" / "S1" / "lfp" / "event_pre_onset_phases.parquet")
        phases_out.append(ph.sort_values("channel_id")["phase_rad"].to_numpy(float))

    assert np.all(np.isfinite(phases_out[0]))
    assert np.allclose(phases_out[0], phases_out[1], rtol=0.0, atol=1e-9), (
        f"Post-stimulus 60 Hz leaked into pre-onset phase under notch_mode: auto: {phases_out[0]} vs {phases_out[1]}"
    )


def test_r19_6_9_13_inference_cohort_registry_entity_priority_and_na_null_ids(tmp_path: Path) -> None:
    """(#6) `SubjectInferenceEngine` rejects fake/unknown animal IDs absent from `self.recordings`;
    (#9) Adding `channel_id` to a unit table preserves unit-level equal-weight averaging (unit_key priority);
    (#13) `read_table` preserves literal `'NA'` and `'NULL'` text IDs on CSV readback."""
    recs = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M0{i}", "group": "Vehicle" if i <= 3 else "Drug"} for i in range(1, 7)]
    )
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)

    # #6: Unknown animal ID (`M01_run2`) injected into inference_table MUST fail closed!
    forged_inf = pd.DataFrame(
        [
            {"inference_unit_id": f"M0{i}", "group": "Vehicle" if i <= 3 else "Drug", "analysis_label": "stim", "val": float(i)}
            for i in range(1, 7)
        ]
        + [{"inference_unit_id": "M01_run2", "group": "Vehicle", "analysis_label": "stim", "val": 1.0}]
    )
    with pytest.raises(ValueError, match="unknown inference_unit_id"):
        eng.compare_groups(forged_inf, value_column="val")
    with pytest.raises(ValueError, match="unknown inference_unit_id"):
        eng.repeated_factor_omnibus(forged_inf, value_column="val")

    # #9: Adding `channel_id` column to unit table (0, 0, 12 Hz; two on WB01, one on WB02) MUST keep mean=4.0 Hz!
    unit_only = pd.DataFrame(
        [
            {"recording_id": "R1", "unit_key": "u1", "rate_hz": 0.0},
            {"recording_id": "R1", "unit_key": "u2", "rate_hz": 0.0},
            {"recording_id": "R1", "unit_key": "u3", "rate_hz": 12.0},
        ]
    )
    unit_with_ch = unit_only.assign(channel_id=["WB01", "WB01", "WB02"])
    a_no_ch = eng.aggregate_to_inference_units(unit_only)
    a_with_ch = eng.aggregate_to_inference_units(unit_with_ch)
    assert np.isclose(float(a_no_ch.loc[0, "rate_hz"]), 4.0)
    assert np.isclose(float(a_with_ch.loc[0, "rate_hz"]), 4.0)

    # #13: Literal "NA" and "NULL" animal IDs survive CSV round-trip via `read_table`!
    from ephysflow.contracts import read_table

    csv_p = tmp_path / "na_null_recordings.csv"
    pd.DataFrame(
        [
            {"recording_id": "R1", "animal_id": "NA", "group": "Vehicle", "val": 1.5},
            {"recording_id": "R2", "animal_id": "NULL", "group": "Drug", "val": np.nan},
        ]
    ).to_csv(csv_p, index=False)
    back = read_table(csv_p)
    assert back["animal_id"].tolist() == ["NA", "NULL"]
    assert pd.isna(back.loc[1, "val"])


def test_r19_7_8_10_sorting_qc_presence_ratio_clean_snr_and_strict_thresholds() -> None:
    """(#7) Long masked gap does NOT deflate `presence_ratio` (computed over clean observable time);
    (#8) SNR noise MAD reads strictly from clean `analysis_spans` (masked [0, 10) zeros cannot inflate SNR);
    (#10) `amplitude_cutoff`, `isolation_distance`, and `l_ratio` are computed and enforced in `strict_sua`."""
    import spikeinterface as si

    from ephysflow.sorting import _compute_unit_metrics_and_templates

    sf = 10000.0
    rng = np.random.default_rng(1907)
    tpl = -120.0 * np.exp(-0.5 * ((np.arange(-10, 21) - 0.0) / 1.8) ** 2) + 35.0 * np.exp(-0.5 * ((np.arange(-10, 21) - 6.0) / 3.0) ** 2)

    # #7: 360 s clean exposure split across [0, 180) and [900, 1080) with 360 uniform spikes -> presence_ratio == 1.0!
    dur_split = 1080.0
    # Use lightweight low-sf wave_recording for speed in presence_ratio check (1000 Hz)
    sf_p = 1000.0
    sig_p = rng.normal(0.0, 8.0, size=(int(dur_split * sf_p), 1)).astype(np.float32)
    sp_split = np.concatenate([np.linspace(0.5, 179.5, 180), np.linspace(900.5, 1079.5, 180)])
    rec_p = si.NumpyRecording([sig_p], sampling_frequency=sf_p, channel_ids=["WB01"])
    m_split, _, _ = _compute_unit_metrics_and_templates(
        recording_id="Rsplit",
        sorting_mode="per_channel",
        sorter_name="mock_threshold",
        mask_key="ch0",
        channel_ids=["WB01"],
        wave_recording=rec_p,
        unit_spikes_s={"0": sp_split},
        analysis_spans=[(0.0, 180.0), (900.0, 1080.0)],
        curation_cfg={"presence_bin_sec": 60.0},
    )
    assert np.isclose(float(m_split.loc[0, "presence_ratio"]), 1.0)

    # #8 & #10: Clean [10, 40) identical while masked [0, 10) is toggled between noise vs zeros -> identical SNR!
    n_f = int(40.0 * sf)
    base_tr = rng.normal(0.0, 10.0, size=(n_f, 1)).astype(np.float32)
    sp_times = np.linspace(10.5, 39.5, 120)
    for t_sp in sp_times:
        f_sp = int(round(t_sp * sf))
        base_tr[f_sp - 10 : f_sp + 21, 0] += tpl.astype(np.float32)
    zero_prefix_tr = base_tr.copy()
    zero_prefix_tr[: int(10.0 * sf), :] = 0.0

    rec_noisy_pref = si.NumpyRecording([base_tr], sampling_frequency=sf, channel_ids=["WB01"])
    rec_zero_pref = si.NumpyRecording([zero_prefix_tr], sampling_frequency=sf, channel_ids=["WB01"])
    clean_spans = [(10.0, 40.0)]
    base_cur = {
        "min_spikes": 50,
        "strict_min_snr": 3.0,
        "strict_max_isi_violation_ratio": 0.01,
        "strict_min_presence_ratio": 0.5,
        "strict_max_amplitude_cutoff": 0.1,
        "strict_min_isolation_distance": 20.0,
        "strict_max_l_ratio": 0.2,
    }
    m_a, _, _ = _compute_unit_metrics_and_templates(
        recording_id="R8a", sorting_mode="per_channel", sorter_name="mock_threshold",
        mask_key="ch0", channel_ids=["WB01"], wave_recording=rec_noisy_pref,
        unit_spikes_s={"0": sp_times}, analysis_spans=clean_spans, curation_cfg=base_cur,
    )
    m_b, _, _ = _compute_unit_metrics_and_templates(
        recording_id="R8b", sorting_mode="per_channel", sorter_name="mock_threshold",
        mask_key="ch0", channel_ids=["WB01"], wave_recording=rec_zero_pref,
        unit_spikes_s={"0": sp_times}, analysis_spans=clean_spans, curation_cfg=base_cur,
    )
    assert np.isclose(float(m_a.loc[0, "snr"]), float(m_b.loc[0, "snr"]), rtol=1e-9)

    # #10: All 3 columns exist, are finite, pass default strict_sua, and tightening each downgrades strict_sua!
    for col in ("amplitude_cutoff", "isolation_distance", "l_ratio"):
        assert col in m_a.columns and np.isfinite(float(m_a.loc[0, col]))
    assert str(m_a.loc[0, "auto_tier"]) == "strict_sua"

    for tight_key, tight_val in (
        ("strict_min_isolation_distance", 1e9),
        ("strict_max_l_ratio", -1e-6),
        ("strict_max_amplitude_cutoff", -1e-6),
    ):
        m_t, _, _ = _compute_unit_metrics_and_templates(
            recording_id="R10", sorting_mode="per_channel", sorter_name="mock_threshold",
            mask_key="ch0", channel_ids=["WB01"], wave_recording=rec_noisy_pref,
            unit_spikes_s={"0": sp_times}, analysis_spans=clean_spans,
            curation_cfg={**base_cur, tight_key: tight_val},
        )
        assert str(m_t.loc[0, "auto_tier"]) != "strict_sua", (
            f"Tightening {tight_key}={tight_val} failed to gate strict_sua!"
        )


def test_r19_11_12_14_epoch_bounds_numpy_trapezoid_and_methods_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """(#11) Out-of-bounds epoch [27, 32) on a 25 s recording fails closed in contract validation & precheck;
    (#12) `_integrate_psd_interval` works when `np.trapezoid` is absent (NumPy 1.26 compatibility);
    (#14) `methods_draft.md` prints the locked `boundary_exclusion_ms` (e.g. 75 ms), not hardcoded 20 ms."""
    from ephysflow.contracts import validate_analysis_contracts
    from ephysflow.lfp import integrate_psd_interval

    # #12: NumPy 1.26 compatibility (when np.trapezoid does not exist -> falls back to np.trapz)
    monkeypatch.setattr(np, "trapezoid", None, raising=False)
    freqs = np.linspace(0.0, 100.0, 201)
    psd = np.ones_like(freqs) * 2.0
    assert np.isclose(integrate_psd_interval(freqs, psd, 4.0, 12.0), 16.0)
    monkeypatch.undo()

    # #11: Out-of-bounds epoch [27, 32) on a 25 s recording rejected in contract validation & precheck!
    rec_c = pd.DataFrame([{"recording_id": "R1", "animal_id": "M1", "group": "Vehicle", "duration_s": 25.0}])
    bad_ep = pd.DataFrame([{"recording_id": "R1", "phase": "post", "start_s": 27.0, "stop_s": 32.0}])
    _, _, iss_ep, rep_ep = validate_analysis_contracts(rec_c, None, experimental_design="independent", epochs=bad_ep)
    assert not rep_ep["valid"] and "OUT_OF_BOUNDS_EPOCH_WINDOW" in set(iss_ep["code"])

    raw_d = tmp_path / "raw_ep_guard"
    raw_d.mkdir()
    _make_clean_spiking_npy(raw_d / "R1.npy", dur_s=16.0, sf=10000.0, seed=1911)
    proj_d = tmp_path / "proj_ep_guard"
    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_d), "--out", str(proj_d), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj_d, sorter_name="mock_threshold")
    sh = read_excel_workbook(proj_d / "experiment_sheet.xlsx")
    sh["Epochs"] = pd.DataFrame([{"recording_id": "R1", "phase": "oob", "start_s": 18.0, "stop_s": 22.0}])
    write_excel_workbook(proj_d / "experiment_sheet.xlsx", sh)
    r_oob = runner.invoke(app, ["precheck", str(proj_d)])
    assert r_oob.exit_code != 0

    # #14: Fix epoch to valid [0, 16) and run with boundary_exclusion_ms=75 -> methods_draft.md reports "75 ms"!
    sh["Epochs"] = pd.DataFrame([{"recording_id": "R1", "phase": "baseline", "start_s": 0.0, "stop_s": 16.0}])
    write_excel_workbook(proj_d / "experiment_sheet.xlsx", sh)
    cfg_75 = tmp_path / "guard75.yaml"
    cfg_75.write_text("sorting:\n  boundary_exclusion_ms: 75.0\n", encoding="utf-8")
    assert runner.invoke(app, ["precheck", str(proj_d), "--config", str(cfg_75)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_d), "--config", str(cfg_75)]).exit_code == 0
    lay1 = RecordingLayout(proj_d / "derivatives", "R1", sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay1.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl["decision"] = np.where(tpl["unit_key"].astype(str).str.startswith("__"), "confirm_empty", "retain")
    tpl["reviewer"] = "DrGuard75"
    tpl.to_csv(lay1.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_d), "--config", str(cfg_75)]).exit_code == 0
    assert runner.invoke(app, ["report", str(proj_d)]).exit_code == 0
    methods_txt = (proj_d / "derivatives" / "methods_draft.md").read_text(encoding="utf-8")
    assert "75 ms segment-boundary guard" in methods_txt
    assert "20 ms segment-boundary guard" not in methods_txt


# ===========================================================================
# Round-20 External Audit Regressions (#1-#6, #9, #10 Core EphysFlow items)
# ===========================================================================


def _write_minimal_openephys_legacy(
    root: Path,
    *,
    sf_hz: int = 1024,
    n_blocks: int = 25,
    gap_after_block: int | None = None,
    gap_seconds: float = 5.0,
) -> Path:
    """Write a minimal valid single-segment Open Ephys legacy (`.continuous`) folder with 2 channels."""
    import neo.rawio.openephysrawio as oer

    root.mkdir(parents=True, exist_ok=True)
    rec_sz = int(oer.RECORD_SIZE)  # 1024 samples per block
    rng = np.random.default_rng(2002)
    for ch_num in (1, 2):
        hdr_txt = (
            "header.format = 'Open Ephys Data Format';\n"
            "header.version = 0.4;\n"
            f"header.header_bytes = {oer.HEADER_SIZE};\n"
            f"header.sampleRate = {sf_hz};\n"
            "header.blockLength = 1024;\n"
            "header.bufferSize = 1024;\n"
            "header.bitVolts = 0.195;\n"
            f"header.channel = 'CH{ch_num}';\n"
            "header.channelType = 'Headstage Channel';\n"
            "header.date_created = '1-Jan-2026 000000';\n"
        )
        hdr_bytes = hdr_txt.encode("ascii").ljust(oer.HEADER_SIZE, b" ")
        blocks = np.zeros(n_blocks, dtype=oer.continuous_dtype)
        cur_ts = 0
        for bi in range(n_blocks):
            if gap_after_block is not None and bi == gap_after_block:
                cur_ts += int(round(gap_seconds * sf_hz))
            blocks[bi]["timestamp"] = cur_ts
            blocks[bi]["nb_sample"] = rec_sz
            blocks[bi]["rec_num"] = 0
            blocks[bi]["samples"] = rng.integers(-400, 400, size=rec_sz, dtype=np.int16).astype(">i2")
            blocks[bi]["markers"] = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 255], dtype=np.uint8)
            cur_ts += rec_sz
        (root / f"100_CH{ch_num}.continuous").write_bytes(hdr_bytes + blocks.tobytes())
    return root


def _write_minimal_openephys_binary(
    root: Path,
    *,
    sf_hz: float = 1000.0,
    dur_s: float = 25.0,
    gap_after_10s: float = 0.0,
    gap_in_sample_numbers: bool = False,
) -> Path:
    """Write a minimal valid single-segment Open Ephys binary recording (`structure.oebin` + `continuous.dat`)."""
    import json

    rec_dir = root / "Record Node 101" / "experiment1" / "recording1"
    stream_name = "Rhythm_FPGA-100.0"
    cont_dir = rec_dir / "continuous" / stream_name
    cont_dir.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(dur_s * sf_hz))
    rng = np.random.default_rng(2002)
    raw_i16 = rng.integers(-400, 400, size=(n_frames, 2), dtype=np.int16)
    raw_i16.tofile(cont_dir / "continuous.dat")

    ts = np.arange(n_frames, dtype=np.float64) / sf_hz
    sn = np.arange(n_frames, dtype=np.int64)
    split_i = int(round(10.0 * sf_hz))
    if gap_after_10s > 0.0:
        ts[split_i:] += float(gap_after_10s)
        if gap_in_sample_numbers:
            sn[split_i:] += int(round(gap_after_10s * sf_hz))
    np.save(cont_dir / "timestamps.npy", ts)
    np.save(cont_dir / "sample_numbers.npy", sn)

    oebin = {
        "GUI version": "0.6.4",
        "continuous": [
            {
                "folder_name": f"{stream_name}/",
                "sample_rate": float(sf_hz),
                "source_processor_name": "Rhythm FPGA",
                "source_processor_id": 100,
                "stream_name": stream_name,
                "recorded_processor": "Record Node",
                "recorded_processor_id": 101,
                "num_channels": 2,
                "channels": [
                    {"channel_name": "CH1", "description": "Headstage", "identifier": "ch1", "history": "", "bit_volts": 0.195, "units": "uV"},
                    {"channel_name": "CH2", "description": "Headstage", "identifier": "ch2", "history": "", "bit_volts": 0.195, "units": "uV"},
                ],
            }
        ],
        "events": [],
        "spikes": [],
    }
    (rec_dir / "structure.oebin").write_text(json.dumps(oebin, indent=2), encoding="utf-8")
    return root


def _write_plx_many_micro_gaps(
    path: Path, *, sf_hz: int = 10000, tick_hz: int = 40000, n_blocks: int = 500, gap_per_block_s: float = 0.001
) -> None:
    """Write a 25 s 10 kHz `.plx` file split into `n_blocks` blocks with `gap_per_block_s` gap at each boundary."""
    import neo.rawio.plexonrawio as pr

    gh = np.zeros(1, dtype=np.dtype(pr.GlobalHeader))
    gh["MagicNumber"] = 0x58454C50
    gh["Version"] = 105
    gh["ADFrequency"] = tick_hz
    gh["NumSlowChannels"] = 2
    gh["Year"], gh["Month"], gh["Day"] = 2026, 1, 1
    gh["WaveformFreq"] = tick_hz
    gh["BitsPerSpikeSample"] = 16
    gh["BitsPerSlowSample"] = 16
    gh["SpikeMaxMagnitudeMV"] = 5000
    gh["SlowMaxMagnitudeMV"] = 5000
    gh["SpikePreAmpGain"] = 1000

    sh = np.zeros(2, dtype=np.dtype(pr.SlowChannelHeader))
    for i, nm in enumerate((b"WB01", b"WB02")):
        sh[i]["Name"] = nm
        sh[i]["Channel"] = i
        sh[i]["ADFreq"] = sf_hz
        sh[i]["Gain"] = 1000
        sh[i]["Enabled"] = 1
        sh[i]["PreampGain"] = 1000
        sh[i]["SrcId"] = 1
        sh[i]["ChanId"] = i + 1

    chunk_n = int(round(25.0 * sf_hz / n_blocks))
    rng = np.random.default_rng(2003)
    with open(path, "wb") as fh:
        fh.write(gh.tobytes())
        fh.write(sh.tobytes())
        t_cur_s = 0.0
        for bi in range(n_blocks):
            if bi > 0:
                t_cur_s += float(gap_per_block_s)
            ts_ticks = int(round(t_cur_s * tick_hz))
            arr = rng.integers(-300, 300, size=(chunk_n, 2), dtype=np.int16)
            for ch_i in range(2):
                bh = np.zeros(1, dtype=np.dtype(pr.DataBlockHeader))
                bh["Type"] = 5
                bh["UpperByteOf5ByteTimestamp"] = (ts_ticks >> 32) & 0xFFFF
                bh["TimeStamp"] = ts_ticks & 0xFFFFFFFF
                bh["Channel"] = ch_i
                bh["NumberOfWaveforms"] = 1
                bh["NumberOfWordsInWaveform"] = chunk_n
                fh.write(bh.tobytes())
                fh.write(arr[:, ch_i].tobytes())
            t_cur_s += chunk_n / float(sf_hz)


def test_r20_1_whitespace_animal_id_rejected_in_inference_core() -> None:
    """(#1) Trailing/leading whitespace in `inference_unit_id` (e.g. `'M01'` + `'M01 '`) MUST NOT
    bypass duplicate-row detection or double biological N in `SubjectInferenceEngine`."""
    from ephysflow.downstream.inference import assert_inference_unit_table

    recs = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M0{i}", "group": "Vehicle" if i <= 3 else "Drug"} for i in range(1, 7)]
    )
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)
    base_rows = [
        {"inference_unit_id": f"M0{i}", "group": "Vehicle" if i <= 3 else "Drug", "analysis_label": "stim", "val": 1.0 if i <= 3 else 4.0}
        for i in range(1, 7)
    ]
    ws_duped = pd.DataFrame(
        base_rows + [{**r, "inference_unit_id": r["inference_unit_id"] + " "} for r in base_rows]
    )
    with pytest.raises(ValueError, match="duplicate rows"):
        assert_inference_unit_table(ws_duped)
    with pytest.raises(ValueError, match="duplicate rows"):
        eng.compare_groups(ws_duped, value_column="val")


def test_r20_2_3_10_openephys_gap_plx_cumulative_drift_and_truncated_binary(tmp_path: Path) -> None:
    """(#2) Open Ephys single-segment internal 5 s timestamp jump (BOTH legacy `.continuous` AND binary
    `timestamps.npy`/`sample_numbers.npy`) MUST fail closed;
    (#3) PLX cumulative micro-gaps (499 x 1 ms = 499 ms, and 500 x 0.2 ms = 100 ms) MUST fail closed;
    (#10) Raw binary file with trailing partial frame (2,000,004 bytes for 2-ch float32) MUST fail closed."""
    from types import SimpleNamespace

    from ephysflow.io import _validate_openephys_single_segment_timestamps, open_stream_recording

    # #2a: Open Ephys legacy `.continuous` continuous vs 5 s internal timestamp jump via `open_stream_recording`!
    oe_leg_ok = _write_minimal_openephys_legacy(tmp_path / "oe_leg_cont", sf_hz=1024, n_blocks=25, gap_after_block=None)
    oe_leg_gap = _write_minimal_openephys_legacy(
        tmp_path / "oe_leg_gap5s", sf_hz=1024, n_blocks=25, gap_after_block=10, gap_seconds=5.0
    )
    rec_leg_ok = open_stream_recording(oe_leg_ok, file_format="openephys", stream_domain="WBC")
    assert rec_leg_ok.get_num_frames(segment_index=0) == 25 * 1024
    with pytest.raises(ValueError, match="timestamp gap|discontinuous"):
        open_stream_recording(oe_leg_gap, file_format="openephys", stream_domain="WBC")

    # #2b: Open Ephys binary (`structure.oebin` + `timestamps.npy` / `sample_numbers.npy`) single-segment jump!
    oe_ok = _write_minimal_openephys_binary(tmp_path / "oe_cont", sf_hz=1000.0, dur_s=25.0, gap_after_10s=0.0)
    oe_gap_ts = _write_minimal_openephys_binary(tmp_path / "oe_gap_ts", sf_hz=1000.0, dur_s=25.0, gap_after_10s=5.0)
    oe_gap_sn = _write_minimal_openephys_binary(
        tmp_path / "oe_gap_sn", sf_hz=1000.0, dur_s=25.0, gap_after_10s=5.0, gap_in_sample_numbers=True
    )

    def _mock_oeb_rec(root_dir: Path) -> tuple[Any, Any]:
        raw_dat = root_dir / "Record Node 101" / "experiment1" / "recording1" / "continuous" / "Rhythm_FPGA-100.0" / "continuous.dat"
        neo_r = SimpleNamespace(_sig_streams={0: {0: {0: {"stream_name": "Rhythm_FPGA-100.0", "raw_filename": str(raw_dat)}}}})
        rec_m = SimpleNamespace(
            block_index=0,
            stream_name="Rhythm_FPGA-100.0",
            stream_id="0",
            get_num_frames=lambda segment_index=0: 25000,
        )
        return rec_m, neo_r

    rec_m_ok, neo_ok = _mock_oeb_rec(oe_ok)
    _validate_openephys_single_segment_timestamps(rec_m_ok, neo_ok, oe_ok, 1000.0)
    rec_m_ts, neo_ts = _mock_oeb_rec(oe_gap_ts)
    with pytest.raises(ValueError, match="timestamp jump|discontinuity"):
        _validate_openephys_single_segment_timestamps(rec_m_ts, neo_ts, oe_gap_ts, 1000.0)
    rec_m_sn, neo_sn = _mock_oeb_rec(oe_gap_sn)
    with pytest.raises(ValueError, match="sample_numbers.npy|discontinuity"):
        _validate_openephys_single_segment_timestamps(rec_m_sn, neo_sn, oe_gap_sn, 1000.0)

    # #3: PLX 499 x 1 ms gaps (499 ms cumulative) & 500 x 0.2 ms micro-gaps (100 ms cumulative) BOTH rejected!
    plx_1ms = tmp_path / "plx_499x1ms.plx"
    plx_02ms = tmp_path / "plx_500x02ms.plx"
    _write_plx_many_micro_gaps(plx_1ms, sf_hz=10000, n_blocks=500, gap_per_block_s=0.001)
    _write_plx_many_micro_gaps(plx_02ms, sf_hz=10000, n_blocks=500, gap_per_block_s=0.0002)
    with pytest.raises(ValueError, match="acquisition gap|cumulative timestamp drift"):
        open_stream_recording(plx_1ms, stream_domain="WBC")
    with pytest.raises(ValueError, match="cumulative timestamp drift|acquisition gap"):
        open_stream_recording(plx_02ms, stream_domain="WBC")

    # #10: Raw binary exact multiple of frame_bytes (8) passes; +4 trailing bytes fails closed!
    good_bin = tmp_path / "good_2ch_f32.bin"
    trunc_bin = tmp_path / "trunc_2ch_f32.bin"
    payload = np.zeros((250000, 2), dtype=np.float32).tobytes()
    assert len(payload) == 2_000_000
    good_bin.write_bytes(payload)
    trunc_bin.write_bytes(payload + b"\x00\x00\x00\x00")

    rec_bin = open_stream_recording(good_bin, file_format="binary", sampling_rate_hz=10000.0, num_channels=2, dtype="float32")
    assert rec_bin.get_num_frames(segment_index=0) == 250000
    with pytest.raises(ValueError, match="not an integer multiple of frame size"):
        open_stream_recording(trunc_bin, file_format="binary", sampling_rate_hz=10000.0, num_channels=2, dtype="float32")


def test_r20_4_resume_rolls_back_reviews_when_bundle_freeze_fails(tmp_path: Path) -> None:
    """(#4) When `ephys resume --review-csv` passes review validation but fails later during
    `freeze_canonical_bundle` (e.g., after a failed precheck), ALL review decisions on disk MUST
    be rolled back so a subsequent normal `ephys resume` retains the original curated units."""
    raw_d = tmp_path / "raw_rollback"
    raw_d.mkdir()
    _make_clean_spiking_npy(raw_d / "R1.npy", dur_s=16.0, sf=10000.0, seed=2004)
    proj = tmp_path / "proj_rollback"
    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_d), "--out", str(proj), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj, sorter_name="mock_threshold")
    assert runner.invoke(app, ["precheck", str(proj)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj)]).exit_code == 0

    deriv = proj / "derivatives"
    lay1 = RecordingLayout(deriv, "R1", sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay1.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    assert len(tpl) >= 1 and not tpl["unit_key"].iloc[0].startswith("__")
    n_orig_candidates = len(tpl)

    # First lock with all units retained
    retain_csv = tmp_path / "retain.csv"
    t_ret = tpl.copy()
    t_ret["decision"] = "retain"
    t_ret["reviewer"] = "DrKeep"
    t_ret.to_csv(retain_csv, index=False)
    assert runner.invoke(app, ["resume", str(proj), "--review-csv", str(retain_csv)]).exit_code == 0

    # Now make precheck fail via out-of-bounds epoch (invalidating qc_precheck_manifest.json!)
    sh = read_excel_workbook(proj / "experiment_sheet.xlsx")
    sh["Epochs"] = pd.DataFrame([{"recording_id": "R1", "phase": "oob", "start_s": 20.0, "stop_s": 25.0}])
    write_excel_workbook(proj / "experiment_sheet.xlsx", sh)
    assert runner.invoke(app, ["precheck", str(proj)]).exit_code != 0

    # Submit a structurally valid review CSV excluding all units -> freeze MUST fail AND roll back review!
    excl_csv = tmp_path / "exclude.csv"
    t_ex = tpl.copy()
    t_ex["decision"] = "excluded"
    t_ex["reviewer"] = "DrDrop"
    t_ex.to_csv(excl_csv, index=False)
    r_fail = runner.invoke(app, ["resume", str(proj), "--review-csv", str(excl_csv)])
    assert r_fail.exit_code != 0

    # Verify R1's review was rolled back to the original retained decisions!
    ov_after_fail = pd.read_csv(lay1.review / "curation_overrides.csv", dtype=str, keep_default_na=False)
    assert (ov_after_fail["decision"] == "retain").all()
    assert len(pd.read_parquet(lay1.review / "curated_sua_units.parquet")) == n_orig_candidates

    # Fix epoch, re-run precheck, run plain `ephys resume` -> STILL locks all original units (NOT 0)!
    sh["Epochs"] = pd.DataFrame([{"recording_id": "R1", "phase": "baseline", "start_s": 0.0, "stop_s": 16.0}])
    write_excel_workbook(proj / "experiment_sheet.xlsx", sh)
    assert runner.invoke(app, ["precheck", str(proj)]).exit_code == 0
    assert runner.invoke(app, ["resume", str(proj)]).exit_code == 0
    bnd = load_canonical_bundle(deriv, verify_hashes=True)
    assert len(bnd.curated_units("R1")) == n_orig_candidates


def test_r20_5_6_9_single_welch_coherence_insufficient_isolation_and_qc_report_cohort(tmp_path: Path) -> None:
    """(#5) Single Welch segment on 32 Hz 2.25 s independent noise emits `coherence=NaN` (NEVER 1.0);
    (#6) Insufficient competing spikes (< n_c) + insufficient clean background emits `isolation_distance=NaN`
    and cannot pass `strict_sua`;
    (#9) Shrinking workbook from 3 recordings to 1 updates `qc_report.html` to list ONLY the 1 active recording."""
    from ephysflow.lfp import pairwise_coupling_by_band
    from ephysflow.sorting import _compute_unit_metrics_and_templates

    # #5: 32 Hz, 2.25 s (72 samples), independent noise -> only 1 Welch segment of 64 samples -> NaN coherence!
    rng = np.random.default_rng(2005)
    noise_short = rng.normal(0.0, 1.0, size=(72, 2))
    rows_short = pairwise_coupling_by_band(
        noise_short, sf=32.0, channel_names=["L01", "L02"], bands={"theta_4_8": (4.0, 8.0)}, nperseg_sec=1.0, edge_trim_sec=0.5
    )
    assert rows_short
    assert int(rows_short[0]["n_welch_segments"]) == 1
    assert np.isnan(float(rows_short[0]["coherence"]))
    assert np.isnan(float(rows_short[0]["imaginary_coherence"]))

    # Longer signal (6.0 s = 192 samples -> 5 Welch segments) produces finite non-degenerate coherence < 1.0
    noise_long = rng.normal(0.0, 1.0, size=(192, 2))
    rows_long = pairwise_coupling_by_band(
        noise_long, sf=32.0, channel_names=["L01", "L02"], bands={"theta_4_8": (4.0, 8.0)}, nperseg_sec=1.0, edge_trim_sec=0.5
    )
    assert rows_long and int(rows_long[0]["n_welch_segments"]) >= 2
    assert np.isfinite(float(rows_long[0]["coherence"])) and float(rows_long[0]["coherence"]) < 0.99

    # #6: 385 dense spikes in 1.5 s (zero spike-free background!) + only 5 competing spikes -> iso_dist=NaN, NOT strict_sua!
    sf_iso = 10000.0
    dur_iso = 1.6
    n_f_iso = int(dur_iso * sf_iso)
    tr_iso = rng.normal(0.0, 5.0, size=(n_f_iso, 1)).astype(np.float32)
    tpl = -100.0 * np.exp(-0.5 * ((np.arange(-10, 21) - 0.0) / 1.8) ** 2) + 30.0 * np.exp(-0.5 * ((np.arange(-10, 21) - 6.0) / 3.0) ** 2)
    # Place 385 target spikes every ~3.8 ms (leaving no spike-free guard windows!) + 5 competing spikes
    t_main = np.linspace(0.01, 1.49, 385)
    t_comp = np.array([1.52, 1.535, 1.55, 1.565, 1.58])
    for ts_a, amp_s in ((t_main, 1.0), (t_comp, 0.6)):
        for t_s in ts_a:
            f_i = int(round(t_s * sf_iso))
            tr_iso[f_i - 10 : f_i + 21, 0] += (amp_s * tpl).astype(np.float32)
    rec_iso = si.NumpyRecording([tr_iso], sampling_frequency=sf_iso, channel_ids=["WB01"])
    m_iso, _, _ = _compute_unit_metrics_and_templates(
        recording_id="Riso",
        sorting_mode="per_channel",
        sorter_name="mock_threshold",
        mask_key="ch0",
        channel_ids=["WB01"],
        wave_recording=rec_iso,
        unit_spikes_s={"u_main": t_main, "u_tiny": t_comp},
        analysis_spans=[(0.0, dur_iso)],
        curation_cfg={"min_spikes": 50, "strict_min_isolation_distance": 20.0},
    )
    row_main = m_iso.loc[m_iso["unit_id"] == "u_main"].iloc[0]
    assert np.isnan(float(row_main["isolation_distance"])), f"Expected NaN isolation_distance with only 5 competitors, got {row_main['isolation_distance']}"
    assert str(row_main["auto_tier"]) != "strict_sua"

    # #9: Shrink cohort from 3 recordings to 1 -> qc_report.html shows ONLY the 1 active recording!
    raw_q = tmp_path / "raw_qc_shrink"
    raw_q.mkdir()
    for i in range(1, 4):
        _make_clean_spiking_npy(raw_q / f"Rec{i}.npy", dur_s=8.0, sf=10000.0, seed=2009 + i)
    proj_q = tmp_path / "proj_qc_shrink"
    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_q), "--out", str(proj_q), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj_q, sorter_name="mock_threshold")
    assert runner.invoke(app, ["precheck", str(proj_q)]).exit_code == 0
    qc_html_3 = (proj_q / "derivatives" / "qc_report.html").read_text(encoding="utf-8")
    assert all(f"<b>Rec{i}</b>" in qc_html_3 for i in (1, 2, 3))

    sh_q = read_excel_workbook(proj_q / "experiment_sheet.xlsx")
    sh_q["Recordings"] = sh_q["Recordings"].loc[sh_q["Recordings"]["recording_id"] == "Rec1"].reset_index(drop=True)
    write_excel_workbook(proj_q / "experiment_sheet.xlsx", sh_q)
    assert runner.invoke(app, ["precheck", str(proj_q)]).exit_code == 0
    qc_html_1 = (proj_q / "derivatives" / "qc_report.html").read_text(encoding="utf-8")
    assert "<b>Rec1</b>" in qc_html_1
    assert "<b>Rec2</b>" not in qc_html_1 and "<b>Rec3</b>" not in qc_html_1


# ===========================================================================
# Round-21 External Audit Regressions (#1-#7, #10, #11 Core EphysFlow items)
# ===========================================================================


def test_r21_1_2_stream_start_offset_and_mid_recording_timestamp_drift(tmp_path: Path) -> None:
    """(#1) When LFP starts at t=10 s (while WBC starts at 0 s), event at t=8 s MUST emit NaN
    (`before_stream_start`) rather than reading frame 8*sf (= physical 18 s); event at 18 s aligns to 8*sf;
    (#2) Open Ephys timestamps whose endpoints match [0, 25] s but drift +0.48 s mid-recording MUST fail closed."""
    from ephysflow.io import _check_1d_timestamp_array_continuity, get_recording_start_time_s
    from ephysflow.lfp import compute_causal_event_pre_onset_phases_from_recording

    # #1: LFP starts at t_start = 10.0 s
    sf = 500.0
    t_rel = np.arange(int(15.0 * sf)) / sf  # 15 s of LFP covering physical [10.0, 25.0) s
    sig_lfp = (25.0 * np.sin(2.0 * np.pi * 6.0 * t_rel))[:, None].astype(np.float32)
    lfp_rec_offset = si.NumpyRecording([sig_lfp], sampling_frequency=sf, channel_ids=["L01"], t_starts=[10.0])
    assert np.isclose(get_recording_start_time_s(lfp_rec_offset), 10.0)
    ev_df = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "e_early", "event_name": "stim", "event_time_s": 8.0},
            {"recording_id": "R1", "event_id": "e_late", "event_name": "stim", "event_time_s": 18.0},
        ]
    )
    ph_df = compute_causal_event_pre_onset_phases_from_recording(
        lfp_rec_offset,
        ["L01"],
        recording_id="R1",
        clean_spans_by_channel=None,
        events_df=ev_df,
        target_sf_hz=500.0,
    )
    row_early = ph_df.loc[ph_df["event_id"] == "e_early"].iloc[0]
    row_late = ph_df.loc[ph_df["event_id"] == "e_late"].iloc[0]
    assert np.isnan(float(row_early["phase_rad"]))
    assert str(row_early["method"]) == "before_stream_start"
    assert np.isfinite(float(row_late["phase_rad"]))

    # #2: Mid-recording sinusoidal drift peaking at +0.48 s around t=13 s while endpoints match [0, 25] s!
    sf_oe = 10000.0
    n_f = int(25.0 * sf_oe)
    idx_arr = np.arange(n_f, dtype=np.float64)
    ts_drift = idx_arr / sf_oe + 0.48 * np.sin(np.pi * idx_arr / (n_f - 1))
    assert np.isclose(ts_drift[0], 0.0, atol=1e-12)
    assert np.isclose(ts_drift[-1], (n_f - 1) / sf_oe, atol=1e-12)
    with pytest.raises(ValueError, match="cumulative timestamp drift"):
        _check_1d_timestamp_array_continuity(
            ts_drift, sf=sf_oe, expected_frames=n_f, label="timestamps.npy", path=tmp_path / "oe_mid_drift"
        )


def test_r21_3_post_stimulus_amplitude_doubling_cannot_flip_pre_onset_observability(tmp_path: Path) -> None:
    """(#3) Two recordings byte-for-byte identical before t=8.0 s (with a 20 ms artifact at 7.80-7.82 s)
    differing ONLY in post-stimulus amplitude (2x from t=8.0 s onward) MUST emit identical pre-onset
    phase observability (`NaN` / masked) at t=8.0 s."""
    sf = 1000.0
    dur_s = 16.0
    t = np.arange(int(dur_s * sf)) / sf
    rng = np.random.default_rng(2103)
    base = 10.0 * np.sin(2.0 * np.pi * 6.0 * t) + rng.normal(0.0, 2.0, size=t.size)
    # Inject an artifact at 7.80-7.82 s (~15x MAD of pre-onset signal -> masked when baseline is <8s,
    # would slip below the 12x threshold if whole-recording MAD is inflated by 2.5x post-stimulus amplitude!)
    art_m = (t >= 7.80) & (t < 7.82)
    base[art_m] += 160.0

    sig_a = np.column_stack([base, base * 0.9 + 1.0]).astype(np.float32)
    sig_b = sig_a.copy()
    sig_b[t >= 8.0, :] *= 2.0  # Post-stimulus amplitude doubling (both channels still pass QC!)

    cfg_p = tmp_path / "c3_cfg.yaml"
    cfg_p.write_text("qc:\n  closed_loop_max_noise_drift_fraction: 1.0\n", encoding="utf-8")

    runner = CliRunner()
    res_phases = []
    for tag, arr in (("base", sig_a), ("post2x", sig_b)):
        raw_d = tmp_path / f"raw_c3_{tag}"
        raw_d.mkdir()
        np.save(raw_d / "C1.npy", arr)
        proj_d = tmp_path / f"proj_c3_{tag}"
        assert runner.invoke(app, ["init", "--raw-dir", str(raw_d), "--out", str(proj_d), "--fs", "1000"]).exit_code == 0
        _configure_valid_sheet(proj_d, sorter_name="mock_threshold")
        sh = read_excel_workbook(proj_d / "experiment_sheet.xlsx")
        sh["Events"] = pd.DataFrame([{"recording_id": "C1", "event_id": "e1", "event_name": "stim", "event_time_s": 8.0}])
        write_excel_workbook(proj_d / "experiment_sheet.xlsx", sh)
        r = runner.invoke(app, ["precheck", str(proj_d), "--config", str(cfg_p)])
        assert r.exit_code == 0, r.output
        ph = pd.read_parquet(proj_d / "derivatives" / "recordings" / "C1" / "lfp" / "event_pre_onset_phases.parquet")
        res_phases.append(ph.sort_values("channel_id"))

    assert len(res_phases[0]) == 2 and len(res_phases[1]) == 2
    assert res_phases[0]["phase_rad"].isna().all(), f"Expected pre-onset artifact at 7.80-7.82s to mask t=8s:\n{res_phases[0]}"
    assert res_phases[1]["phase_rad"].isna().all(), f"Post-stimulus amplitude change leaked into t=8s observability:\n{res_phases[1]}"
    assert res_phases[0]["method"].tolist() == res_phases[1]["method"].tolist()


def test_r21_4_5_chunk_boundary_artifact_and_pairwise_clean_coupling() -> None:
    """(#4) An 8 ms LFP artifact straddling the 10 s chunk boundary [9.996, 10.004) s is detected
    identically under chunk_duration_sec=10.0 and chunk_duration_sec=12.0;
    (#5) Local artifacts on L03 MUST NOT wipe out L01-L02 pairwise coupling."""
    from ephysflow.lfp import compute_recording_lfp_products
    from ephysflow.qc import compute_channel_qc, scan_artifacts_closed_loop

    # #4: 8 ms artifact across [9.996, 10.004) s (4 ms in chunk 0 + 4 ms in chunk 1 when chunk=10 s!)
    sf = 1000.0
    rng = np.random.default_rng(2104)
    sig = rng.normal(0.0, 2.0, size=(int(22.0 * sf), 2)).astype(np.float32)
    sig[9996:10004, 0] += 80.0
    rec = si.NumpyRecording([sig], sampling_frequency=sf, channel_ids=["L01", "L02"])

    qc10, _ = compute_channel_qc(rec, recording_id="R4", stream_domain="LFP", qc_cfg={"chunk_duration_sec": 10.0})
    _, bad10, _ = scan_artifacts_closed_loop(
        rec, qc10, recording_id="R4", stream_domain="LFP", qc_cfg={"chunk_duration_sec": 10.0, "lfp_artifact_min_duration_ms": 5.0}
    )
    qc12, _ = compute_channel_qc(rec, recording_id="R4", stream_domain="LFP", qc_cfg={"chunk_duration_sec": 12.0})
    _, bad12, _ = scan_artifacts_closed_loop(
        rec, qc12, recording_id="R4", stream_domain="LFP", qc_cfg={"chunk_duration_sec": 12.0, "lfp_artifact_min_duration_ms": 5.0}
    )
    assert not bad10.empty, "8 ms artifact across 10 s chunk boundary was missed under chunk_duration_sec=10!"
    assert not bad12.empty
    assert any(float(r.start_s) <= 9.997 and float(r.stop_s) >= 10.003 for r in bad10.itertuples(index=False))

    # #5: L01 & L02 clean for 25 s; L03 has 6 local artifacts splitting its spans to ~3 s each
    sf_c = 500.0
    t_c = np.arange(int(25.0 * sf_c)) / sf_c
    lfp3 = np.column_stack(
        [
            20.0 * np.sin(2.0 * np.pi * 6.0 * t_c) + rng.normal(0.0, 2.0, size=t_c.size),
            18.0 * np.sin(2.0 * np.pi * 6.0 * t_c + 0.3) + rng.normal(0.0, 2.0, size=t_c.size),
            rng.normal(0.0, 2.0, size=t_c.size),
        ]
    )
    bands = {
        "delta_1_4": (1.0, 4.0),
        "theta_4_8": (4.0, 8.0),
        "alpha_8_12": (8.0, 12.0),
        "beta_12_30": (12.0, 30.0),
        "low_gamma_30_45": (30.0, 45.0),
        "high_gamma_55_90": (55.0, 90.0),
    }
    spans_3ch = {
        "L01": [(0.0, 25.0)],
        "L02": [(0.0, 25.0)],
        "L03": [(0.0, 3.0), (4.0, 7.0), (8.0, 11.0), (12.0, 15.0), (16.0, 19.0), (20.0, 23.0)],
    }
    _, _, cpl2, _ = compute_recording_lfp_products(
        lfp3[:, :2], sf_c, ["L01", "L02"], recording_id="R5",
        clean_spans_by_channel={"L01": [(0.0, 25.0)], "L02": [(0.0, 25.0)]},
        common_clean_spans=[(0.0, 25.0)], bands=bands,
    )
    _, _, cpl3, _ = compute_recording_lfp_products(
        lfp3, sf_c, ["L01", "L02", "L03"], recording_id="R5",
        clean_spans_by_channel=spans_3ch,
        common_clean_spans=spans_3ch["L03"], bands=bands,
    )
    cpl3_12 = cpl3.loc[(cpl3["channel_i"] == "L01") & (cpl3["channel_j"] == "L02")].reset_index(drop=True)
    assert len(cpl2) == 6
    assert len(cpl3_12) == 6, f"Local L03 artifacts wiped out L01-L02 coupling (got {len(cpl3_12)} rows)"
    assert np.allclose(cpl2["coherence"].to_numpy(float), cpl3_12["coherence"].to_numpy(float), rtol=1e-9)


def test_r21_6_7_10_11_blank_animal_inf_endpoint_dup_event_id_and_openephys_init(tmp_path: Path) -> None:
    """(#6) Blank/whitespace `inference_unit_id` MUST raise ValueError (never pad N from 2 to 3);
    (#7) `+inf` endpoint is excluded as non-finite (drops N from 3 to 2, finite mean, underpowered);
    (#10) Duplicate `event_id` within a recording fails at contract validation AND `precheck`;
    (#11) `init_ephys_project` on an Open Ephys directory registers 1 openephys recording (NOT 3)."""
    from ephysflow.cli_human.excel_sheet import init_ephys_project
    from ephysflow.contracts import validate_analysis_contracts

    recs6 = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"M0{i}", "group": "Vehicle" if i <= 3 else "Drug"} for i in range(1, 7)]
    )
    eng = SubjectInferenceEngine(recs6, experimental_design="independent", minimum_n_for_test=6)

    # #6: 2 Vehicle + 3 Drug + 1 blank-space Vehicle row MUST fail closed!
    blank_tbl = pd.DataFrame(
        [
            {"inference_unit_id": "M01", "group": "Vehicle", "analysis_label": "stim", "val": 1.0},
            {"inference_unit_id": "M02", "group": "Vehicle", "analysis_label": "stim", "val": 2.0},
            {"inference_unit_id": "   ", "group": "Vehicle", "analysis_label": "stim", "val": 3.0},
            {"inference_unit_id": "M04", "group": "Drug", "analysis_label": "stim", "val": 10.0},
            {"inference_unit_id": "M05", "group": "Drug", "analysis_label": "stim", "val": 11.0},
            {"inference_unit_id": "M06", "group": "Drug", "analysis_label": "stim", "val": 12.0},
        ]
    )
    with pytest.raises(ValueError, match="missing or blank"):
        eng.compare_groups(blank_tbl, value_column="val", primary_test="nonparametric")

    # #7: +inf endpoint in Drug drops n_Drug from 3 to 2, keeps mean_Drug finite, marks underpowered!
    inf_tbl = pd.DataFrame(
        [
            {"inference_unit_id": "M01", "group": "Vehicle", "analysis_label": "stim", "val": 1.0},
            {"inference_unit_id": "M02", "group": "Vehicle", "analysis_label": "stim", "val": 2.0},
            {"inference_unit_id": "M03", "group": "Vehicle", "analysis_label": "stim", "val": 3.0},
            {"inference_unit_id": "M04", "group": "Drug", "analysis_label": "stim", "val": 10.0},
            {"inference_unit_id": "M05", "group": "Drug", "analysis_label": "stim", "val": 12.0},
            {"inference_unit_id": "M06", "group": "Drug", "analysis_label": "stim", "val": float("inf")},
        ]
    )
    res_inf = eng.compare_groups(inf_tbl, value_column="val", primary_test="nonparametric")
    assert int(res_inf.loc[0, "n_Drug"]) == 2
    assert np.isclose(float(res_inf.loc[0, "mean_Drug"]), 11.0)
    assert pd.isna(res_inf.loc[0, "p_value"])
    assert "descriptive_underpowered" in str(res_inf.loc[0, "test_status"])

    # #10: Duplicate event_id in same recording fails at contract validation immediately!
    dup_ev = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "ev_01", "event_name": "stim", "event_time_s": 8.0},
            {"recording_id": "R1", "event_id": "ev_01", "event_name": "stim", "event_time_s": 18.0},
        ]
    )
    _, _, iss_ev, rep_ev = validate_analysis_contracts(recs6, dup_ev, experimental_design="independent")
    assert not rep_ev["valid"] and "DUPLICATE_EVENT_ID" in set(iss_ev["code"])

    # #11: `init_ephys_project` on an Open Ephys directory registers 1 openephys recording (NOT 3 files)!
    oe_dir = _write_minimal_openephys_binary(tmp_path / "oe_init_src", sf_hz=1000.0, dur_s=25.0)
    proj_oe = tmp_path / "proj_oe_init"
    init_meta = init_ephys_project(oe_dir, proj_oe)
    assert init_meta["n_recordings_discovered"] == 1
    sh_oe = read_excel_workbook(proj_oe / "experiment_sheet.xlsx")
    assert len(sh_oe["Recordings"]) == 1
    assert str(sh_oe["Recordings"].loc[0, "file_format"]) == "openephys"
    assert Path(str(sh_oe["Recordings"].loc[0, "file_path"])).resolve() == oe_dir.resolve()


# ===========================================================================
# Round-22 External Audit Regressions (#1-#4, #7-#11 Core EphysFlow items)
# ===========================================================================


def test_r22_1_2_3_sync_clock_priority_frozen_lfp_coverage_and_mask_key_routing(tmp_path: Path) -> None:
    """(#1) Open Ephys `synchronized_timestamps.npy` (LFP starts at 10 s) MUST override local `t_start=0.0`;
    (#2) Frozen `ExposureClock.from_bundle(..., domain='LFP'|'JOINT')` returns 0.0 s on [0, 8) when LFP starts at 10 s;
    (#3) Querying `mask_key='CH1'` on `domain='LFP'|'JOINT'` MUST apply CH1's LFP mask even when a WBC
    sorting mask with the same name `'CH1'` exists in `clean_interval_map`."""
    from types import SimpleNamespace

    from ephysflow.io import get_recording_start_time_s
    from ephysflow.lfp import compute_causal_event_pre_onset_phases_from_recording

    # #1: Open Ephys binary dir where local t_start=0.0, sample_numbers=0..N-1, while synchronized_timestamps starts at 10.0 s!
    oe_lfp = _write_minimal_openephys_binary(tmp_path / "oe_sync_lfp", sf_hz=1000.0, dur_s=15.0)
    cdir = oe_lfp / "Record Node 101" / "experiment1" / "recording1" / "continuous" / "Rhythm_FPGA-100.0"
    sync_ts = 10.0 + np.arange(15000, dtype=np.float64) / 1000.0
    np.save(cdir / "synchronized_timestamps.npy", sync_ts)

    mock_rec = SimpleNamespace(
        _recording_segments=[SimpleNamespace(t_start=0.0, time_vector=None)],
        neo_reader=SimpleNamespace(
            _sig_streams={0: {0: {0: {"stream_name": "Rhythm_FPGA-100.0", "raw_filename": str(cdir / "continuous.dat"), "t_start": 0.0}}}}
        ),
        block_index=0,
        stream_name="Rhythm_FPGA-100.0",
        stream_id="0",
    )
    assert np.isclose(get_recording_start_time_s(mock_rec), 10.0)

    # #2 & #3: ExposureClock coverage bounds [10, 25) AND CH1 LFP mask at [15.500, 15.520) with colliding WBC mask_key='CH1'
    bad_df = pd.DataFrame(
        [
            {
                "recording_id": "R1",
                "stream_id": "LFP",
                "channel_id": "CH1",
                "start_s": 15.500,
                "stop_s": 15.520,
                "mask_scope": "local",
            }
        ]
    )
    cim_df = pd.DataFrame(
        [
            {"recording_id": "R1", "mask_key": "CH1", "mask_channels": "CH1", "analysis_start_s": 0.0, "analysis_stop_s": 25.0}
        ]
    )
    mock_bundle = SimpleNamespace(
        clean_interval_map=lambda rid: cim_df,
        curated_units=lambda rid: pd.DataFrame([{"unit_key": "u1", "mask_key": "CH1"}]),
        recording_duration_s=lambda rid: 25.0,
        bad_intervals=lambda rid: bad_df,
        stream_coverage_s=lambda rid, domain="WBC": (0.0, 25.0) if domain.upper() == "WBC" else (10.0, 25.0),
    )
    clk_wbc = ExposureClock.from_bundle(mock_bundle, "R1", domain="WBC")
    clk_lfp = ExposureClock.from_bundle(mock_bundle, "R1", domain="LFP")
    clk_jnt = ExposureClock.from_bundle(mock_bundle, "R1", domain="JOINT")

    # #2: [0, 8) before LFP starts at 10 s -> 0.0 s for LFP & JOINT, 8.0 s for WBC
    assert np.isclose(clk_wbc.valid_duration(0.0, 8.0), 8.0)
    assert np.isclose(clk_lfp.valid_duration(0.0, 8.0), 0.0)
    assert np.isclose(clk_jnt.valid_duration(0.0, 8.0), 0.0)

    # #3: [15.500, 15.520) with mask_key='CH1' -> 0.0 s for BOTH LFP & JOINT (never bypassed by WBC mask_key='CH1'!)
    assert np.isclose(clk_lfp.valid_duration(15.500, 15.520), 0.0)
    assert np.isclose(clk_lfp.valid_duration(15.500, 15.520, mask_key="CH1"), 0.0)
    assert np.isclose(clk_jnt.valid_duration(15.500, 15.520, mask_key="CH1"), 0.0)
    assert np.isclose(clk_wbc.valid_duration(15.500, 15.520, mask_key="CH1"), 0.020)


def test_r22_4_10_11_causal_shared_mask_low_fs_nyquist_and_incremental_reads(tmp_path: Path) -> None:
    """(#4) Shared LFP artifact on 2 of 3 channels at 7.80-7.82 s MUST also mask channel 3 at t=8 s;
    (#10) 16 Hz LFP with events (default 4-8 Hz phase band == Nyquist) completes `precheck` with NaN phases;
    (#11) Adjacent events (t=20, 25, 30 s) advance causal history incrementally without re-reading earlier prefix."""
    from ephysflow.lfp import compute_causal_event_pre_onset_phases_from_recording

    # #4: 3 channels, CH1 & CH2 have simultaneous 20 ms artifact at 7.80-7.82 s, CH3 is clean -> ALL 3 masked!
    sf = 500.0
    t = np.arange(int(12.0 * sf)) / sf
    rng = np.random.default_rng(2204)
    sig3 = np.column_stack(
        [
            10.0 * np.sin(2.0 * np.pi * 6.0 * t) + rng.normal(0.0, 1.5, size=t.size),
            10.0 * np.sin(2.0 * np.pi * 6.0 * t + 0.2) + rng.normal(0.0, 1.5, size=t.size),
            10.0 * np.sin(2.0 * np.pi * 6.0 * t + 0.4) + rng.normal(0.0, 1.5, size=t.size),
        ]
    ).astype(np.float32)
    art_m = (t >= 7.80) & (t < 7.82)
    sig3[art_m, 0] += 120.0
    sig3[art_m, 1] += 120.0
    rec3 = si.NumpyRecording([sig3], sampling_frequency=sf, channel_ids=["L01", "L02", "L03"])
    ev1 = pd.DataFrame([{"recording_id": "R4", "event_id": "e1", "event_name": "stim", "event_time_s": 8.0}])
    ph3 = compute_causal_event_pre_onset_phases_from_recording(
        rec3,
        ["L01", "L02", "L03"],
        recording_id="R4",
        clean_spans_by_channel=None,
        events_df=ev1,
        target_sf_hz=500.0,
        causal_qc_cfg={"lfp_artifact_z": 7.0, "lfp_artifact_min_duration_ms": 5.0, "mask_padding_sec": 0.5},
        causal_stream_domain="LFP",
    )
    assert len(ph3) == 3
    assert ph3["phase_rad"].isna().all(), f"Shared 2/3 artifact failed to mask clean channel L03:\n{ph3}"
    assert (ph3["method"] == "unobservable_pre_onset_masked").all()

    # #11: Spy on get_traces across 3 adjacent events at 20, 25, 30 s -> no repeated 0..20 s history reads!
    t35 = np.arange(int(35.0 * sf)) / sf
    sig35 = (10.0 * np.sin(2.0 * np.pi * 6.0 * t35) + rng.normal(0.0, 1.0, size=t35.size))[:, None].astype(np.float32)
    rec35 = si.NumpyRecording([sig35], sampling_frequency=sf, channel_ids=["L01"])
    orig_get_traces = rec35.get_traces
    read_spans: list[tuple[int, int]] = []

    def _spy_get_traces(*args, **kwargs):
        s_f = int(kwargs.get("start_frame", 0) or 0)
        e_f = int(kwargs.get("end_frame", rec35.get_num_frames(0)) or rec35.get_num_frames(0))
        read_spans.append((s_f, e_f))
        return orig_get_traces(*args, **kwargs)

    rec35.get_traces = _spy_get_traces  # type: ignore[assignment]
    ev3 = pd.DataFrame(
        [
            {"recording_id": "R11", "event_id": "e1", "event_name": "stim", "event_time_s": 20.0},
            {"recording_id": "R11", "event_id": "e2", "event_name": "stim", "event_time_s": 25.0},
            {"recording_id": "R11", "event_id": "e3", "event_name": "stim", "event_time_s": 30.0},
        ]
    )
    ph35 = compute_causal_event_pre_onset_phases_from_recording(
        rec35,
        ["L01"],
        recording_id="R11",
        clean_spans_by_channel=None,
        events_df=ev3,
        target_sf_hz=500.0,
        causal_qc_cfg={"lfp_artifact_z": 7.0, "mask_padding_sec": 0.5},
        causal_stream_domain="LFP",
    )
    assert ph35["phase_rad"].notna().all()
    # No single read exceeds 5 s (2500 frames) and total frames read is far below 3 * 20 s (30,000 frames)
    max_single_read = max(e - s for s, e in read_spans)
    assert max_single_read <= int(6.0 * sf), f"Single causal read too large: {max_single_read} frames"
    # Verify earlier history [0, 10 s) was never re-read after event 1
    zero_starts = [sp for sp in read_spans if sp[0] == 0]
    assert len(zero_starts) == 1, f"History starting at frame 0 was re-read multiple times: {zero_starts}"

    # #10: 16 Hz separate LFP with event at 10 s -> default 4-8 Hz phase band == Nyquist -> precheck SUCCEEDS with NaN!
    raw_16 = tmp_path / "raw_16hz"
    raw_16.mkdir()
    _make_clean_spiking_npy(raw_16 / "Low16.npy", dur_s=14.0, sf=10000.0, seed=2210)
    lfp16 = rng.normal(0.0, 5.0, size=(int(14.0 * 16.0), 2)).astype(np.float32)
    np.save(raw_16 / "Low16_lfp.npy", lfp16)
    proj_16 = tmp_path / "proj_16hz"
    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_16 / "Low16.npy"), "--out", str(proj_16), "--fs", "10000"]).exit_code == 0
    _configure_valid_sheet(proj_16, sorter_name="mock_threshold")
    sh16 = read_excel_workbook(proj_16 / "experiment_sheet.xlsx")
    sh16["Recordings"]["lfp_file_path"] = str(raw_16 / "Low16_lfp.npy")
    sh16["Recordings"]["lfp_file_format"] = "npy"
    sh16["Recordings"]["lfp_sampling_rate_hz"] = 16.0
    sh16["Events"] = pd.DataFrame([{"recording_id": "Low16", "event_id": "e1", "event_name": "stim", "event_time_s": 10.0}])
    write_excel_workbook(proj_16 / "experiment_sheet.xlsx", sh16)
    r16 = runner.invoke(app, ["precheck", str(proj_16)])
    assert r16.exit_code == 0, r16.output
    ph16 = pd.read_parquet(proj_16 / "derivatives" / "recordings" / "Low16" / "lfp" / "event_pre_onset_phases.parquet")
    assert ph16["phase_rad"].isna().all()
    assert (ph16["method"] == "phase_band_exceeds_nyquist").all()


def test_r22_7_8_9_qc_boundary_rail_and_shared_voting_composition_and_init_scope(tmp_path: Path) -> None:
    """(#7a) 8 ms flat-top LFP rail dropout across 10 s boundary detected identically at 10 s & 12 s chunks;
    (#7b) 12 ms 2-channel WBC broadband excursion across 10 s boundary marks shared stream mask identically;
    (#8) `aggregate_composition` rejects misspelled/unknown recording_id instead of silently dropping it;
    (#9) `init_ephys_project` pointed at `recording1` registers ONLY `recording1`, NEVER parent Record Node."""
    from ephysflow.cli_human.excel_sheet import init_ephys_project
    from ephysflow.qc import compute_channel_qc, scan_artifacts_closed_loop

    rng = np.random.default_rng(2207)

    # #7a: 8 ms flat-top rail dropout [9.996, 10.004) at 1000 Hz -> detected under both 10 s and 12 s chunking!
    sf_l = 1000.0
    sig_rail = rng.normal(0.0, 2.0, size=(int(22.0 * sf_l), 2)).astype(np.float32)
    sig_rail[9996:10004, 0] = 0.0  # 8 identical flat samples split 4+4 across 10 s chunk boundary!
    rec_rail = si.NumpyRecording([sig_rail], sampling_frequency=sf_l, channel_ids=["L01", "L02"])
    qc_r10, _ = compute_channel_qc(rec_rail, recording_id="R7a", stream_domain="LFP", qc_cfg={"chunk_duration_sec": 10.0})
    _, bad_r10, _ = scan_artifacts_closed_loop(rec_rail, qc_r10, recording_id="R7a", stream_domain="LFP", qc_cfg={"chunk_duration_sec": 10.0})
    qc_r12, _ = compute_channel_qc(rec_rail, recording_id="R7a", stream_domain="LFP", qc_cfg={"chunk_duration_sec": 12.0})
    _, bad_r12, _ = scan_artifacts_closed_loop(rec_rail, qc_r12, recording_id="R7a", stream_domain="LFP", qc_cfg={"chunk_duration_sec": 12.0})
    assert not bad_r10.empty, "8 ms flat-top rail dropout across 10 s boundary missed under chunk=10 s!"
    assert not bad_r12.empty

    # #7b: 12 ms 2-channel WBC broadband excursion [9.994, 10.006) on 3 channels -> shared mask under BOTH 10 s & 12 s!
    sf_w = 1000.0
    sig_wbc = rng.normal(0.0, 2.0, size=(int(22.0 * sf_w), 3)).astype(np.float32)
    sig_wbc[9994:10006, 0] += 80.0
    sig_wbc[9994:10006, 1] += 80.0
    rec_w = si.NumpyRecording([sig_wbc], sampling_frequency=sf_w, channel_ids=["W01", "W02", "W03"])
    qc_w10, _ = compute_channel_qc(rec_w, recording_id="R7b", stream_domain="WBC", qc_cfg={"chunk_duration_sec": 10.0})
    _, bad_w10, _ = scan_artifacts_closed_loop(rec_w, qc_w10, recording_id="R7b", stream_domain="WBC", qc_cfg={"chunk_duration_sec": 10.0})
    qc_w12, _ = compute_channel_qc(rec_w, recording_id="R7b", stream_domain="WBC", qc_cfg={"chunk_duration_sec": 12.0})
    _, bad_w12, _ = scan_artifacts_closed_loop(rec_w, qc_w12, recording_id="R7b", stream_domain="WBC", qc_cfg={"chunk_duration_sec": 12.0})
    assert (bad_w10["mask_scope"] == "stream").any(), f"Cross-boundary 2-ch WBC excursion missed shared vote at 10 s:\n{bad_w10}"
    assert (bad_w12["mask_scope"] == "stream").any()

    # #8: `aggregate_composition` rejects unknown/misspelled recording_id!
    recs = pd.DataFrame([{"recording_id": "R1", "animal_id": "M1", "group": "Vehicle"}])
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)
    bad_assign = pd.DataFrame(
        [
            {"recording_id": "R1", "unit_key": "u1", "cluster": "A"},
            {"recording_id": "R1_TYPO", "unit_key": "u2", "cluster": "B"},
        ]
    )
    with pytest.raises(ValueError, match="unknown recording_id"):
        eng.aggregate_composition(bad_assign, cluster_column="cluster")

    # #9: `init_ephys_project` pointed explicitly at `recording1` MUST NOT climb to parent Record Node containing recording2!
    import shutil

    oe_parent = _write_minimal_openephys_binary(tmp_path / "oe_two_recs", sf_hz=1000.0, dur_s=25.0)
    rec1_dir = oe_parent / "Record Node 101" / "experiment1" / "recording1"
    rec2_dir = oe_parent / "Record Node 101" / "experiment1" / "recording2"
    shutil.copytree(rec1_dir, rec2_dir)
    proj_rec1 = tmp_path / "proj_rec1_only"
    meta_r1 = init_ephys_project(rec1_dir, proj_rec1)
    assert meta_r1["n_recordings_discovered"] == 1
    sh_r1 = read_excel_workbook(proj_rec1 / "experiment_sheet.xlsx")
    assert Path(str(sh_r1["Recordings"].loc[0, "file_path"])).resolve() == rec1_dir.resolve()
