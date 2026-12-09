"""End-to-end test of the stateful `ephys` CLI lifecycle, CanonicalEphysBundle, and all 5 recipes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ephysflow.cli import app
from ephysflow.cli_human.excel_sheet import read_excel_workbook, write_excel_workbook
from ephysflow.core.bundle import bundle_lock_path, load_canonical_bundle
from ephysflow.paths import RecordingLayout


def _make_synthetic_recording(path: Path, *, sf: float = 10000.0, dur_s: float = 30.0, seed: int = 0, boost: float = 0.0) -> None:
    rng = np.random.default_rng(seed)
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    # 2 channels: slow LFP theta + Gaussian noise + clean synthetic spikes
    sig = rng.normal(0, 8.0, size=(n, 2)).astype(np.float32)
    sig[:, 0] += (25.0 * np.sin(2 * np.pi * 6.0 * t)).astype(np.float32)
    sig[:, 1] += (20.0 * np.sin(2 * np.pi * 6.0 * t)).astype(np.float32)

    wf = (-110.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13)) / 0.14) ** 2) + 35.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13) - 0.32) / 0.18) ** 2)).astype(np.float32)
    # Regular baseline spikes + stimulus-evoked spikes after t=10s and t=20s
    spike_times = list(np.arange(0.4, dur_s - 0.4, 0.35))
    for ev_t in (10.0, 20.0):
        n_ev = int(4 + boost)
        for k in range(n_ev):
            spike_times.append(ev_t + 0.2 + k * 0.25)
    for st in spike_times:
        idx = int(st * sf)
        if 20 <= idx < n - 30:
            sig[idx : idx + len(wf), 0] += wf
            sig[idx : idx + len(wf), 1] += wf * 0.9
    np.save(path, sig)


def test_full_ephys_cli_lifecycle_and_all_five_recipes(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"

    # Create 6 animals (3 Control, 3 Treatment) so N=6 passes minimum_n_for_test
    for idx in range(6):
        grp = "Control" if idx < 3 else "Treatment"
        _make_synthetic_recording(
            raw_dir / f"M0{idx + 1}_{grp}.npy",
            sf=10000.0,
            dur_s=30.0,
            seed=100 + idx,
            boost=0.0 if grp == "Control" else 6.0,
        )

    runner = CliRunner()

    # 1) doctor
    r_doc = runner.invoke(app, ["doctor", "--json"])
    assert r_doc.exit_code == 0, r_doc.output

    # 2) init
    r_init = runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"])
    assert r_init.exit_code == 0, r_init.output
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    assert sheet_path.is_file()

    # Unconfirmed hardware MUST fail closed at precheck!
    r_fail = runner.invoke(app, ["precheck", str(proj_dir)])
    assert r_fail.exit_code != 0

    # Fill experiment_sheet.xlsx cleanly
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Control" if "Control" in str(r) else "Treatment" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()

    ev_rows = []
    ep_rows = []
    for rid in recs["recording_id"].tolist():
        ev_rows.append({"recording_id": rid, "event_id": f"{rid}_e1", "event_name": "stim", "event_time_s": "10"})
        ev_rows.append({"recording_id": rid, "event_id": f"{rid}_e2", "event_name": "stim", "event_time_s": "20"})
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_base", "phase": "baseline", "start_time": "0", "stop_time": "15"})
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_treat", "phase": "treatment", "start_time": "15", "stop_time": "END"})
    sheets["Events"] = pd.DataFrame(ev_rows)
    sheets["Epochs"] = pd.DataFrame(ep_rows)
    write_excel_workbook(sheet_path, sheets)

    # 3) precheck
    r_pre = runner.invoke(app, ["precheck", str(proj_dir)])
    assert r_pre.exit_code == 0, r_pre.output
    assert (proj_dir / "derivatives" / "qc_report.html").is_file()

    # 4) upstream (sorts + generates unit_review.html and pauses!)
    r_up = runner.invoke(app, ["upstream", str(proj_dir)])
    assert r_up.exit_code == 0, r_up.output

    # Before manual review, analyze & clean MUST fail closed!
    assert runner.invoke(app, ["analyze", str(proj_dir), "--recipe", "evoked-psth"]).exit_code != 0
    assert runner.invoke(app, ["clean", str(proj_dir)]).exit_code != 0

    # 5) Simulate human completing review CSV for each recording
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        assert (lay.review / "unit_review.html").is_file()
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
        tpl["reviewer"] = "DrTester"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)

    r_res = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_res.exit_code == 0, r_res.output
    assert bundle_lock_path(deriv).is_file()

    # Verify CanonicalEphysBundle loads and SHA-256 verification catches tampering
    bundle = load_canonical_bundle(deriv, verify_hashes=True)
    assert len(bundle.recording_ids) == 6
    assert bundle.experimental_design == "independent"

    # 6) Run ALL 5 recipes strictly from locked bundle!
    for recipe in ("evoked-psth", "repeated-stim", "phase-pharmacology", "phenotype-compare", "lfp-spectral"):
        extra = [
            "--event-name", "stim",
            "--pre-sec", "3", "--post-sec", "3",
            "--baseline-start-sec", "-3", "--baseline-stop-sec", "0",
            "--response-start-sec", "0", "--response-stop-sec", "3",
        ] if recipe in {"evoked-psth", "repeated-stim"} else []
        r_an = runner.invoke(app, ["analyze", str(proj_dir), "--recipe", recipe, *extra])
        assert r_an.exit_code == 0, f"{recipe} failed: {r_an.output}"
        assert (deriv / "recipes" / recipe / "recipe_summary.json").is_file()

    # 7) status, report, clean (dry-run + --apply)
    assert runner.invoke(app, ["status", str(proj_dir), "--json"]).exit_code == 0
    assert runner.invoke(app, ["report", str(proj_dir)]).exit_code == 0
    assert (deriv / "summary_report.html").is_file()
    assert (deriv / "methods_draft.md").is_file()

    assert runner.invoke(app, ["clean", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["clean", str(proj_dir), "--apply"]).exit_code == 0
    # After cleaning prepared_wbc, bundle_lock.json still verifies and recipes still run!
    assert load_canonical_bundle(deriv, verify_hashes=True) is not None
    assert runner.invoke(app, ["analyze", str(proj_dir), "--recipe", "phase-pharmacology"]).exit_code == 0

    # Tampering with recordings.csv MUST break SHA-256 verification!
    rec_csv = deriv / "metadata" / "recordings.csv"
    rec_csv.write_text(rec_csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_canonical_bundle(deriv, verify_hashes=True)
