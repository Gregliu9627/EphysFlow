"""Cases with an animal missing all curated SUA in one session."""

import warnings

import pandas as pd

from ephysflow.recipes.standard_recipes import (
    _concat_event_parts,
    _render_evoked_psth_and_delta_figure,
)


def test_empty_recording_preserves_event_dtypes_and_empty_schema():
    data = pd.DataFrame({"rate": [0.5], "early_phasic_window_blanked": [False]})
    empty = pd.DataFrame(columns=data.columns)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        pd.testing.assert_frame_equal(_concat_event_parts([empty, data]), data)
    pd.testing.assert_frame_equal(_concat_event_parts([empty, empty]), empty)
    assert _concat_event_parts([]).empty


def test_available_animal_counts_on_psth(tmp_path):
    recordings = pd.DataFrame(
        {
            "recording_id": ["a", "b", "c", "d"],
            "animal_id": ["1", "2", "1", "2"],
            "group": ["PRE", "PRE", "AFT", "AFT"],
        }
    )
    animals = pd.DataFrame(
        {
            "group": ["PRE", "PRE", "AFT"],
            "analysis_label": ["stim"] * 3,
            "delta_rate_hz": [1.0, 2.0, 3.0],
        }
    )
    psth = pd.DataFrame(
        {
            "recording_id": list("aabbcc"),
            "time_bin_center_s": [-0.5, 0.5] * 3,
            "mean_rate_hz": [1.0, 1.0, 2.0, float("nan"), 3.0, 1.0],
        }
    )
    _render_evoked_psth_and_delta_figure(
        tmp_path,
        "events",
        animals,
        psth,
        recordings,
        event_name="stim",
        baseline_start_s=-1,
        baseline_stop_s=0,
        response_start_s=0,
        response_stop_s=1,
    )
    svg = (tmp_path / "figures/events.svg").read_text()
    assert "PRE (n=1–2)" in svg and "AFT (n=1)" in svg
    assert "complete pairs only" in svg and "SEM for n ≥ 2" in svg


def test_plot_rows_keep_unit_identity_missing_bins_and_recording_weights():
    from ephysflow.cli_human.result_figures import _animal_curves, _prepare_event, _prepare_trials

    meta = pd.DataFrame(dict(recording_id=["a", "b"], animal_id=["m", "m"], group=["g", "g"]))
    per_unit = pd.DataFrame(
        dict(
            recording_id=["a", "a", "b"],
            unit_key=["x", "y", "x"],
            delta_rate_hz=[2.0, 6.0, 12.0],
            n_trials_valid=[1, 2, 2],
        )
    )
    bins = per_unit[["recording_id", "unit_key"]].merge(
        pd.DataFrame(dict(bin_start_s=[0.0, 0.1])), how="cross"
    )
    bins["baseline_centered_rate_hz"] = [2.0, float("nan"), 6.0, 6.0, 12.0, 12.0]
    rows = _prepare_event(bins, per_unit, meta)
    assert list(rows.display_row) == [1, 1, 2, 2, 3, 3]
    assert rows.delta_rate_hz.tolist() == [12.0, 12.0, 6.0, 6.0, 2.0, 2.0]
    assert _animal_curves(rows).iloc[0].tolist() == [8.0, 9.0]
    trials = pd.DataFrame(
        dict(
            analysis_label=["trial_11", "trial_03", "trial_01"],
            group=["g"] * 3,
            inference_unit_id=["m"] * 3,
            delta_rate_hz=[1.0, float("nan"), 2.0],
        )
    )
    t = _prepare_trials(trials)
    assert t.presentation.tolist() == [1, 3, 11] and t.block.tolist() == [1, 1, 2]
    assert pd.isna(t.delta_rate_hz.iloc[1])


def test_no_report_figure_is_published_if_lock_is_incomplete(tmp_path):
    import pytest
    from ephysflow.cli_human.result_figures import render_results
    from ephysflow.provenance import full_sha256, write_run_manifest

    lock = tmp_path / "bundle_lock.json"
    lock.write_text("{}")
    folder = tmp_path / "recipes" / "repeated-stim"
    folder.mkdir(parents=True)
    table = folder / "animal_trial_trajectory.parquet"
    pd.DataFrame(
        dict(
            group=["g", "g"],
            inference_unit_id=["an", "an"],
            analysis_label=["trial_01", "trial_02"],
            delta_rate_hz=[0.0, 1.0],
        )
    ).to_parquet(table)
    write_run_manifest(
        folder / "run_manifest.json",
        "analyze:repeated-stim",
        [lock],
        dict(event_name="test", response_start_s=0.0, response_stop_s=0.3),
        extra={"output_fingerprints": {table.name: full_sha256(table)}},
    )
    with pytest.raises(RuntimeError, match="pending_relock"):
        render_results(tmp_path, ["repeated-stim"], {})
    assert not (tmp_path / "report_figures").exists()
