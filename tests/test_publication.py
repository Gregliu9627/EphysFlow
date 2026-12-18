"""Regression tests for the data behind the publication plates."""

import json

import numpy as np
import pandas as pd
import pytest

from ephysflow.downstream import publication as pub


def test_pair_uses_one_order_and_scale_preserves_missing_and_weights(tmp_path):
    recordings = pd.DataFrame(dict(recording_id=["a", "b"], animal_id=["m", "m"], group=["g", "g"]))
    effects = pd.DataFrame(
        dict(
            recording_id=["a", "a", "b"] * 2,
            unit_key=["x", "y", "x"] * 2,
            event_name=["stim"] * 3 + ["omit"] * 3,
            delta_rate_hz=[2.0, 6.0, 12.0, 20.0, 0.0, np.nan],
        )
    )
    psth = effects.rename(columns={"delta_rate_hz": "baseline_centered_rate_hz"}).assign(
        bin_start_s=0.0, bin_stop_s=0.1, time_bin_center_s=0.05
    )
    animals = pd.DataFrame(
        dict(
            inference_unit_id=["m", "m"],
            group=["g", "g"],
            analysis_label=["stim", "omit"],
            delta_rate_hz=[8.0, 10.0],
        )
    )
    args = (psth, effects, animals, recordings, ["stim", "omit"], (-0.1, 0.0, 0.0, 0.1))
    plate, _ = pub.population(*args)
    meshes = [a.collections[0] for a in plate.fig.axes if a.get_title(loc="left") in ("stim", "omit")]
    assert len(meshes) == 2
    assert meshes[0].get_clim() == meshes[1].get_clim()
    np.testing.assert_allclose(meshes[0].get_array().ravel(), [6, 2, 12])
    np.testing.assert_allclose(meshes[1].get_array().ravel().filled(np.nan), [0, 20, np.nan])
    means = pub._population_means(pub._subject(psth[psth.event_name == "stim"], recordings))
    assert means.iloc[0, 0] == 8
    paths = pub.save(tmp_path, "population", pub.population, *args, sources=["units"])
    assert len(paths) == 3
    assert (tmp_path / "figures/publication_population.pdf").read_bytes()[:4] == b"%PDF"
    assert "<text" in (tmp_path / "figures/publication_population.svg").read_text()
    assert (
        json.loads((tmp_path / "publication_population.json").read_text())["source_tables"][0] == "units.csv"
    )


def test_example_selection_and_half_open_masked_time(monkeypatch):
    units = pd.DataFrame(
        dict(
            recording_id=["r"] * 3,
            unit_key=list("cba"),
            unit_id=[1, 2, 3],
            snr=[10, 10, 2],
            mask_key=["x"] * 3,
        )
    )
    multi = units.assign(animal_id=["m1", "m1", "m2"])
    assert pub.choose_examples(multi).unit_key.tolist() == ["b", "a"]
    assert pub.choose_examples(multi, ["c"]).unit_key.tolist() == ["c"]
    with pytest.raises(ValueError, match="locked"):
        pub.choose_examples(multi, ["bad"])

    class Bundle:
        recording_ids = ["r"]
        recordings = pd.DataFrame(dict(recording_id=["r"], group=["g"], animal_id=["m"]))

        def curated_units(self, rid):
            return units

        def unit_spike_trains(self, rid):
            return {"b": np.array([0.75, 0.875, 1.0, 1.125, 1.25])}

        def waveform_templates(self, rid):
            return pd.DataFrame()

    class Clock:
        def clean_spans(self, start, stop, mask_key):
            assert mask_key == "x"
            return [(start, 0.875), (1.0, stop)]

    monkeypatch.setattr(pub.ExposureClock, "from_bundle", lambda *a, **k: Clock())
    trials = pd.DataFrame(
        dict(
            recording_id=["r"] * 2,
            unit_key=["b"] * 2,
            event_name=["stim"] * 2,
            trial_index=[0, 1],
            event_time_s=[1.0, 2.0],
            event_id=["e1", "e2"],
            included_for_paired_response=[True, False],
        )
    )
    raster, waves, selection = pub.example_tables(Bundle(), trials, ["stim"], 0.25, 0.25, ["b"])
    assert raster.spike_ms.dropna().tolist() == [-250, 0, 125]
    assert raster.presentation.tolist() == [1, 1, 1, 2]
    assert np.isnan(raster.iloc[-1].start_ms)
    assert selection.example_id.notna().sum() == 1 and len(selection) == 3 and waves.empty


def test_adaptation_retains_trial_number_and_negative_ppc():
    units = pd.DataFrame(
        dict(recording_id=["r", "r"], unit_key=["x", "x"], trial_index=[0, 2], delta_rate_hz=[0, 3])
    )
    recordings = pd.DataFrame(dict(recording_id=["r"], group=["g"], animal_id=["m"]))
    animal = pd.DataFrame(
        dict(
            group=["g"] * 2,
            inference_unit_id=["m"] * 2,
            analysis_label=["trial_01", "trial_03"],
            delta_rate_hz=[0, 3],
        )
    )
    p, _ = pub.adaptation(units, animal, pd.DataFrame(), recordings, "stim")
    np.testing.assert_allclose(
        p.fig.axes[0].collections[0].get_array().ravel().filled(np.nan), [0, np.nan, 3]
    )
    power = animal.iloc[:1].assign(
        analysis_label="slow", band_lo_hz=1, band_hi_hz=4, band_power=3.0, band_power_fraction=np.nan
    )
    ppc = power.assign(spike_field_ppc=-0.02)
    p, _ = pub.spectral(power, ppc, ppc.assign(band="slow"))
    assert min(p.fig.axes[-2].get_xlim()) < -0.019
    assert min(p.fig.axes[-1].get_ylim()) < -0.019
    legacy = power.drop(columns=["band_lo_hz", "band_hi_hz"])
    p, caption = pub.spectral(legacy, ppc, ppc.assign(band="slow"))
    assert "recorded band names" in caption
    assert p.fig.axes[0].get_xlabel() == "Frequency band"
    assert p.fig.axes[0].get_xticklabels()[0].get_text() == "slow"
    assert p.fig.axes[-1].get_xticklabels()[0].get_text() == "slow"


def test_publication_writer_and_non_event_plates(tmp_path):
    from types import SimpleNamespace
    from ephysflow.downstream import CustomAnalysisWriter
    from ephysflow.provenance import full_sha256

    bundle = SimpleNamespace(
        lock_sha256="test",
        experimental_design="independent",
        recording_ids=["r"],
        pinned_input_fingerprints={},
    )
    phases = pd.DataFrame(
        dict(recording_id="r", unit_key=["u", "u"], phase=["pre", "post"], firing_rate_hz=[3.0, 4.0])
    )
    animals = pd.DataFrame(
        dict(
            group="g",
            inference_unit_id=np.repeat(list("abcde"), 2),
            analysis_label=["pre", "post"] * 5,
            firing_rate_hz=np.arange(10),
        )
    )
    sliding = animals.replace({"pre": "pre_b1", "post": "post_b1"})
    p, _ = pub.phases(phases, animals, ["pre", "post"], sliding)
    assert p.fig.axes[0].get_legend() is not None
    assert p.fig.axes[0].lines[0].get_color() == p.fig.axes[-1].lines[0].get_color()
    set_a = pd.DataFrame(
        dict(
            waveform_cluster=["W1", "W2"],
            trough_to_peak_ms_upsampled=[0.2, 0.5],
            negative_half_width_ms_upsampled=[0.11, 0.22],
        )
    )
    frac = animals.assign(analysis_label=["W1", "W2"] * 5, cluster_fraction=0.5)
    out = tmp_path / "custom"
    with CustomAnalysisWriter(bundle, out, command="test:plates") as writer:
        for name, data in [
            ("phases", phases),
            ("animals", animals),
            ("sliding", sliding),
            ("units", set_a),
            ("fraction", frac),
        ]:
            writer.write_table(name, data)
        for key, func, args, sources in [
            (
                "phases",
                pub.phases,
                (phases, animals, ["pre", "post"], sliding),
                ["phases", "animals", "sliding"],
            ),
            ("phenotype", pub.phenotype, (set_a, frac), ["units", "fraction"]),
        ]:
            pub.save(writer, key, func, *args, sources=sources)
    mf = json.loads((out / "run_manifest.json").read_text())
    for file, sha in mf["extra"]["output_fingerprints"].items():
        assert full_sha256(out / file) == sha
    assert len(mf["extra"]["figures"]) == 6


def test_waveform_scale_and_overlength_requests(tmp_path):
    raster = pd.DataFrame(
        dict(
            unit_key="u",
            unit_id=1,
            animal_id="a",
            event_name=["A", "B"],
            presentation=1,
            paired=True,
            spike_ms=3,
            start_ms=-50,
            stop_ms=50,
        )
    )
    psth = raster.assign(bin_start_s=-0.05, bin_stop_s=0.05, time_bin_center_s=0.0, mean_rate_hz=10.0)
    y = np.array([0.0, -5.0, 3.0, 1.0])
    waves = pd.DataFrame(
        dict(unit_key="u", time_ms=[-0.5, 0.0, 0.5, 1.0], mean_uV=y, p10_uV=y - 1, p90_uV=y + 1)
    )
    win = (-0.05, 0, 0, 0.05)
    pub.save(tmp_path, "examples", pub.examples, raster, waves, psth, ["A", "B"], win, sources=["raster"])
    text = (tmp_path / "figures/publication_examples.svg").read_text()
    assert "0.5 ms" in text and "µV pp" in text
    merged = raster.assign(unit_id="merge_cbb1a435169bd29a", animal_id="SWC_043",
                            merge_parents='["r__g__5","r__g__6"]')
    plate, _ = pub.examples(pd.concat([merged, raster.assign(unit_key="v")]), waves,
                            pd.concat([psth, psth.assign(unit_key="v")]), ["A", "B"], win)
    assert "Unit 5+6" in plate.fig.axes[0].get_title(loc="left")
    assert merged.unit_id.iloc[0] == "merge_cbb1a435169bd29a"
    with pytest.raises(ValueError, match="one or two"):
        pub.examples(raster, waves, psth, ["A", "B", "C"], win)
    with pytest.raises(ValueError, match="one or two"):
        pub.population(psth, None, None, None, ["A", "B", "C"], win)


def test_publication_report_checks_and_pins_all_assets(tmp_path, monkeypatch):
    from pathlib import Path
    from ephysflow.cli_human.result_figures import render_results
    from ephysflow.provenance import full_sha256, write_run_manifest

    monkeypatch.chdir(tmp_path)
    recipe = tmp_path / "recipes" / "test"
    figures = recipe / "figures"
    figures.mkdir(parents=True)
    lock = tmp_path / "bundle_lock.json"
    lock.write_text("{}")
    # This fixture isolates the recipe hashes. The CLI tests use a real review lock.
    monkeypatch.setattr(
        "ephysflow.core.bundle.verify_bundle_lock_status", lambda path: (True, "locked", "", {})
    )
    for ext in ["svg", "png", "pdf"]:
        (figures / f"publication_test.{ext}").write_bytes(b"test")
    (recipe / "data.csv").write_text("x\n1\n")
    (recipe / "publication_test.json").write_text(
        json.dumps({"source_tables": ["data.csv"], "caption": "test"})
    )
    hashes = {f.relative_to(recipe).as_posix(): full_sha256(f) for f in recipe.rglob("*") if f.is_file()}
    write_run_manifest(
        recipe / "run_manifest.json", "analyze:test", [lock], {}, extra={"output_fingerprints": hashes}
    )
    html = render_results(Path("."), ["test"], {})
    assert "Original recipe figures" not in html
    mf = json.loads((tmp_path / "report_figures/run_manifest.json").read_text())
    assert all(str(recipe / f) in mf["input_fingerprints"] for f in hashes)
    for ext in ["svg", "pdf"]:
        f = figures / f"publication_test.{ext}"
        f.write_bytes(b"tamper")
        with pytest.raises(RuntimeError, match="Figure changed"):
            render_results(tmp_path, ["test"], {})
        f.write_bytes(b"test")


def test_result_figures_keep_group_means_and_legend():
    from ephysflow.cli_human.result_figures import event_figure, trial_figure

    cfg = dict(
        event_name="stim", baseline_start_s=-0.2, baseline_stop_s=0, response_start_s=0, response_stop_s=0.1
    )
    data = pd.DataFrame(
        [
            dict(
                group=g,
                animal_id=i,
                recording_id=i,
                display_row=i + 1,
                inference_unit_id=i,
                presentation=j + 1,
                bin_start_s=0.1 * (j - 1),
                bin_stop_s=0.1 * j,
                baseline_centered_rate_hz=i + j,
                delta_rate_hz=i + j,
            )
            for i, g in enumerate(["ctrl"] * 3 + ["drug"] * 3)
            for j in range(2)
        ]
    )
    for draw in [event_figure, trial_figure]:
        ax = draw(data, cfg, "primary").axes[0]
        assert {t.get_text() for t in ax.get_legend().get_texts()} == {"ctrl", "drug"}
        means = {line.get_label(): line for line in ax.lines}
        assert means["ctrl"].get_color() != means["drug"].get_color()
        np.testing.assert_allclose(means["ctrl"].get_ydata(), [1, 2])
        np.testing.assert_allclose(means["drug"].get_ydata(), [4, 5])

    compact = trial_figure(data.loc[data.animal_id.isin([0, 1, 3, 4])], cfg, "primary")
    assert len(compact.axes) == 1 and compact.get_figheight() == pytest.approx(4.48)


def test_phenotype_display_labels_preserve_rotation():
    names = ["W1", "W2", "W3", "W4", "waveform_ambiguous"]
    units = pd.DataFrame(
        dict(waveform_cluster=names, trough_to_peak_ms_upsampled=0.2, negative_half_width_ms_upsampled=0.12)
    )
    animal = pd.DataFrame(
        dict(analysis_label=names, group="ctrl", inference_unit_id="a", cluster_fraction=0.2)
    )
    p, _ = pub.phenotype(units, animal)
    ticks = p.fig.axes[-1].get_xticklabels()
    assert ticks[-1].get_text() == "Ambiguous"
    assert all(t.get_rotation() == 30 and t.get_ha() == "right" for t in ticks)
