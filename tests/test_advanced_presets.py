"""Known-answer tests for advanced downstream measurements, including 16 simultaneous channels."""

from collections import defaultdict
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from ephysflow.downstream import ExposureClock, PhenotypeTaxonomyEngine
from ephysflow.downstream.advanced import read_targets, inputs, models, profiles, population, spatial, figures
from ephysflow.downstream.advanced.inputs import Session
from ephysflow.downstream.publication import save


def simulated():
    rng = np.random.default_rng(18)
    labels = np.arange(90) % 2
    times = np.arange(90) + 1.0
    edges = np.arange(9) * 0.025
    scale = np.exp(0.45 * rng.normal(size=(90, 1, 1)))
    x = rng.poisson(scale * (0.2 + labels[:, None, None] * 1.5) * np.ones((90, 8, 16)))
    roster = pd.DataFrame(
        dict(
            profile_id=range(1, 17),
            unit_key=[f"unit{i}" for i in range(16)],
            region=["A"] * 8 + ["B"] * 8,
            peak_channel_id=[f"c{i}" for i in range(16)],
            x_um=0.0,
            y_um=np.arange(16) * 40.0,
        )
    )
    e = pd.DataFrame(
        dict(
            event_id=[f"e{i}" for i in range(90)],
            event_time_s=times,
            event_name=np.where(labels, "stim", "omit"),
            trial_index=np.arange(90),
        )
    )
    tr = {
        key: np.repeat((times[:, None] + edges[None, :-1] + 0.004).ravel(), x[:, :, i].ravel())
        for i, key in enumerate(roster.unit_key)
    }
    return Session(
        "r", "m", "g", roster, None, tr, e, edges, x, np.zeros((90, 16)), np.ones((90, 16), bool), {}, 0, None
    )


def test_closed_masks_and_odd_even_are_preserved(monkeypatch):
    clock = ExposureClock("r", 5.0, analysis_spans_by_mask_key={"m": [(0, 1.1), (1.3, 5)]})
    monkeypatch.setattr(ExposureClock, "from_bundle", lambda *a, **kw: clock)
    roster = pd.DataFrame(dict(unit_key=["u"], mask_key=["m"], peak_channel_id=["c"]))
    events = pd.DataFrame(
        dict(
            event_name=["e"] * 4,
            recording_id=["r"] * 4,
            event_id=list("abcd"),
            event_time_s=[1.0, 2.0, 3.0, 4.0],
        )
    )
    fake = SimpleNamespace(
        recordings=pd.DataFrame(dict(recording_id=["r"], animal_id=["m"], group=["g"])),
        curated_units=lambda rid: roster,
        events=events,
        regions=pd.DataFrame(),
        geometry=pd.DataFrame(),
        unit_spike_trains=lambda rid: {"u": np.array([1.0, 1.1, 2.0, 2.2, 4.0])},
    )
    for key in ("recording_id", "event_id", "event_name"):
        events[key] = " " + events[key] + " "
    result = inputs.session(fake, "r", ["e"], (-0.2, 0.0), 0.2, 0.025, None)
    assert result.excluded == 0 and result.events.event_id.tolist() == list("abcd")
    assert result.common.tolist() == [False, True, True, True]
    assert np.isnan(result.counts[0]).all() and result.counts[1].sum() == 1
    # First surviving trial has original index 1 and remains in the even subset.
    row, curves = profiles.response(result, 0, "e")
    assert row["test_n_trials"] == 2 and row["train_n_trials"] == 1
    assert np.all(curves["train"] == 0) and row["test_change_hz"] == pytest.approx(5.0)
    assert row["signed_auc_spikes"] == pytest.approx(2 / 3)


def test_acg_and_correlogram_no_self_and_shift_control():
    v = profiles.acg([(np.array([0.01]), 0.011), (np.array([0.012]), 1.0)])
    np.testing.assert_array_equal(v, 0)
    const = np.zeros((12, 8, 2))
    const[:, 2, 0] = 1
    const[:, 3, 1] = 1
    rows = list(population.correlogram(const, np.zeros(12), 2))
    assert all(np.allclose(c, 0) for _, _, c in rows)
    assert max(rows, key=lambda r: r[1][0, 1])[0] == 1
    rng = np.random.default_rng(1)
    x = rng.poisson(1.0, (60, 4))
    x[:, 2:] = x[:, :2]
    basis, values, null, z = population.parallel_analysis(x, np.zeros(60), 3)
    assert basis.shape[1] >= 1 and values[0] > null


def test_dpca_condition_and_time_separate():
    m = np.zeros((2, 6, 3))
    m[:, :, 0] = np.arange(6)
    m[1, :, 1] = 5
    axes = population.demix(m)
    assert set(axes) == {"condition", "time"}
    np.testing.assert_allclose(np.diff(axes["condition"], axis=1), 0, atol=1.0e-10)
    np.testing.assert_allclose(axes["time"][0], axes["time"][1], atol=1e-10)


def test_linear_prediction_has_no_training_leakage():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(90, 5))
    y = x[:, 0]
    split = models.folds(y, True)
    assert len(split) == 3
    for train, test in split:
        assert np.min(abs(train[:, None] - test[None, :])) >= 2
        estimate, w = models.predict(x, y, train, x[test], True)
        altered = x.copy()
        altered[test] = 1e7
        np.testing.assert_array_equal(w, models.predict(altered, y, train, x[test], True)[1])
    assert models.blocked_score(x, y, split, True) > 0.94
    assert not models.folds(np.array(["a"] * 80 + ["b"] * 10))
    assert not models.folds(np.repeat(5.0, 100), True)


def test_sixteen_channels_decode_population_and_region(tmp_path):
    s = simulated()
    out = defaultdict(list)

    def note(*args):
        pass

    population.run_population(s, out, note, 1)
    models.run_models(s, out, note, 1, None, False)
    spatial.regional(s, out, note, 8)
    assert out["prediction_scores"][0]["heldout"] > 0.9
    assert len(out["pair_synchrony"]) == 120
    assert len(out["regional_prediction"]) == 8
    assert len(out["population_path"]) == 16 and len(out["prediction_time"]) == 64
    assert sum(r["n"] for r in out["prediction_confusion"]) == 90
    assert len(out["encoding"]) == 16
    assert np.mean([r["poisson_deviance_explained"] for r in out["encoding"]]) > 0
    t = {k: pd.DataFrame(v).assign(session_index=1) for k, v in out.items()}
    t["session_coverage"] = pd.DataFrame(
        dict(session_index=[1], recording_id=["r"], units=[16], trials_common=[90])
    )
    assert len(save(tmp_path, "regional", figures.regional, t, {}, [1], sources=["regional_prediction"])) == 3
    s.roster.region = "A"
    empty = defaultdict(list)
    spatial.regional(s, empty, note, 8)
    assert not empty["regional_prediction"]


def test_dense_regional_directions_stay_aligned_with_missing_fits():
    from itertools import permutations

    pairs = list(permutations(["BST", "HY", "LPO", "NDB", "PS"], 2))
    t = {
        "session_coverage": pd.DataFrame(
            dict(session_index=[1], recording_id=["r"], units=[109], trials_common=[49])
        ),
        "regional_lag": pd.DataFrame(
            [(1, a, b, 0.025, i / 20) for i, (a, b) in enumerate(pairs)],
            columns=["session_index", "from_region", "to_region", "delay_s", "residual_r"],
        ),
    }
    assert list(figures._regional_pages(t, [1])) == [([1], pairs)]
    plate, _ = figures.regional(t, {}, [1])
    assert sum(s.get_text() == "Insufficient data" for ax in plate.fig.axes for s in ax.texts) == 2
    plate.fig.clear()
    t["regional_prediction"] = pd.DataFrame(
        [(1, a, b, 1, i / 40, -i / 20) for i, (a, b) in reversed(list(enumerate(pairs))) if i != 3],
        columns=["session_index", "from_region", "to_region", "rank", "heldout_r2", "shift_r2"],
    )
    plate, _ = figures.regional(t, {}, [1])
    a, b, c = [ax for ax in plate.fig.axes if ax.images]
    assert [tick.get_text() for tick in a.get_yticklabels()] == [f"{u} → {v}" for u, v in pairs]
    assert a.get_xticklabels()[0].get_text() == "25"
    assert b.images[0].get_clim() == c.images[0].get_clim()
    assert b.images[0].get_array()[4, 0] == pytest.approx(0.1)
    for ax in (b, c):
        assert np.ma.is_masked(ax.images[0].get_array()[3, 0])
        assert ax.get_legend() is None
    plate.fig.clear()


def test_regional_pagination_keeps_every_direction():
    from itertools import permutations

    pairs = list(permutations("ABCDEFG", 2))
    t = {
        "regional_lag": pd.DataFrame(
            [(1, "A", "B"), *((2, a, b) for a, b in pairs), (3, "C", "D")],
            columns=["session_index", "from_region", "to_region"],
        )
    }
    assert list(figures._regional_pages(t, [1, 2, 3])) == [
        ([1], None),
        ([2], pairs[:36]),
        ([2], pairs[36:]),
        ([3], None),
    ]


def test_region_prediction_rejects_pure_condition_confound():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(100, 4))
    labels = np.arange(100) % 2
    y = np.column_stack([x[:, 0], -x[:, 0]])
    r = spatial.predict_regions(x, y, labels, 2)
    assert r[0]["heldout_r2"] > 0.9 and r[0]["shift_r2"] < 0.25
    assert not spatial.predict_regions(x, np.tile(labels[:, None], (1, 3)), labels, 5)


def test_csd_quadratic_and_geometry_guards():
    x = np.arange(5) * 0.04
    np.testing.assert_allclose(spatial.relative_csd(4 * x * x + 2 * x + 1, 40), -8)
    geometry = {str(i): dict(x_um=0, y_um=40 * i) for i in range(5)}
    mapping = {k: "A" for k in geometry}
    assert len(list(spatial.columns(geometry, list(geometry), mapping, "y_um"))) == 3
    assert not list(spatial.columns(geometry, list("0134"), mapping, "y_um"))
    mapping["2"] = "B"
    assert not list(spatial.columns(geometry, list(geometry), mapping, "y_um"))


def test_csd_mask_and_prestimulus_offset(monkeypatch):
    s = simulated()
    fs = 1000
    traces = np.zeros((92000, 3))
    traces[:, 1] = 37.0
    for onset in s.events.event_time_s:
        traces[int(fs * onset) : int(fs * onset) + 200, 1] += 1.0
    data = dict(
        traces_uV=traces, fs_hz=fs, start_time_s=0.0, channel_ids=list("abc"), rereference_mode="none"
    )
    bundle = SimpleNamespace(
        geometry=pd.DataFrame(dict(channel_id=list("abc"), x_um=0, y_um=[0, 40, 80])),
        regions=pd.DataFrame(dict(channel_id=list("abc"), stream_id="LFP", region="A")),
        recordings=pd.DataFrame(
            dict(recording_id=["r"], lfp_input_reference="hardware_native", wb_input_reference="bipolar")
        ),
        lfp_traces=lambda rid: data,
        lfp_source_domain=lambda rid: "LFP",
    )

    class Clock:
        active_start_s = 0.0
        active_stop_s = 92.0

        def clean_spans(self, a, b, mask_key):
            return [(1.05, b)] if mask_key == "b" else [(a, b)]

    monkeypatch.setattr(ExposureClock, "from_bundle", lambda *a, **k: Clock())
    out = defaultdict(list)
    spatial.spatial(bundle, s, out, lambda *args: None, "y_um", (-0.2, 0.0))
    assert {v["n_trials"] for v in out["laminar_csd"]} == {44, 45}
    for v in out["laminar_csd"]:
        assert v["change_uv_mm2"] == pytest.approx(1250)
    for source, field in (("WBC", "wb_input_reference"), ("LFP", "lfp_input_reference")):
        bundle.lfp_source_domain = lambda rid, domain=source: domain
        for mode in ("bipolar", "unknown", "online_car", "online_cmr", None):
            bundle.recordings[field] = mode
            bad = defaultdict(list)
            notes = []
            spatial.spatial(bundle, s, bad, lambda *msg: notes.append(msg), "y_um", (-0.2, 0.0))
            assert not bad["laminar_csd"] and notes[-1][:2] == ("csd", "insufficient")
        bundle.recordings[field] = "hardware_native"
        assert spatial.native_input(bundle, "r")


def test_stable_activity_and_shape_classes_replicate():
    rng = np.random.default_rng(2)
    n = 120
    cls = np.repeat([-1, 1], n // 2)
    recs = pd.DataFrame(dict(recording_id=["a", "b", "c"], animal_id=["m", "n", "o"]))
    d = pd.DataFrame(
        dict(unit_key=[str(i) for i in range(n)], recording_id=list("abc") * 40, animal_id=list("mno") * 40)
    )
    engine = PhenotypeTaxonomyEngine(n_subsamples=6, k_max=2)
    curves = {}
    for phase, part in [("early", "train"), ("late", "test")]:
        d[phase + "_spikes"] = 100
        d[part + "_n_trials"] = 30
        for feature in profiles.ACT:
            d[phase + "_" + feature] = cls + rng.normal(size=n) * 0.1
        curves[part] = (
            cls[:, None] * np.array([1, 2, 2, 1, 1, 2, 2, 1])[None, :] + rng.normal(size=(n, 8)) * 0.1
        )
    for kind in ["activity", "response"]:
        groups, diag, info = profiles.check_family(engine, d, curves, kind, recs, 50, 4)
        assert info["selected_k"] == 2 and info["replication_ari"] == pytest.approx(1)
        assert groups.nunique() == 2 and len(diag) == 2
    d["early_spikes"] = 1
    groups, _, info = profiles.check_family(engine, d, curves, "activity", recs, 50, 4)
    assert info["selected_k"] == 1 and set(groups) == {"insufficient_data"}


def test_external_target_mapping_rejects_ambiguity(tmp_path):
    path = tmp_path / "labels.csv"
    bundle = SimpleNamespace(events=pd.DataFrame(dict(recording_id=["r"], event_id=["a"])))
    path.write_text("recording_id,event_id,target\nr,a,3\nr,a,2\n")
    with pytest.raises(ValueError, match="ambiguous"):
        read_targets(path, bundle, True)
    path.write_text("recording_id,event_id,target\nr,b,3\n")
    with pytest.raises(ValueError, match="unknown"):
        read_targets(path, bundle, True)


def test_numeric_targets_reorder_subset_and_recover_behaviour():
    s = simulated()
    targets = pd.DataFrame(
        dict(recording_id="r", event_id=s.events.event_id, target=s.rates.mean(axis=(1, 2)))
    )
    targets = targets.iloc[4:].sample(frac=1, random_state=9)
    s.events["event_id"] = " " + s.events.event_id + " "
    out = defaultdict(list)
    models.run_models(s, out, lambda *a: None, 9, targets, True)
    assert out["prediction_scores"][0]["metric"] == "R2"
    assert out["prediction_scores"][0]["heldout"] > 0.95
    assert len(out["prediction_trials"]) == 86
    assert not out["prediction_confusion"]
    assert np.isfinite(out["prediction_time"][0]["heldout"])


def test_activity_interval_ticks_and_missing_fano(tmp_path):
    d = pd.DataFrame(
        dict(profile_id=[1], animal_id=["x"], region=["r"], activity_group=["insufficient_data"])
    )
    for phase in ["early", "late", "full"]:
        for key in ["rate_hz", "cv2", "short_isi"]:
            d[phase + "_" + key] = 0.3
    tables = {
        "unit_profiles": d,
        "profile_isi": pd.DataFrame(
            dict(profile_id=1, upper_ms=[1.0, 10.0, 100.0, 1000.0, np.nan], intervals=[1, 3, 2, 1, 1])
        ),
    }
    save(
        tmp_path,
        "activity",
        figures.activity,
        tables,
        {"activity_phase": None},
        sources=["unit_profiles", "profile_isi"],
    )
    svg = (tmp_path / "figures/publication_activity.svg").read_text()
    assert "mathdefault" not in svg and "1000" in svg


def test_ensemble_plate_survives_skipped_pair_export(tmp_path):
    tables = {
        "session_coverage": pd.DataFrame(
            dict(session_index=[1], recording_id=["r"], units=[260], trials_common=[100])
        ),
        "ensemble_spectrum": pd.DataFrame(
            dict(session_index=1, component=[1, 2], eigenvalue=[12.0, 3.0], null_max_q95=5.0)
        ),
    }
    assert (
        len(save(tmp_path, "synchrony", figures.synchrony, tables, {}, [1], sources=["ensemble_spectrum"]))
        == 3
    )


def test_stream_overrides_geometry_and_shared_channel_ids():
    f = pd.DataFrame(
        dict(
            channel_id=[" 1 ", "1", 1, 2],
            recording_id=["", "r", "r", "r"],
            stream_id=["WBC", "", " lfp ", None],
            x_um=[101, 1, 2, 5],
        )
    )
    assert inputs.channel_map(f, "r", "WBC")["1"]["x_um"] == 1
    assert inputs.channel_map(f, "r", "LFP")["1"]["x_um"] == 2
    assert inputs.channel_map(f, "r", "LFP")["2"]["x_um"] == 5
    with pytest.raises(ValueError, match="Ambiguous"):
        inputs.channel_map(pd.concat([f, f.tail(1)]), "r", "LFP")
    g = {str(i): dict(x_um=0, y_um=v, shank_id=np.nan) for i, v in enumerate([0, 5, 38.33, 71.66, 104.99])}
    triples = list(spatial.columns(g, list(g), dict.fromkeys(g, "A"), "y_um"))
    assert [k[0] for k in triples] == ["", ""]
    assert triples[0][3] == pytest.approx(33.33)


def test_active_interval_limits_and_invalid_exposure(monkeypatch):
    clock = ExposureClock(
        "r", 10, active_start_s=2, active_stop_s=9, analysis_spans_by_mask_key={"m": [(2, 4), (8, 9)]}
    )
    monkeypatch.setattr(ExposureClock, "from_bundle", lambda *a, **k: clock)
    roster = pd.DataFrame(
        dict(unit_key=["u"], mask_key=["m"], peak_channel_id=["ch"], recording_id=["r"], unit_id=["1"])
    )
    fake = SimpleNamespace(
        recordings=pd.DataFrame(dict(recording_id=["r"], animal_id=["a"], group=["g"])),
        curated_units=lambda _: roster,
        unit_spike_trains=lambda _: {"u": np.arange(0, 10, 0.01)},
        geometry=pd.DataFrame(),
        regions=pd.DataFrame(),
        events=pd.DataFrame(),
    )
    s = inputs.session(fake, "r", [], (-0.2, 0), 0.2, 0.025, None)
    assert s.span == (2, 9)
    row, acg, _, _, hist = profiles.extract(s, pd.DataFrame(), None)[0]
    assert not row["activity_estimable"] and np.isnan(acg).all() and np.isnan(hist).all()
    assert all(
        np.isnan(row[k]) for k in ["full_rate_hz", "fano_1s", "pause_fraction_500ms", "burst_fraction_8ms"]
    )


def test_high_dimensional_delayed_stimulus_and_unequal_repeats():
    rng = np.random.default_rng(918)
    signal = np.zeros((2, 8, 97))
    signal[:, 3:6, :34] = np.array([-4.0, 4.0])[:, None, None]
    reps = [rng.normal(size=(n, 8, 97)) * 0.45 + mean for n, mean in zip([100, 9], signal)]
    projection = population.demix(np.stack([v.mean(0) for v in reps]), reps)["condition"]
    change = abs(np.diff(projection, axis=0)[0])
    assert change[:3].max() < 0.1 * change[3:6].min() and change[3:6].min() > 15


def test_shift_controls_uniform_rebin_and_singleton_exclusion():
    s = simulated()
    s.edges = np.linspace(0, 0.2, 20)
    s.counts = np.stack(
        [
            np.diff(np.searchsorted(s.trains[k], s.events.event_time_s.to_numpy()[:, None] + s.edges), axis=1)
            for k in s.roster.unit_key
        ],
        axis=-1,
    )
    out = defaultdict(list)
    models.run_models(s, out, lambda *a: None, 27, None, False)
    times = np.unique([r["train_s"] for r in out["prediction_time"]])
    np.testing.assert_allclose(np.diff(times), 0.2 / 16)
    scores = out["prediction_scores"][0]
    values = sorted(r["score"] for r in out["prediction_shifts"])
    assert scores["shift_q95"] == values[int(np.ceil(0.95 * (len(values) - 1)))]
    assert scores["n_shifts"] == 87 and 0 < scores["shift_p"] <= 1
    assert min(abs(r["lag_trials"]) for r in out["prediction_shifts"]) == 2
    assert out["prediction_by_size"][0]["n_draws"] == 16
    x = s.rates.mean(axis=1)[:, :3]
    labels = np.zeros(90, int)
    labels[[1, 32, 36, 62, 66, 72]] = 1
    result = spatial.predict_regions(x, x, labels, 4)
    assert result[0]["n_shiftable"] == 89 and result[-1]["matched_r2"] > 0.95


def test_depth_float_rows_no_contact_and_single_trial_type():
    meta = pd.DataFrame(dict(session_index=[1], recording_id=["test"], units=[0], trials_common=[0]))
    d = dict(session_coverage=meta)
    assert figures.depth(d, {"events": []}, [1])[0].fig.axes
    d["laminar_csd"] = pd.DataFrame(
        dict(
            session_index=1,
            shank="",
            region="S1",
            axis="y_um",
            column_um=17.5,
            coordinate_um=[0.0, 33.33, 66.66, 99.99],
            spacing_um=33.33,
            condition="test",
            center_s=0.01,
            change_uv_mm2=[1, 2, 3, 4],
        )
    )
    plate, _ = figures.depth(d, {"events": ["test"], "post_s": 0.02}, [1])
    assert not any(t.get_text() == "c" for t in plate.fig.texts)
    values = np.concatenate([im.get_array().ravel() for ax in plate.fig.axes for im in ax.images])
    np.testing.assert_allclose(values * 1000, [1, 2, 3, 4])
    assert any("x = 17.5" in ax.get_title(loc="left") for ax in plate.fig.axes)
    d = {k: pd.concat([data, data.assign(session_index=2)], ignore_index=True) for k, data in d.items()}
    plate, _ = figures.depth(d, {"events": ["test"], "post_s": 0.02}, [1, 2])
    assert [t.get_text() for t in plate.fig.texts if len(t.get_text()) == 1] == list("abcd")


def test_spontaneous_pca_and_umap_use_available_features(monkeypatch):
    from ephysflow.downstream.advanced import embedding

    rng = np.random.default_rng(42)
    captured = []

    def project(x, seed):
        captured.append(x.shape)
        return x[:, :2]

    monkeypatch.setattr(embedding, "project", project)
    records = []
    for i in range(22):
        d = dict(
            unit_key=f"u{i}",
            recording_id="r",
            region="A",
            animal_id="m",
            group="g",
            full_log_rate=rng.random(),
            full_rate_hz=rng.random(),
            full_cv2=rng.random(),
            full_short_isi=rng.random(),
            train_change_hz=np.nan,
            test_change_hz=np.nan,
            train_n_trials=0,
            test_n_trials=0,
            trough_to_peak_ms_upsampled=rng.random(),
            negative_half_width_ms_upsampled=rng.random(),
            peak_to_trough_ratio_upsampled=rng.random(),
        )
        records.append(
            (
                d,
                np.ones(50),
                None,
                {k: np.full(8, np.nan) for k in ("train", "test", "all")},
                np.ones(len(profiles.ISI_EDGES_MS) - 1),
            )
        )
    t = profiles.profile_tables(
        records,
        pd.DataFrame(dict(recording_id=["r"], animal_id=["m"])),
        np.arange(9),
        1,
        50,
        4,
        True,
        has_event=False,
    )
    assert (
        captured == [(22, 5)]
        and t["unit_profiles"][["joint_pc1", "joint_pc2", "umap1", "umap2"]].notna().all().all()
    )
    plate, caption = figures.joint(t, {"events": []})
    by_rate = next(ax for ax in plate.fig.axes if ax.get_xlabel() == "Rate (Hz)")
    assert by_rate.has_data() and "Odd and even" not in caption
    statuses = [label for _, label, _ in figures.group_style(t["unit_profiles"], "activity_group")]
    assert statuses == ["Unclustered"]


def test_advanced_cli_review_lock_empty_and_scope(tmp_path):
    import json
    from typer.testing import CliRunner
    from ephysflow.cli import app
    from ephysflow.cli_human.excel_sheet import read_excel_workbook, write_excel_workbook
    from ephysflow.downstream.advanced import run_advanced
    from ephysflow.paths import RecordingLayout

    runner = CliRunner()
    raw = tmp_path / "raw"
    raw.mkdir()
    project = tmp_path / "p"
    rng = np.random.default_rng(5)
    for k in range(2):
        signal = rng.normal(0, 8, (200000, 3)).astype("float32")
        wave = -120 * np.exp(-(((np.arange(13) - 4) / 1.4) ** 2)) + 30 * np.exp(
            -(((np.arange(13) - 8) / 2) ** 2)
        )
        for i in range(4000, 190000, 2500):
            signal[i : i + 13] += wave[:, None]
        np.save(raw / f"M{k}.npy", signal)

    def call(*args):
        r = runner.invoke(app, [str(a) for a in args])
        assert r.exit_code == 0, (r.output, r.exception)

    call("init", "--raw-dir", raw, "--out", project, "--fs", 10000)
    workbook = project / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(workbook)
    sheets["Recordings"] = sheets["Recordings"].assign(
        group="G",
        animal_id=["m", "n"],
        wb_input_reference="hardware_native",
        lfp_input_reference="hardware_native",
    )
    hw = sheets["Hardware"].set_index("key")
    for key, value in dict(
        experimental_design="independent",
        electrode_type="microwire",
        sorting_mode="per_channel",
        sorter_name="mock_threshold",
        spike_reference="none",
    ).items():
        hw.loc[key, "value"] = value
    sheets["Hardware"] = hw.reset_index()
    write_excel_workbook(workbook, sheets)
    call("precheck", project)
    call("upstream", project)
    assert runner.invoke(app, ["advanced", str(project)]).exit_code != 0
    deriv = project / "derivatives"
    for i, rid in enumerate(sheets["Recordings"].recording_id):
        review = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold").review
        rows = pd.read_csv(review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        rows["reviewer"] = "synthetic-test"
        rows["decision"] = "retain" if i else "excluded"
        rows.to_csv(review / "curation_overrides.csv", index=False)
    call("resume", project)
    for reserved in ["metadata/sub", "recordings/M0", "recipes/evoked-psth/figures"]:
        with pytest.raises(ValueError, match="dedicated results"):
            run_advanced(deriv, deriv / reserved)
    alias = tmp_path / "alias"
    alias.symlink_to(deriv / "recordings", target_is_directory=True)
    with pytest.raises(ValueError, match="dedicated results"):
        run_advanced(deriv, alias / "M0")
    out = tmp_path / "advanced"
    call("advanced", project, "--output-dir", out)
    m = out / "run_manifest.json"
    manifest = json.loads(m.read_text())
    assert (
        manifest["config"]["scope"] == "legacy"
        and "train_change_hz" not in manifest["config"]["embedding_features"]
    )
    assert sorted(pd.read_csv(out / "session_coverage.csv").units) == [0, 3]
    assert (out / "figures/publication_joint.svg").exists()
    manifest["config"]["scope"] = "extended"
    m.write_text(json.dumps(manifest))
    before = m.read_bytes()
    with pytest.raises(ValueError, match="review scope"):
        run_advanced(deriv, out)
    assert m.read_bytes() == before


def test_render_every_advanced_preset(tmp_path):
    from ephysflow.downstream import CustomAnalysisWriter

    s = simulated()
    s.roster = s.roster.assign(
        recording_id="r",
        animal_id="m",
        group="g",
        unit_id=range(16),
        mask_key="m",
        waveform_metric_valid=True,
        trough_to_peak_ms_upsampled=np.linspace(0.2, 0.5, 16),
        negative_half_width_ms_upsampled=np.linspace(0.1, 0.2, 16),
        peak_to_trough_ratio_upsampled=0.6,
    )
    s.clock = ExposureClock("r", 92.0)
    s.span = (0.0, 92.0)
    rows = profiles.extract(s, pd.DataFrame(), "stim")
    tables = profiles.profile_tables(
        rows, pd.DataFrame(dict(recording_id=["r"], animal_id=["m"])), s.edges, 1, 50, 4, False
    )
    out = defaultdict(list)

    def note(*args):
        pass

    population.run_population(s, out, note, 1)
    models.run_models(s, out, note, 1, None, False)
    spatial.regional(s, out, note, 8)
    tables.update({k: pd.DataFrame(v).assign(session_index=1) for k, v in out.items() if v})
    tables["session_coverage"] = pd.DataFrame(
        dict(session_index=[1], recording_id=["r"], units=[16], trials_common=[90])
    )
    tables["spatial_positions"] = s.roster.assign(session_index=1)
    bundle = SimpleNamespace(
        lock_sha256="test",
        experimental_design="independent",
        recording_ids=["r"],
        pinned_input_fingerprints={},
    )
    dest = tmp_path / "analysis"
    with CustomAnalysisWriter(bundle, dest, command="test:presets") as writer:
        for name, data in tables.items():
            writer.write_table(name, data)
        files = figures.render(
            writer,
            tables,
            dict(events=["stim", "omit"], scope="legacy", activity_phase=None, post_s=0.2, seed=1),
        )
    assert len(files) == 27
    for ext in ["png", "svg", "pdf"]:
        assert len(list((dest / "figures").glob(f"publication_*.{ext}"))) == 9


def test_tetrode_coverage_keeps_identical_local_offsets_separate():
    s = simulated()
    s.roster["y_um"] = np.tile([0, 0, 12.5, 12.5], 4)
    s.roster["x_um"] = np.tile([0, 12.5, 0, 12.5], 4)
    bundle = SimpleNamespace(tetrode_groups={f"TT{i}": [f"c{4*i+j}" for j in range(4)] for i in range(4)})
    out = defaultdict(list)
    spatial.spatial(bundle, s, out, lambda *args: None, None, (-0.2, 0.0))
    pos = pd.DataFrame(out["spatial_positions"]).assign(session_index=1)
    assert pos.groupby(["tetrode", "wire_index"]).size().tolist() == [1] * 16
    meta = pd.DataFrame(dict(session_index=[1], recording_id=["r"], units=[16], trials_common=[0]))
    plate, caption = figures.depth(dict(session_coverage=meta, spatial_positions=pos), {"events": []}, [1])
    assert "tetrode" in caption
    assert len(plate.fig.axes[0].collections[0].get_offsets()) == 16
    assert list(plate.fig.axes[1].collections[-1].get_offsets()[:, 1]) == [4, 4, 4, 4]
