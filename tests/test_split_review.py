"""Fixtures are invented spike trains and simulated decisions on synthetic signals only."""

import csv
import json
import numpy as np
import pandas as pd
import pytest
from ephysflow.pair_review import FIELDS, load_source, validate_decisions, digest
from ephysflow.split_screen import screen
from ephysflow.downstream import load_canonical_bundle


@pytest.mark.parametrize("decision", ["merge", "separate"])
def test_pairs_through_cli(tmp_path, monkeypatch, decision):
    from typer.testing import CliRunner
    from ephysflow.cli import app
    from ephysflow.cli_human.excel_sheet import read_excel_workbook, write_excel_workbook

    ss = pytest.importorskip("spikeinterface.sorters")
    pytest.importorskip("mountainsort5")
    raw = tmp_path / "raw"
    raw.mkdir()
    fs = 20000
    rng = np.random.default_rng(617)
    t = np.arange(5000, fs * 12 - 5000, 350)
    split = rng.random(len(t)) > 0.5
    times = {1: t[split], 2: t[~split], 3: np.arange(6700, fs * 12 - 3400, 1121)}
    x = rng.normal(0, 7, (fs * 12, 4)).astype("float32")
    for k, frames in times.items():
        for f in frames:
            x[f - 5 : f + 6] += np.outer(
                -np.exp(-(np.arange(-5, 6) ** 2) / 6), [156, 63, 22, 8] if k != 3 else [3, 9, 20, 159]
            )
    np.save(raw / "demo.npy", x)

    class Sorted:
        def get_unit_ids(self):
            return list(times)

        def get_unit_spike_train(self, unit_id, segment_index):
            return times[unit_id]

    calls = []

    def simulate(*args, **kwargs):
        calls.append(True)
        return Sorted()

    monkeypatch.setattr(ss, "run_sorter", simulate)
    runner = CliRunner()

    def run(*args, ok=True):
        result = runner.invoke(app, list(map(str, args)), catch_exceptions=False)
        if ok:
            assert not result.exit_code, result.output
        return result

    src = tmp_path / "src"
    run("init", "--raw-dir", raw, "--out", src, "--fs", fs)
    book = src / "experiment_sheet.xlsx"
    wb = read_excel_workbook(book)
    rec = wb["Recordings"]
    rec["animal_id"] = "a1"
    rec["group"] = "g"
    rec["group_index"] = 1
    rec["wb_input_reference"] = "hardware_native"
    rec["lfp_input_reference"] = "hardware_native"
    rec["channel_ids"] = "c1,c2,c3,c4"
    wb["Geometry"] = pd.DataFrame(
        dict(channel_id=["c1", "c2", "c3", "c4"], x_um=[0] * 4, y_um=np.arange(4) * 20)
    )
    h = wb["Hardware"].set_index("key")
    for k, v in dict(
        experimental_design="independent",
        electrode_type="silicon_probe",
        sorting_mode="grouped",
        spike_reference="none",
        sorter_name="mountainsort5",
        enable_channel_mua="false",
    ).items():
        h.loc[k, "value"] = v
    wb["Hardware"] = h.reset_index()
    write_excel_workbook(book, wb)
    import yaml

    cfg = src / "project.yaml"
    cfg.write_text(yaml.safe_dump({**yaml.safe_load(cfg.read_text()), "config_path": "sort.yaml"}))
    (src / "sort.yaml").write_text(
        "sorting:\n  n_jobs: 1\n  primary_sorter: mountainsort5\nquality:\n  profile: neuropixels\n"
    )
    run("precheck", src)
    run("upstream", src)
    d = src / "derivatives"
    pairhtml = d / "split_review.html"
    assert pairhtml.is_file()
    html = pairhtml.read_text()
    assert "Pending" in html and "±100 ms" in html and "alternating firing" in html and 'lang="en"' in html
    run("split-review", src)
    assert pairhtml.read_text() == html
    assert "pending_pairs" in run("status", src, "--json").output

    def units(project):
        f = next(project.glob("derivatives/recordings/*/review/grouped/curation_overrides_template.csv"))
        out = project / "test_review.csv"
        pd.read_csv(f, dtype=str).assign(reviewer="SYNTHETIC", decision="retain").to_csv(out, index=False)
        return out

    first = units(src)
    with pytest.raises(ValueError, match="Pending split"):
        run("resume", src, "--review-csv", first)
    folder = next(d.rglob("quality_metrics_automatic.parquet")).parent
    source = load_source("demo", folder)
    assert len(source.pairs) == 1
    pair = source.pairs[0]
    pair_file = tmp_path / "pairs.csv"
    fields = [
        source.rid,
        pair["unit_key_a"],
        pair["unit_key_b"],
        digest([source.source, pair]),
        decision,
        "SYNTHETIC",
        "test",
    ]
    with pair_file.open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(FIELDS)
        w.writerow(fields)
    dst = tmp_path / "destination"
    with pytest.raises(ValueError, match="new project"):
        run("apply-pairs", src, "--pair-csv", pair_file, "--out", src)
    run("apply-pairs", src, "--pair-csv", pair_file, "--out", dst)
    assert len(calls) == 1 and pairhtml.read_text() == html
    target = dst / "derivatives"
    assert not (target / "bundle_lock.json").exists()
    with pytest.raises(ValueError, match="re-sorting"):
        run("upstream", dst, "--force")
    assert not (target / "split_review.html").exists()
    if decision == "separate":
        run("resume", dst, "--review-csv", units(dst), "--unit-scope", "extended")
        b = load_canonical_bundle(target, verify_hashes=True)
        assert b.entry("demo")["split_screen"]["n_separate"] == 1
        assert b.pair_review("demo")["history"][0]["decisions"][0]["decision"] == "separate"
        assert set(b.unit_spike_trains("demo")) == set(source.metrics.unit_key)
        return
    assert "Merged from" in (target / "cohort_unit_review.html").read_text()
    f = next(target.rglob("quality_metrics_automatic.parquet"))
    data = pd.read_parquet(f)
    assert len(data) == 2
    row = data[data.unit_id.str.startswith("merge_")].iloc[0]
    assert row.num_spikes == len(t) and row.rp_status == "supported"
    assert row.quality_grade in ("A", "B") and len(json.loads(row.merge_parents)) == 2
    assert row.local_separation > 0.9 and row.waveform_metric_valid
    assert not (d / "bundle_lock.json").exists()
    with pytest.raises(RuntimeError):
        run("resume", dst, "--review-csv", first)
    run("resume", dst, "--review-csv", units(dst), "--unit-scope", "extended")
    b = load_canonical_bundle(target, verify_hashes=True)
    assert b.entry("demo")["split_screen"]["n_merge"] == 1
    np.testing.assert_allclose(b.unit_spike_trains("demo")[row.unit_key], t / fs, rtol=0, atol=1e-12)
    assert not {pair["unit_key_a"], pair["unit_key_b"]}.intersection(b.unit_spike_trains("demo"))
    evidence = f.parent / "pair_review.json"
    evidence.write_text("{}")
    with pytest.raises((ValueError, RuntimeError)):
        load_canonical_bundle(target, verify_hashes=True)


@pytest.mark.parametrize("lag,weak", [(0.01, False), (0.03, True)])
def test_split_control_and_gaps(lag, weak):
    wave = json.dumps(dict(channel_ids=["a", "b"], t_ms=[-1, 1], wave=[[0, -1, 1, 0], [0, -2, 2, 0]]))
    t = np.arange(0.1, 20.0, 2 * lag)
    units = pd.DataFrame(
        dict(
            recording_id="r",
            unit_key=["r__g__1", "r__g__2"],
            mask_key="g",
            num_spikes=len(t),
            quality_grade=["A", "B"],
            review_evidence_json=wave,
            peak_channel_id="a",
        )
    )
    iv = pd.DataFrame([dict(recording_id="r", mask_key="g", analysis_start_s=0.0, analysis_stop_s=21.0)])

    def trains(dt):
        return pd.concat(
            [
                pd.DataFrame(dict(recording_id="r", unit_key=k, time_s=t + d, mask_key="g"))
                for k, d in zip(units.unit_key, [0, dt])
            ]
        )

    (p,) = screen(units, trains(lag), iv)
    assert p["weak_flanks"] == weak and p["observed"] == 0 and p["pooled_short"] == 0
    assert not screen(units, trains(0.0001), iv)
    assert not screen(units, trains(0.001), iv)
    assert not screen(units.assign(quality_grade=["A", "C"]), trains(lag), iv)
    assert not screen(units.assign(mask_key=["g", "h"]), trains(lag), iv)
    assert not screen(units.assign(peak_channel_id=["c", "a"]), trains(lag), iv)
    with pytest.raises(ValueError, match="exposure"):
        screen(units, trains(lag), iv.assign(analysis_start_s=1.0))
    with pytest.raises(ValueError, match="Cross-recording"):
        screen(units, trains(lag).assign(recording_id="q"), iv)


def test_reviewed_conflicts_and_stale_evidence():
    src = {"manifest": "v1"}
    candidates = [
        dict(recording_id="r", mask_key="g", unit_key_a="r__g__1", unit_key_b=f"r__g__{i}") for i in [2, 3]
    ]
    rows = [
        dict(zip(FIELDS, ["r", p["unit_key_a"], p["unit_key_b"], digest([src, p]), "merge", "test", ""]))
        for p in candidates
    ]
    with pytest.raises(ValueError, match="multiple"):
        validate_decisions(rows, candidates, src)
    rows[1]["decision"] = "separate"
    validate_decisions(rows, candidates, src)
    for invalid in [
        rows[:1],
        [rows[0], rows[0]],
        [dict(rows[0], reviewer=" "), rows[1]],
        [dict(rows[0], decision="pending"), rows[1]],
    ]:
        with pytest.raises(ValueError):
            validate_decisions(invalid, candidates, src)
    with pytest.raises(ValueError, match="Stale"):
        validate_decisions(rows, candidates, dict(manifest="v2"))
    candidates[1]["unit_key_b"] = "r__h__3"
    with pytest.raises(ValueError, match="Cross-mask"):
        validate_decisions(rows, candidates, src)


def test_split_timing_observes_half_open_spans_and_exact_boundaries():
    from ephysflow.split_screen import _timing

    x = np.arange(100000.0, 100012.0, 0.02)
    spans = [(100000.0, 100013.0)]
    assert _timing(x, x + 0.0005, spans) is None
    edge = _timing(x, x + 0.002, spans)
    assert edge["pooled_short"] == edge["observed"] == 0
    # Spikes across an artifact cut must never enter the same ISI or CCG.
    a = np.r_[x, 100013.9999]
    b = np.r_[x + 0.01, 100014.0001]
    assert _timing(a, b, [(100000.0, 100014.0), (100014.0, 100015.0)])["observed"] == 0
    assert _timing(a, b, [(100000.0, 100015.0)]) is None


def test_wide_correlograms_keep_direction_and_remove_self():
    from ephysflow.sua_quality import lag_histogram

    t = np.array([0.01, 0.051, 0.092, 0.133, 0.175])
    spans = [(0, 0.1), (0.1, 0.18)]
    auto = lag_histogram(t, t, spans, autocorrelation=True, bin_s=0.002)
    assert sum(auto) == 8 and not auto[50]
    other = t + 0.001
    hist = lag_histogram(t, other, spans, bin_s=0.002)
    assert hist[50] == 5 and hist[49] == 0 and sum(hist) == 13
