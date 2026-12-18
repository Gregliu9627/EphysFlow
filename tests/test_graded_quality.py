"""All manual-review fixtures in this file are synthetic and confined to pytest tmp_path."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from ephysflow.sua_quality import (
    grade,
    quality_policy,
    refractory_evidence,
    lag_histogram,
    local_competition,
    temporal_evidence,
)
from ephysflow.review import (
    export_unit_review,
    prepare_manual_review,
    commit_manual_review,
    require_current_review,
    ReviewRefused,
)
from ephysflow.sorting_benchmark import compare_trains


def test_refractory_power_and_gap_accounting():
    q = quality_policy("single", {})
    small = np.arange(0.1, 120.0, 1.0)
    result = refractory_evidence(small, [(0, 120)], 0.5, q)
    assert result["rp_status"] == "insufficient"
    assert result["rp_pairs"] == 0
    many = np.arange(0.02, 120.0, 0.05)
    r = refractory_evidence(many, [(0, 120)], 0.5, q)
    assert r["rp_status"] == "supported"
    exposure = (119.9995**2 - 119.9975**2) * len(many) * (len(many) - 1) / 120**2
    assert poisson.cdf(0, exposure * r["rp_upper"]) == pytest.approx(0.1 / 4)
    near = np.array([0.1, 0.1, 0.9999, 1.0001, 1.5])
    iv = [(0.0, 1.0), (1.00005, 2.0)]
    assert refractory_evidence(near, iv, 0.5, q)["rp_pairs"] == 1
    assert sum(lag_histogram(near, near, iv, autocorrelation=True)) == 2
    assert sum(lag_histogram(near, near, iv)) == 7
    assert refractory_evidence(near, iv, 3.0, q)["rp_status"] == "insufficient"


def test_local_features_and_gaps():
    rng = np.random.default_rng(20)
    x = rng.normal(size=(35, 10))
    p = local_competition("x", {"x": x, "z": x + 10, "y": x + 0.01})
    assert p["other"] == "y" and p["score"] < 0.7 and len(p["pc"]) == 70
    assert local_competition("x", {"x": x}) == {}
    a = np.arange(0.05, 10, 0.1)
    a = a[(a < 1) | (a >= 2)]
    active, fold, e = temporal_evidence(a, [(0, 1), (2, 10)], a, np.ones(len(a)))
    assert active == 1 and fold == 1 and e["rates"][1] is None
    assert e["rates"][0] == 10 and e["amplitudes"][1] is None


def test_hardware_eligibility_and_no_event_conditioning():
    with pytest.raises(ValueError):
        quality_policy("single", dict(profile="neuropixels"))
    with pytest.raises(ValueError):
        quality_policy("silicon_probe", dict(confidence=1))
    profile = quality_policy("silicon_probe", dict(profile="neuropixels"))
    row = dict(
        auto_tier="usable_responsive",
        isi_violation_fraction=0.0,
        isi_violations_ratio=0.0,
        duplicate_alert=False,
        snr=5.0,
        amplitude_cutoff=0.01,
        active_fraction=1.0,
        amplitude_fold=1.0,
        waveform_metric_valid=True,
        n_spatial_contacts=8,
        physical_geometry=True,
        footprint_similarity=0.96,
        rp_status="supported",
        local_separation=0.95,
        sorter_name="kilosort4",
        kilosort_label="good",
    )
    assert grade(row, profile, {})[0] == "A"
    assert grade(dict(row, delta_rate_hz=1000), profile, {}) == grade(row, profile, {})
    for override in [
        dict(rp_status="insufficient"),
        dict(physical_geometry=False),
        dict(kilosort_label=""),
        dict(footprint_similarity=0.55),
        dict(local_separation=np.nan),
    ]:
        assert grade({**row, **override}, profile, {})[0] == "B"
    for override in [
        dict(kilosort_label="mua"),
        dict(duplicate_alert=True),
        dict(isi_violation_fraction=0.03),
    ]:
        assert grade({**row, **override}, profile, {})[0] == "C"
    assert grade(dict(row, auto_tier="excluded"), profile, {})[0] == "D"
    assert (
        grade(dict(row, n_spatial_contacts=1, local_separation=np.nan), quality_policy("single", {}), {})[0]
        == "A"
    )
    assert grade(row, quality_policy("tetrode", {}), {})[0] == "B"
    assert grade(dict(row, n_spatial_contacts=4), quality_policy("tetrode", {}), {})[0] == "A"


def test_explicit_grade_scope_and_pending_gate(tmp_path):
    q = tmp_path / "quality.parquet"
    table = pd.DataFrame(
        dict(
            recording_id="fixture",
            unit_key=list("abcd"),
            unit_id=list("1234"),
            auto_tier=["strict_sua", "usable_responsive", "usable_responsive", "excluded"],
            quality_grade=list("ABCD"),
            quality_profile="single",
            review_evidence_json='{"acg":[0,0]}',
            grade_reason="fixture",
            rp_upper=0.03,
            rp_status="supported",
            rp_confidence=0.9,
            rp_limit=0.1,
        )
    )
    table.to_parquet(q)
    export_unit_review(
        review_dir=tmp_path, quality_metrics_path=q, waveform_templates_path=None, curation_cfg={}
    )
    t = pd.read_csv(tmp_path / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    assert list(t.unit_key) == list("abc") and t.decision.eq("").all()
    t["reviewer"] = "pytest-fixture"
    t["decision"] = "pending"
    ov = tmp_path / "fixture.csv"
    args = dict(review_dir=tmp_path, quality_metrics_path=q, overrides_csv_path=ov, curation_cfg={})
    t.to_csv(ov, index=False)
    with pytest.raises(ReviewRefused):
        prepare_manual_review(**args)
    t["decision"] = "retain"
    t.to_csv(ov, index=False)
    primary = prepare_manual_review(**args)
    assert primary["curated"].unit_key.tolist() == ["a"]
    assert primary["reviewed_count"] == 3 and primary["grade_counts"] == {"A": 1, "B": 1, "C": 1}
    extended = prepare_manual_review(**args, unit_scope="extended")
    assert extended["curated"].unit_key.tolist() == ["a", "b"]
    assert "review_evidence_json" not in extended["curated"]
    commit_manual_review(extended)
    _, status = require_current_review(review_dir=tmp_path, quality_metrics_path=q)
    assert status["unit_scope"] == "extended"
    with pytest.raises(ReviewRefused):
        prepare_manual_review(**args, unit_scope="all")
    t.loc[0, "decision"] = "excluded"
    t.to_csv(ov, index=False)
    assert prepare_manual_review(**args)["curated"].empty


def test_partial_truth_timing_split_and_merge():
    ref = {"u": [0.01, 0.04, 0.12, 0.14], "v": [0.02, 0.07]}
    s = {"a": [0.01, 0.04, 0.02, 0.07], "b": [0.12, 0.14, 0.14001]}
    x = compare_trains(ref, s, [(0, 1)])
    assert list(x.unit_id) == ["b", "a"] and list(x.matched) == [2, 2]
    assert list(x.possible_split) == [True, False] and list(x.possible_merge) == [False, True]
    assert x.precision.iloc[0] == pytest.approx(2 / 3)
    y = compare_trains({"a": [0.4999]}, {"b": [0.5001]}, [(0, 0.5), (0.50005, 1.0)])
    assert y.missed.iloc[0] == 1 and y.f1.iloc[0] == 0
    assert compare_trains(ref, {}, [(0, 1)]).matched.sum() == 0


def test_directional_overlap_does_not_discard_a_larger_cluster():
    from ephysflow.sua_quality import duplicate_evidence

    large = np.arange(1, 1001) / 1100
    small = large[:45]
    spans = [(0.0, 1.0)]
    evidence = duplicate_evidence(large, small, spans)
    assert not evidence["duplicate_alert"] and evidence["peer_overlap_alert"]
    assert evidence["overlap_target"] == 0.045 and evidence["overlap_peer"] == 1
    assert duplicate_evidence(small, large, spans)["duplicate_alert"]


def test_grouped_microwire_and_zero_unit_evidence(tmp_path):
    from ephysflow.cli_human.reports import _retention_evidence

    row = dict(
        auto_tier="strict_sua",
        isi_violation_fraction=0.001,
        isi_violations_ratio=0.02,
        rp_status="supported",
        snr=7.0,
        amplitude_cutoff=0.005,
        active_fraction=0.99,
        amplitude_fold=1.01,
        waveform_metric_valid=True,
        n_spatial_contacts=3,
        local_separation=0.6,
    )
    policy = quality_policy("microwire", {})
    assert grade(row, policy, {})[0] == "B"
    assert grade(dict(row, local_separation=0.99), policy, {})[0] == "A"
    df = pd.DataFrame([dict(row, kilosort_label="mua")])
    recs = {}
    for rid, frame in [("empty", df.iloc[:0]), ("valid", df)]:
        path = tmp_path / f"{rid}.parquet"
        frame.to_parquet(path, index=False)
        recs[rid] = {"artifacts": {"curated_units": {"relpath": path.name}}}
    _, note = _retention_evidence(tmp_path, recs, True)
    assert "High ISI 0" in note and "Kilosort mua 1" in note


@pytest.mark.parametrize("graded", [True, False])
def test_reviewed_empty_recording_preserves_grading_contract(tmp_path, graded):
    q = tmp_path / "quality.parquet"
    cols = ["recording_id", "unit_id", "unit_key", "auto_tier"] + (["quality_grade"] if graded else [])
    pd.DataFrame(columns=cols).to_parquet(q, index=False)
    args = dict(review_dir=tmp_path, quality_metrics_path=q, curation_cfg={})
    export_unit_review(**args, waveform_templates_path=None)
    t = pd.read_csv(tmp_path / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    assert len(t) == 1
    t["reviewer"] = "pytest"
    ov = tmp_path / "fixture.csv"
    t["decision"] = "pending"
    t.to_csv(ov, index=False)
    with pytest.raises(ReviewRefused):
        prepare_manual_review(**args, overrides_csv_path=ov)
    t["decision"] = "confirm_empty"
    t.to_csv(ov, index=False)
    result = prepare_manual_review(**args, overrides_csv_path=ov)
    assert result["unit_scope"] == ("primary" if graded else "legacy")
    assert result["curated"].empty
    commit_manual_review(result)
    _, status = require_current_review(review_dir=tmp_path, quality_metrics_path=q)
    assert status["unit_scope"] == result["unit_scope"]
    if graded:
        assert (
            prepare_manual_review(**args, overrides_csv_path=ov, unit_scope="extended")["unit_scope"]
            == "extended"
        )
    else:
        with pytest.raises(ReviewRefused, match="regraded"):
            prepare_manual_review(**args, overrides_csv_path=ov, unit_scope="extended")
