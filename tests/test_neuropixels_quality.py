"""Response-blind detection, power limits, review and opt-in AP channel decisions."""

from itertools import combinations
import json
import numpy as np
import pandas as pd
import pytest
import spikeinterface as si

from ephysflow.cli_human.reports import _adc_panel
from ephysflow.core.bundle import compute_effective_qc_drift_lfp_sha256 as qc_digest
from ephysflow.neuropixels import calibrate, write_diagnostics, diagnostics_valid
from ephysflow.neuropixels_qc import contact_geometry
from ephysflow.qc import compute_channel_qc, scan_artifacts_closed_loop
from ephysflow.review_panels import pair_panels, review_fields
from ephysflow.sorting_benchmark import count_matches
from ephysflow.sua_quality import quality_policy, refractory_evidence
from ephysflow.unit_overlap import screen_pairs

Q = quality_policy("silicon_probe", {"profile": "neuropixels"})
GEO = {str(i): (0.0, i * 20.0, "shank") for i in range(8)}


def data():
    return np.rint(np.random.default_rng(47).normal(0, 2.5, (60000, 8))).astype(np.int16)


def recording(samples):
    rec = si.NumpyRecording([samples], sampling_frequency=30000.0, channel_ids=list(GEO))
    rec.set_channel_gains(np.ones(8))
    rec.set_channel_offsets(np.zeros(8))
    return rec


def sampled(samples, mode="guarded", geometry=GEO, **cfg):
    return compute_channel_qc(
        recording(samples),
        recording_id="rec",
        contact_geometry=geometry,
        qc_cfg=dict(neuropixels_adc_mode=mode, **cfg),
    )[0]


def test_adc_gate_and_profile_hash():
    raw = data()
    audited = sampled(raw, "audit")
    assert audited.adc_exception_candidate.all() and not audited.is_usable.any()
    guarded = sampled(raw)
    assert guarded.adc_exception_applied.all() and guarded.is_usable.all()
    assert np.allclose(guarded.adc_equal_fraction, guarded.stuck_sample_fraction)
    assert not sampled(raw, geometry={}).is_usable.any()
    assert not sampled(raw.astype(float)).is_usable.any()
    assert not sampled(raw, wbc_max_stuck_sample_fraction=0.09).is_usable.any()
    assert not sampled(raw, dead_rms_absolute=10.0).adc_exception_candidate.any()
    assert qc_digest({}) == qc_digest({"quality": {"profile": "hardware"}})
    assert qc_digest({"quality": Q}) != qc_digest({"quality": dict(Q, neuropixels_adc_mode="guarded")})
    with pytest.raises(ValueError):
        quality_policy("silicon_probe", {"neuropixels_adc_mode": "guarded"})
    with pytest.raises(ValueError):
        quality_policy("silicon_probe", dict(profile="neuropixels", neuropixels_adc_mode="on"))


def test_noise_hold_and_zero_excess():
    raw = data()
    raw[1000:1021, 0] = 0
    raw[:, 1] *= 5
    rng = np.random.default_rng(5)
    raw[:, 2] = np.rint(rng.normal(0, 6, len(raw)))
    raw[1::12, 2] = raw[::12, 2]
    d = sampled(raw)
    assert "digital_hold" in d.channel_warning[0] and not d.is_usable[0]
    assert "high_frequency_noise" in d.channel_warning[1] and not d.adc_exception_applied[1]
    assert "excess_zero_steps" in d.channel_warning[2] and not d.is_usable[2]
    assert d.is_usable[3:].all()


def test_full_scan_revokes_unseen_cross_chunk_hold(tmp_path):
    raw = data()
    raw[29992:30008, 0] = 0
    rec = recording(raw)
    cfg = dict(neuropixels_adc_mode="guarded", chunk_duration_sec=1)
    initial, _ = compute_channel_qc(
        rec, recording_id="rec", contact_geometry=GEO, qc_cfg=cfg, n_sample_windows=2, sample_window_sec=0.4
    )
    assert initial.adc_exception_applied.all()
    eff, _, scan = scan_artifacts_closed_loop(rec, initial, recording_id="rec", qc_cfg=cfg)
    assert scan["n_demoted_channels"] == 1 and not eff.is_usable.iat[0]
    assert eff.full_scan_max_hold_ms.iat[0] >= 16 / 30
    assert "full_scan_hold" in eff.channel_warning.iat[0]
    (tmp_path / "artifacts").mkdir()
    eff.to_parquet(tmp_path / "artifacts/channel_qc_effective.parquet")
    html = _adc_panel("<test>", tmp_path)
    assert "7 exceptions kept" in html and "full_scan_hold" in html and "&lt;test&gt;" in html


def test_geometry_precedence_and_no_window_seams():
    table = pd.DataFrame(
        {
            "channel_id": [1] * 4,
            "recording_id": ["", "rec", "rec", "rec"],
            "stream_id": ["", "", "LFP", "WBC"],
            "x_um": [1, 2, 3, 4],
            "y_um": [1] * 4,
            "shank_id": pd.Series([pd.NA] * 4, dtype="Int64"),
        }
    )
    assert contact_geometry(table, "rec") == {"1": (4.0, 1.0, "")}
    raw = data()
    raw[11992:12000, 0] = raw[48000:48008, 0] = 1
    d, _ = compute_channel_qc(
        recording(raw),
        recording_id="r",
        contact_geometry=GEO,
        qc_cfg={"neuropixels_adc_mode": "guarded"},
        n_sample_windows=2,
        sample_window_sec=0.4,
    )
    assert d.adc_max_hold_ms[0] < 0.5 and d.adc_transitions[0] == 23998


def test_rp_power_is_a_zero_pair_floor():
    spans = [(0.0, 120.0)]
    n = refractory_evidence(np.array([]), spans, 0.5, Q)["rp_min_spikes"]
    assert n == 1053
    for count, status in [(n - 1, "insufficient"), (n, "supported")]:
        result = refractory_evidence(np.linspace(0.1, 119.9, count), spans, 0.5, Q)
        assert result["rp_status"] == status and result["rp_min_rate_hz"] == pytest.approx(n / 120)
    assert refractory_evidence(np.zeros(n), spans, 0.5, Q)["rp_status"] == "not_supported"
    assert refractory_evidence(np.array([]), [(0, 0.0001)], 0.5, Q)["rp_min_spikes"] is None


@pytest.mark.parametrize("split", [True, False])
def test_sparse_screen_matches_exhaustive_including_block_boundaries(split):
    rng = np.random.default_rng(1)
    trains = {str(i): np.sort(rng.uniform(0, 62, 120)) for i in range(18)}
    trains["a"] = np.r_[0.0, np.repeat(29.9998, 52), np.repeat(60.0, 50)]
    trains["b"] = trains["a"] + 0.0005
    trains["c"] = np.sort(np.r_[trains["1"][:65], rng.uniform(0, 62, 150)])
    spans = {k: [(0, 62)] for k in trains}
    if split:
        spans["1"] = [(0.1, 12), (14, 50)]
        spans["b"] = [(0, 30.0), (30.0, 62.0)]
    expected = {}
    for a, b in combinations(sorted(trains), 2):
        segments = []
        for start, stop in spans[a]:
            for lo, hi in spans[b]:
                segments.append(
                    tuple(t[(t >= max(start, lo)) & (t < min(hi, stop))] for t in (trains[a], trains[b]))
                )
        n, m = (sum(len(s[i]) for s in segments) for i in [0, 1])
        hits = sum(count_matches(x, y, 0.0005 + 1e-12) for x, y in segments)
        if min(n, m) >= 50 and 2 * hits >= min(n, m):
            expected[a, b] = hits
    observed = screen_pairs("rec", trains, spans)
    assert {(r.unit_key_a, r.unit_key_b): r.hits for r in observed.itertuples()} == expected
    assert (("a", "b") in expected) == (not split)


def test_recording_wide_grades_previews_and_hashes(tmp_path):
    trains = {
        "g1__1": np.arange(0.01, 120, 0.05),
        "g2__1": np.arange(0.01, 120, 0.2),
        "g1__2": np.arange(0.02, 120, 0.05),
    }
    row = dict(
        recording_id="r",
        auto_tier="strict_sua",
        sorter_name="kilosort4",
        kilosort_label="good",
        isi_violation_fraction=0.0,
        isi_violations_ratio=0.0,
        snr=8.0,
        amplitude_cutoff=0.01,
        active_fraction=1.0,
        amplitude_fold=1.0,
        waveform_metric_valid=True,
        physical_geometry=True,
        n_spatial_contacts=4,
        footprint_similarity=0.99,
        peak_channel_id="c",
        clean_duration_s=120.0,
        quality_profile="neuropixels",
        competing_unit="",
        review_evidence_json="{}",
    )
    metrics = pd.DataFrame(
        [
            dict(
                row,
                unit_key=k,
                unit_id=k[-1],
                mask_key=k[:2],
                num_spikes=len(t),
                local_separation=0.86 if k == "g1__2" else 0.95,
            )
            for k, t in trains.items()
        ]
    )
    iv = pd.DataFrame(
        dict(recording_id="r", mask_key=["g1", "g2"], analysis_start_s=0.0, analysis_stop_s=120.0)
    )
    spikes = pd.concat(
        [
            pd.DataFrame(dict(recording_id="r", unit_key=k, mask_key=k[:2], time_s=t))
            for k, t in trains.items()
        ]
    )
    df, pairs = calibrate(metrics, spikes, iv, Q, {}, 0.5)
    assert list(df.quality_grade) == ["B", "C", "B"] and list(df.grade_at_85) == ["B", "C", "A"]
    assert list(df.grade_at_90) == list(df.quality_grade)
    assert len(pairs) == 1 and pairs.hits.iat[0] == 600
    assert json.loads(df.review_evidence_json[0])["overlaps"][0]["key"] == "g2__1"
    unit = next(df.itertuples())
    assert review_fields(unit)["overlap"]
    assert 'data-peer="g2__1"' in pair_panels(unit, {}, set(trains))
    for stem, table in (
        ("quality_metrics_automatic", df),
        ("waveform_templates", pd.DataFrame()),
        ("clean_interval_map", iv),
        ("sorted_spikes_raw", spikes),
    ):
        table.to_parquet(tmp_path / (stem + ".parquet"))
    extra = dict(quality_policy=Q, **write_diagnostics(tmp_path, df, pairs))
    assert diagnostics_valid(tmp_path, extra)
    (tmp_path / "unit_overlaps.csv").write_text("changed")
    assert not diagnostics_valid(tmp_path, extra)
    with pytest.raises(ValueError, match="spike count"):
        calibrate(metrics, spikes.iloc[1:], iv, Q, {}, 0.5)


def test_standalone_enrichment_checks_every_partner_and_binds_settings():
    from ephysflow.sua_quality import enrich

    row = dict(
        recording_id="r",
        auto_tier="usable_responsive",
        sorter_name="kilosort4",
        peak_channel_id="NP000",
        snr=8.0,
        amplitude_cutoff=0.01,
        waveform_metric_valid=True,
        isi_violation_fraction=0.0,
        isi_violations_ratio=0.0,
    )
    raw = pd.DataFrame([dict(row, unit_id=k, unit_key="g" + k) for k in "123"])
    t = np.arange(0.01, 8, 0.05)
    trains = {"1": t, "2": t + 0.01, "3": t + 0.0004}
    features = {"1": dict(pair=dict(other="2", score=0.9, pc=[]))}

    def compute(q):
        return enrich(raw, features, trains, [(0, 8)], q, {}, 0.5, {}, True)

    a = compute(Q)
    b = compute(dict(Q, min_local_separation=0.89))
    assert a.competing_unit.iat[0] == "2" and a.overlap_target.iat[0] == 0.0
    assert a.duplicate_alert.tolist() == [True, False, True]
    assert a.quality_grade.tolist() == ["C", "B", "C"]
    assert a.quality_policy_sha256.iat[0] != b.quality_policy_sha256.iat[0]


def test_empty_neuropixels_and_invalid_interval_coverage():
    m, p = calibrate(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), Q, {}, 0.5)
    assert m.empty and "grade_at_90" in m and "quality_grade" in m
    assert p.empty and "fraction_b" in p
    with pytest.raises(ValueError, match="spans"):
        screen_pairs("rec", {"x": np.array([1.0])}, {"x": [(0, 2), (1, 2)]})
