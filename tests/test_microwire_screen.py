"""End-to-end recording screen, synthetic nulls and exposure-boundary checks."""

import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ephysflow.contracts import read_table
from ephysflow.microwire import calibrate, scan
from ephysflow.neuropixels import diagnostics_valid
from ephysflow.review import export_unit_review, generate_cohort_review_html
from ephysflow.sua_quality import quality_policy
from ephysflow.unit_overlap import screen_pairs

SF = 20000
CONTACTS = ["WB01", "WB02", "WB03", "WB04"]


def make_recording(phase=True):
    import spikeinterface as si

    rng = np.random.default_rng(42)
    t = np.arange(16 * SF) / SF
    shifts = np.arange(4) * 0.35 if phase else rng.uniform(-np.pi, np.pi, (16, 4)).repeat(SF, axis=0)
    traces = rng.normal(size=(len(t), 4)) + 20 * np.cos(2 * np.pi * 3240 * t[:, None] + shifts)
    rec = si.NumpyRecording(traces.astype("float32"), sampling_frequency=SF, channel_ids=CONTACTS)
    rec.set_channel_gains(1.0)
    rec.set_channel_offsets(0.0)
    return rec


def test_one_to_one_controls_and_clean_intersection():
    x = np.arange(60) * 0.019 + 0.01
    contacts = {"a": "A", "b": "B"}
    spans = {"a": [(0, 1.5)], "b": [(0, 1.2), (2, 4)]}

    def screen(a, b, **kwargs):
        return screen_pairs("r", dict(a=a, b=b), spans, wire_contacts=kwargs.get("contacts", contacts))

    p = screen(x, np.r_[x + 0.0001, np.arange(2, 3, 0.002)]).iloc[0]
    assert (p.n_a, p.n_b, p.hits) == (60, 60, 60)
    assert p.shift_max < 30
    assert screen(x, x + 0.00011).empty
    assert screen(x, x, contacts=dict(a="A", b="A")).empty
    assert screen(x[:49], x).empty
    assert screen(x, np.sort(np.r_[x, x + 0.00005])).iloc[0].hits == 60
    # A periodic train that repeats at one of the control offsets.
    p = screen(np.arange(0.01, 1.15, 0.0205), np.arange(0.01, 1.15, 0.0205)).iloc[0]
    assert 2 * p.shift_max > p.hits
    spans.update(a=[(0, 0.6), (0.6, 1.5)], b=[(0, 1.2)])
    assert screen(np.full(60, 0.59999), np.full(60, 0.60001)).empty
    spans["b"] = [(0, 0.15)]
    assert screen(x, x).empty


def inputs():
    t = np.arange(1, 15, 0.025)
    trains = {"a": t[::2], "b": t + 0.0001, "c": t + 0.005}
    metrics = []
    spikes = []
    iv = []
    for key, channel in zip(trains, CONTACTS):
        metrics.append(
            dict(
                unit_key=key,
                unit_id="1",
                recording_id="r",
                mask_key=channel,
                num_spikes=len(trains[key]),
                clean_duration_s=16.0,
                peak_channel_id=channel,
                auto_tier="strict_sua",
                isi_violation_fraction=0,
                isi_violations_ratio=0,
                snr=10.0,
                active_fraction=1.0,
                amplitude_fold=1.0,
                amplitude_cutoff=0.01,
                local_separation=np.nan,
                waveform_metric_valid=True,
                n_spatial_contacts=1,
                rp_status="supported",
                quality_grade="A",
                quality_profile="microwire",
                review_evidence_json="{}",
            )
        )
        spikes.extend(dict(unit_key=key, mask_key=channel, recording_id="r", time_s=s) for s in trains[key])
    for channel in CONTACTS:
        iv.append(dict(mask_key=channel, recording_id="r", analysis_start_s=0.0, analysis_stop_s=16.0))
    return tuple(map(pd.DataFrame, (metrics, spikes, iv)))


def test_directional_overlap_and_spectral_nulls():
    m, s, iv = inputs()
    # A contributes less than half of B. Only A has a majority of coincident spikes.
    s = s.drop(index=s.index[s.unit_key.eq("a")][-1])
    m.loc[0, "num_spikes"] -= 1
    raw = make_recording(phase=False)
    kwargs = dict(
        raw=raw,
        waves=dict.fromkeys(CONTACTS, raw),
        masks={c: c for c in CONTACTS},
        band=(300, 6000),
        native=True,
    )
    args = (quality_policy("microwire", {}), {})
    new, pairs, spec, info = calibrate(m, s, iv, *args, **kwargs)
    assert new.quality_grade.tolist() == ["C", "B", "A"]
    assert new.wire_target_alert.tolist() == [True, False, False]
    assert new.wire_peer_alert.tolist() == [False, True, False]
    assert len(pairs) == 1 and spec.empty and info["status"] == "no shared peak detected"
    assert m.quality_grade.eq("A").all()
    with pytest.raises(ValueError, match="Mismatched"):
        calibrate(m, s.assign(recording_id="other"), iv, *args, **kwargs)
    with pytest.raises(ValueError, match="spike count"):
        calibrate(m, s.iloc[:-1], iv, *args, **kwargs)
    iv.loc[0, "analysis_stop_s"] = 7.0
    info, _, preview = scan("r", raw, {}, kwargs["masks"], iv, {}, {}, (300, 6000), True)
    assert not preview and info["status"] == "insufficient joint clean time"
    iv.loc[0, "analysis_stop_s"] = 16.0
    info, _, preview = scan("r", make_recording(), {}, kwargs["masks"], iv, {}, {}, (300, 6000), False)
    assert not preview and info["status"] == "shared peak, offline reference"
    assert info["peaks"][0]["hz"] == 3240


def test_microwire_per_channel_full_screen(tmp_path, monkeypatch):
    import spikeinterface.sorters as ss
    from ephysflow.sorting import sort_recording
    from ephysflow.paths import RecordingLayout
    from ephysflow.config import load_config

    rec = make_recording()
    t = np.arange(1, 15, 0.025)
    times = iter([t, t + 0.0001, t + 0.005, t + 0.009])

    def sorter(*args, **kwargs):
        ticks = np.rint(next(times) * SF).astype(int)
        return SimpleNamespace(get_unit_ids=lambda: [1], get_unit_spike_train=lambda **k: ticks)

    monkeypatch.setattr(ss, "run_sorter", sorter)
    monkeypatch.setattr(ss, "get_default_sorter_params", lambda *a: {"whiten": True, "filter": False})
    opts = dict(sorting_mode="per_channel", sorter="mountainsort5")
    lay = RecordingLayout(tmp_path, "r", **opts)
    config = load_config()
    config["curation"]["usable_min_snr"] = 0.0
    config["curation"]["strict_min_snr"] = 0.0
    summary = sort_recording(
        rec,
        recording_id="r",
        usable_channel_ids=CONTACTS,
        bad_intervals=pd.DataFrame(
            columns=["recording_id", "domain", "channel_id", "start_s", "stop_s", "reason"]
        ),
        hardware_cfg=dict(
            electrode_type="microwire", sorting_mode="per_channel", sorter_name="mountainsort5"
        ),
        pipeline_cfg=config,
        sorting_dir=lay.sorting,
        prepared_wbc_dir=lay.prepared_wbc,
    )
    assert diagnostics_valid(lay.sorting, summary)
    assert summary["wire_pairs"] == summary["wire_above_shifts"] == 1
    q = lay.sorting / "quality_metrics_automatic.parquet"
    m = read_table(q)
    assert m.wire_shared_peak.all() and m.wire_target_alert.sum() == 2
    info = json.loads(m.review_evidence_json.iloc[0])["wire"]
    assert info["peaks"][0]["hz"] == 3240
    preview = info["preview"]
    assert preview["residual_uV"] < 0.2 * preview["original_uV"]
    assert preview["shifted_uV"] > 0.8 * preview["original_uV"]
    export_unit_review(
        review_dir=lay.review,
        quality_metrics_path=q,
        waveform_templates_path=lay.sorting / "waveform_templates.parquet",
        curation_cfg={},
        recording_id="r",
    )
    for page in (
        lay.review / "unit_review.html",
        generate_cohort_review_html(tmp_path, ["r"], **opts, curation_cfg={}),
    ):
        src = page.read_text()
        assert "Cross-contact matches" in src and "±0.1 ms" in src and "Residual" in src
        rows = json.loads(re.search(r"const ROWS = (.*);", src).group(1))
        assert all(r["decision"] == "pending" for r in rows)
    (lay.sorting / "microwire_spectrum.csv").write_text("bad")
    assert not diagnostics_valid(lay.sorting, summary)


def test_competing_unit_identifiers_roundtrip(tmp_path):
    p = tmp_path / "ids.csv"
    p.write_text("unit_key,competing_unit\nx,001\ny,2\nz,\n")
    assert read_table(p).competing_unit.fillna("").tolist() == ["001", "2", ""]


def test_short_fragments_do_not_hide_sparse_matches():
    # At 16 units the sparse binning optimization must use the eligible denominator.
    spans = [(0.0, 0.15), (0.2, 2.0)]
    excluded = np.arange(100) * 0.001
    clean = np.arange(55) * 0.025 + 0.22
    trains = {str(i): np.r_[excluded + (i % 2) * 0.0005, clean + i * 0.001] for i in range(16)}
    trains["1"] = np.r_[0.02 + excluded, clean + 0.0001]
    pairs = screen_pairs("r", trains, dict.fromkeys(trains, spans), wire_contacts={k: k for k in trains})
    assert len(pairs) == 1 and pairs.iloc[0].hits == 55 and pairs.iloc[0].n_a == 55


def test_no_preview_for_phase_reversal_or_missing_peer_and_empty_exposure():
    raw = make_recording()
    _, _, iv = inputs()
    policy = quality_policy("microwire", {})
    empty = pd.DataFrame()
    masks = {c: c for c in CONTACTS}
    _, pairs, spectrum, info = calibrate(
        empty, empty, empty, policy, {}, raw=raw, waves={}, masks=masks, band=(300, 6000), native=True
    )
    assert pairs.empty and spectrum.empty and info["windows"] == 0

    # Two equal coherent subgroups switch relative phase at the recording midpoint.
    class Reversed:
        def get_sampling_frequency(self):
            return SF

        def get_num_frames(self, **kwargs):
            return SF * 16

        def get_channel_ids(self):
            return CONTACTS

        def get_traces(self, start_frame, end_frame, channel_ids, **kwargs):
            x = raw.get_traces(start_frame=start_frame, end_frame=end_frame, channel_ids=channel_ids).copy()
            if start_frame >= 8 * SF:
                x[:, 2:] *= -1
            return x

    info, _, preview = scan("r", Reversed(), {}, masks, iv, {}, {}, (300, 6000), True)
    assert not preview and info["status"] in {"no shared peak detected", "shared peak, unstable halves"}
    info, _, preview = scan("r", raw, {}, dict(list(masks.items())[:2]), iv, {}, {}, (300, 6000), True)
    assert not preview and info["status"] == "too few contacts"


def test_methods_report_legacy_and_v5_are_distinct(tmp_path):
    from ephysflow.cli_human.reports import _retention_evidence

    entry = dict(unit_scope="primary", n_review_retained=0, n_curated_sua_units=0, retained_by_grade={})
    _, old = _retention_evidence(
        tmp_path, {"r": dict(entry, quality_policy=dict(profile="microwire", version=3))}, True
    )
    _, new = _retention_evidence(
        tmp_path, {"r": dict(entry, quality_policy=quality_policy("microwire", {}))}, True
    )
    assert "Microwire v5" not in old
    assert "Microwire v5" in new and "±0.1 ms" in new
