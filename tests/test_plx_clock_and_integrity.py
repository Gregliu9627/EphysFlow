"""Regressions for unequal PLX packets, nonzero hardware clocks and mutable QC."""
from itertools import permutations, product
import os

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ephysflow.cli_human.excel_sheet import (
    compile_experiment_sheet,
    init_ephys_project,
    read_excel_workbook,
    write_excel_workbook,
)
from ephysflow.downstream.inference import SubjectInferenceEngine, _friedman_tail
from ephysflow.io import get_recording_start_time_s, open_stream_recording
from ephysflow.lfp import _psd_clean_spans_with_method, causal_pre_onset_phase_from_1khz_trace
from ephysflow.paths import RecordingLayout
from ephysflow.precheck_integrity import (
    PRECHECK_SCHEMA,
    precheck_products_valid,
    require_precheck_products,
    snapshot_precheck,
)


def _write_plx(path):
    import neo.rawio.plexonrawio as neo

    gh = np.zeros(1, dtype=neo.GlobalHeader)
    gh["MagicNumber"], gh["Version"] = 0x58454C50, 106
    gh["NumSlowChannels"], gh["NumEventChannels"] = 2, 1
    gh["ADFrequency"] = gh["WaveformFreq"] = 40000
    gh["Year"], gh["Month"], gh["Day"] = 2026, 1, 1
    gh["BitsPerSpikeSample"] = gh["BitsPerSlowSample"] = 16
    gh["SpikeMaxMagnitudeMV"] = gh["SlowMaxMagnitudeMV"] = 5000
    gh["SpikePreAmpGain"] = 1000
    eh = np.zeros(1, dtype=neo.EventChannelHeader)
    eh["Channel"], eh["Name"] = 101, b"KBD1"
    sh = np.zeros(2, dtype=neo.SlowChannelHeader)
    sh["Name"], sh["Channel"] = [b"WB01", b"FP01"], [0, 1]
    sh["Gain"] = sh["PreampGain"] = sh["ADFreq"] = 1000
    sh["Enabled"] = sh["SrcId"] = 1
    sh["ChanId"] = [1, 2]
    with path.open("wb") as f:
        for header in (gh, eh, sh):
            f.write(header.tobytes())
        for start in range(0, 4835, 120):
            if start == 3480:
                ev = np.zeros(1, dtype=neo.DataBlockHeader)
                ev["Type"], ev["Channel"], ev["TimeStamp"] = 4, 101, 140008
                f.write(ev.tobytes())
            for ch, origin in enumerate((28, 61)):
                packet = np.arange(start, min(start + 120, 4835), dtype="<i2")
                bh = np.zeros(1, dtype=neo.DataBlockHeader)
                bh["Type"], bh["Channel"] = 5, ch
                bh["TimeStamp"] = origin + start * 40
                bh["NumberOfWaveforms"], bh["NumberOfWordsInWaveform"] = 1, len(packet)
                f.write(bh.tobytes())
                f.write(packet.tobytes())


def test_plx_raw_clock_short_final_packet_and_strict_causality(tmp_path):
    path = tmp_path / "R.plx"
    _write_plx(path)
    starts = []
    for domain, sid, tick in [("WBC", "WB", 28), ("LFP", "FP", 61)]:
        rec = open_stream_recording(path, stream_domain=domain, stream_id=sid)
        starts.append(get_recording_start_time_s(rec))
        assert starts[-1] == pytest.approx(tick / 40000)
        for i, j in [(0, 4835), (119, 121), (4770, 4814), (4803, 4835), (4834, 4835)]:
            raw = rec.get_traces(start_frame=i, end_frame=j)
            np.testing.assert_array_equal(raw[:, 0], np.arange(i, j))
    trace = np.random.default_rng(66).normal(size=4835)

    def phase():
        return causal_pre_onset_phase_from_1khz_trace(
            trace, sf=1000, raw_sf=1000, decimation_step=1, aa_delay_samples=0,
            event_time_s=140008 / 40000 - starts[0], stream_start_time_s=starts[1] - starts[0],
            lo_hz=4, hi_hz=8,
        )["phase_rad"]

    before = phase()
    # Sample 3499 is already 325 microseconds past the physical trigger.
    trace[3499:] += 500
    assert np.isfinite(before) and phase() == before


def test_plx_workbook_clock_resume_and_truncated_import(tmp_path, capsys):
    raw, project = tmp_path / "raw", tmp_path / "project"
    raw.mkdir()
    good = raw / "R.plx"
    _write_plx(good)
    bad = raw / "broken.plx"
    bad.write_bytes(good.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated"):
        init_ephys_project(bad, project)
    init_ephys_project(raw, project, n_jobs=1, overwrite=True)
    path = project / "experiment_sheet.xlsx"
    wb = read_excel_workbook(path)
    assert "truncated" in str(wb["Recordings"].set_index("recording_id").loc["broken", "inspection_error"])
    init_ephys_project(raw, project, n_jobs=1, overwrite=True)
    assert "Resumed PLX inventory for R.plx" in capsys.readouterr().err
    wb["Recordings"] = wb["Recordings"].query("recording_id == 'R'").copy()
    rec = wb["Recordings"]
    rec["animal_id"], rec["group"], rec["epoch_timebase"] = "A", "G", "plx"
    hw = wb["Hardware"]
    for key, val in dict(experimental_design="independent", electrode_type="microwire",
                         sorting_mode="per_channel").items():
        hw.loc[hw.key == key, "value"] = val
    assert float(wb["Events"].iloc[0].event_time_s) == pytest.approx(3.5002)
    wb["Epochs"] = pd.DataFrame([dict(recording_id="R", epoch_id="e", phase="all",
                                      start_time=28 / 40000, stop_time="END")])
    for basis in ("plx", "recording"):
        rec["event_timebase"] = basis
        wb["Events"]["event_time_s"] = 3.5002 if basis == "plx" else 3.4995
        write_excel_workbook(path, wb)
        out = tmp_path / basis
        compile_experiment_sheet(path, out)
        assert pd.read_csv(out / "events.csv").iloc[0].event_time_s == pytest.approx(3.4995)
        ep = pd.read_csv(out / "epochs.csv").iloc[0]
        assert ep.start_s == pytest.approx(0) and ep.stop_s == pytest.approx(4.835)

    # All-empty sheet columns can be inferred as float64. PLX events default to the
    # hardware origin while epoch times default to recording-relative seconds.
    rec["event_timebase"] = rec["epoch_timebase"] = np.nan
    wb["Events"]["event_time_s"] = 3.5002
    wb["Epochs"]["start_time"] = 0.0
    write_excel_workbook(path, wb)
    out = tmp_path / "blank_bases"
    compile_experiment_sheet(path, out)
    assert pd.read_csv(out / "events.csv").iloc[0].event_time_s == pytest.approx(3.4995)
    result = pd.read_csv(out / "recordings.csv").iloc[0]
    assert result.event_timebase == result.epoch_timebase == "recording"


def test_qc_hash_detects_same_stat_trace_and_deleted_summary(tmp_path):
    lay = RecordingLayout(tmp_path, "R")
    pairs = ("qc/channel_qc", "artifacts/channel_qc_effective", "artifacts/bad_intervals",
             "drift_audit/recording_drift_audit")
    for name in (*(f"{stem}.{ext}" for stem in pairs for ext in ("csv", "parquet")), "qc/qc_summary.json", "qc/line_noise_summary.json", "artifacts/artifact_scan_summary.json",
                 "drift_audit/drift_audit_summary.json", "lfp/lfp_trace_1khz.npz"):
        path = lay.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"original")
    extra = dict(precheck_schema=PRECHECK_SCHEMA, derived_outputs_sha256=snapshot_precheck(lay))
    assert precheck_products_valid(lay, extra)
    stat = path.stat()
    path.write_bytes(b"OriginaL")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert precheck_products_valid(lay, extra, presence_only=True)
    assert not precheck_products_valid(lay, extra)
    path.write_bytes(b"original")
    (lay.qc / "line_noise_summary.json").unlink()
    assert not precheck_products_valid(lay, extra)
    with pytest.raises(RuntimeError, match="Legacy PLX"):
        require_precheck_products(tmp_path, {"recording_source_bindings": {"R": {"wbc_source_path": "r.PLX"}}})


def test_psd_exposure_excludes_short_and_invalid_spans():
    x = np.ones(8000)
    x[-5] = np.nan
    exposure = {}
    _psd_clean_spans_with_method(x, 1000, [(0, 1.5), (2, 5), (6, 8)], exposure=exposure)
    assert exposure == {"psd_span_duration_s": 3.0, "n_psd_windows": 2}


def test_friedman_permutation_tail_and_bound_with_ties():
    a = np.array([[1, 1, 2], [3, 2, 1], [2, 2, 3]])
    ranks = stats.rankdata(a, axis=1)
    scores = np.array([np.sum(np.sum(rows, axis=0)**2) for rows in product(*(permutations(r) for r in ranks))])
    p, low, method = _friedman_tail(a, stats.friedmanchisquare(*a.T).statistic)
    assert method == "exact_permutation"
    assert p == np.mean(scores >= np.sum(ranks.sum(axis=0)**2))
    assert low == np.mean(scores == scores.max())
    large = np.tile([1, 2, 3], (21, 1))
    p, low, method = _friedman_tail(large, stats.friedmanchisquare(*large.T).statistic)
    assert method == "chi_square" and p == low


def test_order_trial_attrition_and_complete_interaction():
    rec = pd.DataFrame([dict(recording_id=f"{g}{i}", group=g, animal_id=str(i), group_index=j)
                        for j, g in enumerate(("Z", "B", "A")) for i in range(4)])
    eng = SubjectInferenceEngine(rec.iloc[::-1], experimental_design="paired", minimum_n_for_test=3)
    assert eng.group_order == ["Z", "B", "A"]
    invalid = rec.copy()
    invalid.loc[0, "group_index"] = np.nan
    with pytest.raises(ValueError, match="group_index"):
        SubjectInferenceEngine(invalid)
    rows = pd.DataFrame([dict(recording_id=r.recording_id, trial=str(t), value=t*r.group_index)
                         for r in rec.itertuples() for t in (1, 2, 3)
                         if not (r.recording_id == "Z3" and t == 2) and (t < 3 or r.group == "B")])
    data = eng.aggregate_to_inference_units(rows, label_column="trial")
    contrast = eng.paired_contrasts(data, [("1", "2")], value_column="value", group_filter="Z").iloc[0]
    assert (contrast.n_eligible, contrast.n_pairs, contrast.n_unpaired_dropped) == (4, 3, 1)
    result = eng.repeated_factor_omnibus(data, value_column="value").iloc[0]
    assert (result.n_animals, result.n_levels_dropped, result.n_unpaired_dropped) == (3, 1, 1)
    assert result.n_permutations_evaluated == 36 and result.p_value == pytest.approx(1/36)


def test_ms5_whitens_once_with_project_seed(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import spikeinterface as si
    import spikeinterface.sorters as sorters

    from ephysflow.config import load_config
    from ephysflow.sorting import sort_recording

    # Heteroscedastic noise makes the covariance sensitive to chunk selection.
    x = np.random.default_rng(55).standard_normal((120000, 1)).astype("f4")
    x[60000:] *= 3
    rec = si.NumpyRecording([x], sampling_frequency=20000., channel_ids=["WB01"])
    cfg = load_config()
    cfg["project"]["random_seed"] = 883
    hw = dict(electrode_type="microwire", sorting_mode="per_channel", sorter_name="mountainsort5",
              spike_reference="none")
    recorded = []

    def inspect_input(name, recording, **kwargs):
        assert name == "mountainsort5" and kwargs["whiten"] is False
        recorded.append(recording.get_traces())
        return SimpleNamespace(get_unit_ids=lambda: [])

    monkeypatch.setattr(sorters, "get_default_sorter_params", lambda name: {"whiten": True})
    monkeypatch.setattr(sorters, "run_sorter", inspect_input)
    for i in range(2):
        sort_recording(
            rec, recording_id="R", usable_channel_ids=["WB01"], bad_intervals=pd.DataFrame(),
            hardware_cfg=hw, pipeline_cfg=cfg, sorting_dir=tmp_path / f"s{i}",
            prepared_wbc_dir=tmp_path / f"prep{i}", input_reference_status="hardware_native",
        )
    assert len(recorded) == 2
    np.testing.assert_array_equal(recorded[0], recorded[1])
