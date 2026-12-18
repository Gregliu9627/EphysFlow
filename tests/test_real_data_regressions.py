"""Comprehensive regression tests for all 8 real-data issues discovered on 202607_S1_SC.

Covers:
- P0 #1: Plexon `.plx` missing 1000x mV -> uV scaling (`_fix_plexon_plx_mv_gain_to_uv`) & sub-uV QC guard.
- P0 #2: Neo `PlexonRawIO` `i_stop == n_frames` tail-block zeroing bug & 1-sample per-channel length delta.
- P1 #3A: Cross-prefix physical wire matching (`WB01` <-> `FP01`) in `compute_spike_field_ppc`.
- P1 #3B: Region-scoped LFP spatial re-referencing (`car`, `cmr`, `bipolar_adjacent`, `local_laplacian_1d`) & fail-closed guards.
- P1 #4: Multi-stream Plexon auto-disambiguation (skipping `SPKC`), cached header single-parse, & `.plx` event extraction.
- P1 #5: 6-decimal `duration_s`, O(1) exact `END` snapping, and `precheck` sub-millisecond rounding tolerance.
- P1 #6: O(C) vectorized per-channel-masked multi-span LFP coupling speed & accuracy vs exact pairwise reference.
- P1 #7: Single-pass shared-population binary cache in `run_sorting_for_recording` (bit-identical, 1x I/O per region).
- P2 #8: `strict_max_isi_violation_ratio=0.20`, `curation_overrides_template.csv` inline hints, & fast AR forecast / FIR cache.
"""

from __future__ import annotations

from pathlib import Path
import struct
import time
import warnings

import numpy as np
import pandas as pd
import pytest
import spikeinterface.core as si
from typer.testing import CliRunner

from ephysflow.cli import app as cli_app
from ephysflow.cli_human.excel_sheet import compile_experiment_sheet, init_ephys_project, read_excel_workbook, write_excel_workbook
from ephysflow.config import load_config
from ephysflow.intervals import intersect_intervals
from ephysflow.io import (
    _PLEXON_RAWIO_CACHE,
    _fix_plexon_plx_mv_gain_to_uv,
    _patch_plexon_rawio_tail_slice,
    _select_default_plexon_stream_id,
    get_traces_in_uV,
    inspect_plexon_streams_and_events,
    open_stream_recording,
)
from ephysflow.lfp import (
    _ar_forecast,
    _cached_causal_phase_fir_taps,
    _canonical_wire_token,
    _fit_ar_ridge,
    _is_same_physical_wire,
    _plan_lfp_spatial_rereference,
    apply_lfp_rereference,
    compute_recording_lfp_products,
    compute_spike_field_ppc,
    pairwise_coupling_by_band_multi_span,
)
from ephysflow.qc import compute_channel_qc
from ephysflow.review import ReviewRefused, apply_manual_review, export_unit_review
from ephysflow.sorting import _compute_unit_metrics_and_templates, sort_recording


class _StubMemRecording:
    """Minimal SpikeInterface-compatible recording stub for unit tests."""

    def __init__(self, traces: np.ndarray, sf: float, channel_ids: list[str] | None = None) -> None:
        self._tr = np.asarray(traces, dtype=np.float32)
        self._sf = float(sf)
        self._cids = [str(c) for c in (channel_ids or [f"WB{i + 1:02d}" for i in range(self._tr.shape[1])])]

    def get_sampling_frequency(self) -> float:
        return self._sf

    def get_num_frames(self, segment_index: int = 0) -> int:
        return int(self._tr.shape[0])

    def get_num_segments(self) -> int:
        return 1

    def get_channel_ids(self) -> list[str]:
        return list(self._cids)

    def get_num_channels(self) -> int:
        return len(self._cids)

    def has_scaleable_traces(self) -> bool:
        return False

    def get_traces(
        self,
        segment_index: int = 0,
        start_frame: int | None = None,
        end_frame: int | None = None,
        channel_ids: list[str] | None = None,
        return_in_uV: bool = False,
    ) -> np.ndarray:
        s = 0 if start_frame is None else int(start_frame)
        e = self._tr.shape[0] if end_frame is None else int(end_frame)
        if channel_ids is None:
            return self._tr[s:e, :].copy()
        idx = [self._cids.index(str(c)) for c in channel_ids]
        return self._tr[s:e, idx].copy()


# ---------------------------------------------------------------------------
# P0 #1: Plexon .plx 1000x mV -> uV scaling + sub-uV QC scale guard
# ---------------------------------------------------------------------------


def test_p0_1_plexon_plx_mv_gain_fix_and_sub_uv_qc_guard() -> None:
    rng = np.random.default_rng(101)
    raw_i16 = rng.normal(0.0, 400.0, size=(4000, 4)).astype(np.int16)
    ch_ids = ["WB01", "WB02", "WB03", "WB04"]
    rec = si.NumpyRecording(traces_list=[raw_i16], sampling_frequency=40000.0, channel_ids=ch_ids)
    # Reproduce Neo 0.14.2 PlexonRawIO -> SpikeInterface state: empty physical_unit "" and mV/bit gain in gain_to_uV
    rec.set_property("physical_unit", np.array(["", "", "", ""], dtype=object))
    rec.set_channel_gains(np.full(4, 0.00019488, dtype=np.float64))
    rec.set_channel_offsets(np.zeros(4, dtype=np.float64))

    _fix_plexon_plx_mv_gain_to_uv(rec)

    gains = np.asarray(rec.get_channel_gains(), dtype=np.float64)
    assert np.allclose(gains, 0.19488, rtol=1e-9)
    assert list(rec.get_property("physical_unit")) == ["uV"] * 4
    scaled = get_traces_in_uV(rec, segment_index=0)
    assert 50.0 < float(np.std(scaled)) < 120.0

    # Idempotence: calling again must NOT re-multiply by 1000
    _fix_plexon_plx_mv_gain_to_uv(rec)
    assert np.allclose(np.asarray(rec.get_channel_gains(), dtype=np.float64), 0.19488, rtol=1e-9)

    # Future Neo compatibility: already populated "uV" + gain_to_uV stays untouched
    rec_uv = si.NumpyRecording(traces_list=[raw_i16], sampling_frequency=40000.0, channel_ids=ch_ids)
    rec_uv.set_property("physical_unit", np.array(["uV"] * 4, dtype=object))
    rec_uv.set_channel_gains(np.full(4, 0.19488, dtype=np.float64))
    _fix_plexon_plx_mv_gain_to_uv(rec_uv)
    assert np.allclose(np.asarray(rec_uv.get_channel_gains(), dtype=np.float64), 0.19488, rtol=1e-9)

    # Sub-uV QC defense-in-depth guard catches mV-scaled traces (~0.08 uV RMS)
    mv_traces = rng.normal(0.0, 0.08, size=(20000, 4)).astype(np.float32)
    mv_rec = _StubMemRecording(mv_traces, sf=1000.0, channel_ids=ch_ids)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        qc_df, qc_sum = compute_channel_qc(mv_rec, recording_id="R_MV", stream_domain="LFP")
    assert qc_sum["unit_scale_suspect"] is True
    assert any("sub-microvolt" in str(w.message).lower() or "scale" in str(w.message).lower() for w in caught)
    assert (qc_df["qc_label"] == "scale_suspect").all()
    assert (~qc_df["is_usable"]).all()
    assert all("sub_microvolt_scale_suspect" in r for r in qc_df["qc_reason"].tolist())

    # Healthy ~15 uV traces pass QC with unit_scale_suspect=False
    ok_traces = rng.normal(0.0, 15.0, size=(20000, 4)).astype(np.float32)
    ok_rec = _StubMemRecording(ok_traces, sf=1000.0, channel_ids=ch_ids)
    qc_ok, sum_ok = compute_channel_qc(ok_rec, recording_id="R_OK", stream_domain="LFP")
    assert sum_ok["unit_scale_suspect"] is False
    assert qc_ok["is_usable"].all()


# ---------------------------------------------------------------------------
# P0 #2: Neo PlexonRawIO tail-block zeroing & 1-sample channel delta patch
# ---------------------------------------------------------------------------


def test_p0_2_plexon_rawio_tail_slice_zeroing_and_1sample_delta_patch(tmp_path: Path) -> None:
    # Build a synthetic binary backing file mimicking Plexon data blocks:
    # 2 channels x 2 blocks of 256 samples each; channel 0 has 512 samples, channel 1 has 511 samples (1-sample delta!)
    rng = np.random.default_rng(202)
    ch0_b0 = rng.integers(-5000, 5000, size=256, dtype=np.int16)
    ch0_b1 = rng.integers(1000, 4000, size=256, dtype=np.int16)  # strictly non-zero tail!
    ch1_b0 = rng.integers(-5000, 5000, size=256, dtype=np.int16)
    ch1_b1 = rng.integers(-4000, -1000, size=255, dtype=np.int16)  # 1 sample shorter!

    plx_bin = tmp_path / "synthetic_tail.plx"
    with open(plx_bin, "wb") as f:
        pos_0_0 = f.tell()
        f.write(ch0_b0.tobytes())
        pos_1_0 = f.tell()
        f.write(ch1_b0.tobytes())
        pos_0_1 = f.tell()
        f.write(ch0_b1.tobytes())
        pos_1_1 = f.tell()
        f.write(ch1_b1.tobytes())

    blk_dt = np.dtype([("pos", "i8"), ("size", "i4"), ("cumsum", "i8")])
    # Neo PlexonRawIO stores _data_blocks[5][chan_int] with pos (bytes), size (bytes), cumsum (int16 samples)
    blocks_by_ch = {
        np.int32(1): np.array([(pos_0_0, 512, 0), (pos_0_1, 512, 256)], dtype=blk_dt),
        np.int32(2): np.array([(pos_1_0, 512, 0), (pos_1_1, 510, 256)], dtype=blk_dt),
    }
    sig_dtype = np.dtype([("name", "U16"), ("id", "U16"), ("stream_id", "U16"), ("dtype", "U16")])
    sig_chs = np.array(
        [("WB01", "1", "WB", "int16"), ("WB02", "2", "WB", "int16")],
        dtype=sig_dtype,
    )
    stream_dtype = np.dtype([("id", "U16"), ("name", "U16")])
    sig_streams = np.array([("WB", "WB")], dtype=stream_dtype)

    class PlexonRawIO:
        def __init__(self) -> None:
            self.filename = str(plx_bin)
            self._memmap = np.memmap(plx_bin, dtype="uint8", mode="r")
            self._data_blocks = {5: blocks_by_ch}
            self._stream_id_samples = {"WB": 512}
            self.header = {"signal_channels": sig_chs, "signal_streams": sig_streams}

        def _get_analogsignal_chunk(
            self, block_index: int, seg_index: int, i_start: int | None, i_stop: int | None, stream_index: int, channel_indexes: object
        ) -> np.ndarray:
            # Reproduce neo 0.14.2 exact bug: when i_stop == 512, border == 0 -> data[:-0] == [] -> all zeros!
            s = 0 if i_start is None else int(i_start)
            e = 512 if i_stop is None else int(i_stop)
            return np.zeros((e - s, 2), dtype=np.int16)

    reader = PlexonRawIO()
    # Before patch: buggy zero tail
    assert np.all(reader._get_analogsignal_chunk(0, 0, 256, 512, 0, None) == 0)

    _patch_plexon_rawio_tail_slice(reader)

    # Full tail slice [256:512] (i_stop == n_frames): non-zero exact samples + edge-hold on shorter ch1!
    tail = reader._get_analogsignal_chunk(0, 0, 256, 512, 0, None)
    assert tail.shape == (256, 2)
    assert np.array_equal(tail[:, 0], ch0_b1)
    assert np.array_equal(tail[:255, 1], ch1_b1)
    assert tail[255, 1] == ch1_b1[-1]  # edge-held, never zeroed!

    # Mid-recording slice straddling block boundary [100:400]
    mid = reader._get_analogsignal_chunk(0, 0, 100, 400, 0, None)
    exp_ch0 = np.concatenate([ch0_b0, ch0_b1])
    exp_ch1 = np.concatenate([ch1_b0, ch1_b1, ch1_b1[-1:]])
    assert np.array_equal(mid[:, 0], exp_ch0[100:400])
    assert np.array_equal(mid[:, 1], exp_ch1[100:400])

    # Subset channel_indexes=[1] works cleanly
    sub = reader._get_analogsignal_chunk(0, 0, 0, 512, 0, [1])
    assert sub.shape == (512, 1)
    assert np.array_equal(sub[:, 0], exp_ch1)


# ---------------------------------------------------------------------------
# P1 #3A: Cross-prefix physical wire matching in compute_spike_field_ppc
# ---------------------------------------------------------------------------


def test_p1_3a_cross_prefix_physical_wire_ppc_avoids_same_wire_bleedthrough() -> None:
    assert _canonical_wire_token("WB01") == ("", 1)
    assert _canonical_wire_token("FP01") == ("", 1)
    assert _is_same_physical_wire("WB01", "FP01") is True
    assert _is_same_physical_wire("WB1", "FP01") is True
    assert _is_same_physical_wire("imec0.ap0", "imec0.lf0") is True
    assert _is_same_physical_wire("imec0.ap0", "imec1.lf0") is False
    assert _is_same_physical_wire("WB01", "FP02") is False
    assert _is_same_physical_wire("S1_01", "SC_01") is False

    sf = 1000.0
    t = np.arange(int(20.0 * sf), dtype=np.float64) / sf
    sig = np.sin(2.0 * np.pi * 6.0 * t).astype(np.float32)
    lfp_chs = ["FP01", "FP02", "FP03", "FP25", "FP26"]
    lfp_2d = np.column_stack([sig for _ in lfp_chs])

    reg_df = pd.DataFrame(
        [
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB01", "region": "S1"},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB25", "region": "SC"},
            {"recording_id": "R1", "stream_id": "LFP", "channel_id": "FP01", "region": "S1"},
            {"recording_id": "R1", "stream_id": "LFP", "channel_id": "FP02", "region": "S1"},
            {"recording_id": "R1", "stream_id": "LFP", "channel_id": "FP03", "region": "S1"},
            {"recording_id": "R1", "stream_id": "LFP", "channel_id": "FP25", "region": "SC"},
            {"recording_id": "R1", "stream_id": "LFP", "channel_id": "FP26", "region": "SC"},
        ]
    )
    units_df = pd.DataFrame(
        [
            {"unit_key": "u_s1", "peak_channel_id": "WB01"},
            {"unit_key": "u_sc", "peak_channel_id": "WB25"},
        ]
    )
    spikes = {
        "u_s1": np.arange(3.0, 17.0, 1.0 / 6.0),
        "u_sc": np.arange(3.0, 17.0, 1.0 / 6.0),
    }

    ppc_df = compute_spike_field_ppc(
        lfp_2d,
        sf,
        lfp_chs,
        recording_id="R1",
        unit_spike_trains=spikes,
        curated_units_df=units_df,
        regions_df=reg_df,
        bands={"theta": (4.0, 8.0)},
        lfp_source_domain="LFP",
        prefer_other_channel_in_region=True,
    )
    row_s1 = ppc_df.loc[ppc_df["unit_key"] == "u_s1"].iloc[0]
    row_sc = ppc_df.loc[ppc_df["unit_key"] == "u_sc"].iloc[0]
    # WB01 MUST avoid FP01 (its own wire!) and pair with adjacent FP02
    assert row_s1["channel_id"] == "FP02"
    assert row_s1["lfp_pairing_scope"] == "same_region_other_channel"
    assert row_sc["channel_id"] == "FP26"
    assert row_sc["lfp_pairing_scope"] == "same_region_other_channel"
    assert float(row_s1["spike_field_ppc"]) > 0.8

    # Single-channel region fallback: S1 has only FP01 -> pairs with FP01 as same_channel
    ppc_single = compute_spike_field_ppc(
        lfp_2d[:, [0, 3]],
        sf,
        ["FP01", "FP25"],
        recording_id="R1",
        unit_spike_trains={"u_s1": spikes["u_s1"]},
        curated_units_df=units_df.iloc[[0]],
        regions_df=reg_df,
        bands={"theta": (4.0, 8.0)},
        lfp_source_domain="LFP",
    )
    assert ppc_single.iloc[0]["channel_id"] == "FP01"
    assert ppc_single.iloc[0]["lfp_pairing_scope"] == "same_channel"


# ---------------------------------------------------------------------------
# P1 #3B: Region-scoped LFP spatial re-referencing isolation & fail-closed
# ---------------------------------------------------------------------------


def test_p1_3b_region_scoped_lfp_rereference_isolation_and_fail_closed() -> None:
    sf = 1000.0
    t = np.arange(5000, dtype=np.float64) / sf
    rng = np.random.default_rng(303)
    # S1 contacts: 8 Hz signal + small independent noise
    s1_common = 10.0 * np.sin(2.0 * np.pi * 8.0 * t)
    s1_sigs = np.column_stack([s1_common + rng.normal(0.0, 1.0, size=t.size) for _ in range(4)]).astype(np.float32)
    # SC contacts: huge 500 uV 20 Hz signal + independent noise
    sc_common = 500.0 * np.sin(2.0 * np.pi * 20.0 * t)
    sc_sigs = np.column_stack([sc_common + rng.normal(0.0, 1.0, size=t.size) for _ in range(4)]).astype(np.float32)
    lfp_all = np.hstack([s1_sigs, sc_sigs])
    chs = [f"FP{i:02d}" for i in range(1, 9)]
    reg_df = pd.DataFrame(
        [{"recording_id": "R1", "stream_id": "LFP", "channel_id": c, "region": "S1" if i < 4 else "SC"} for i, c in enumerate(chs)]
    )

    for mode in ("cmr", "car"):
        out_iso, out_ids, meta = apply_lfp_rereference(
            lfp_all,
            chs,
            mode=mode,
            recording_id="R1",
            regions_df=reg_df,
            lfp_source_domain="LFP",
            allow_cross_region_reference=False,
        )
        assert out_ids == chs
        assert meta["region_scoped_rereference"] is True
        # Exact match to running CMR/CAR independently on S1 alone and SC alone (zero cross-region injection!)
        s1_only, _, _ = apply_lfp_rereference(s1_sigs, chs[:4], mode=mode)
        sc_only, _, _ = apply_lfp_rereference(sc_sigs, chs[4:], mode=mode)
        assert np.allclose(out_iso[:, :4], s1_only, atol=1e-5)
        assert np.allclose(out_iso[:, 4:], sc_only, atol=1e-5)

        # Explicit allow_cross_region_reference=True computes global reference across all 8 channels
        out_glob, _, meta_g = apply_lfp_rereference(
            lfp_all,
            chs,
            mode=mode,
            recording_id="R1",
            regions_df=reg_df,
            lfp_source_domain="LFP",
            allow_cross_region_reference=True,
        )
        assert meta_g["region_scoped_rereference"] is False
        assert not np.allclose(out_glob[:, :4], s1_only, atol=1.0)

    # Bipolar adjacent never creates cross-region FP04-FP05 pair
    _, bip_names, bip_cm, _, _ = _plan_lfp_spatial_rereference(
        chs, mode="bipolar_adjacent", recording_id="R1", regions_df=reg_df, lfp_source_domain="LFP"
    )
    assert "FP04-FP05" not in bip_names
    assert bip_names == ["FP01-FP02", "FP02-FP03", "FP03-FP04", "FP05-FP06", "FP06-FP07", "FP07-FP08"]
    assert bip_cm["FP03-FP04"] == ["FP03", "FP04"]

    # Local 1D Laplacian respects region boundaries
    _, _, lap_cm, _, _ = _plan_lfp_spatial_rereference(
        chs, mode="local_laplacian_1d", recording_id="R1", regions_df=reg_df, lfp_source_domain="LFP"
    )
    assert set(lap_cm["FP04"]) == {"FP03", "FP04"}
    assert set(lap_cm["FP05"]) == {"FP05", "FP06"}

    # Fail closed on partial region mapping
    partial_reg = reg_df.iloc[:-1].copy()
    with pytest.raises(ValueError, match="Partial Regions mapping"):
        apply_lfp_rereference(lfp_all, chs, mode="cmr", recording_id="R1", regions_df=partial_reg, lfp_source_domain="LFP")

    # Fail closed when one region has < 2 usable LFP channels under CMR
    tiny_reg = pd.DataFrame(
        [{"recording_id": "R1", "stream_id": "LFP", "channel_id": c, "region": "S1" if i < 7 else "SC"} for i, c in enumerate(chs)]
    )
    with pytest.raises(ValueError, match="requires >= 2 usable LFP channels"):
        apply_lfp_rereference(lfp_all, chs, mode="cmr", recording_id="R1", regions_df=tiny_reg, lfp_source_domain="LFP")


# ---------------------------------------------------------------------------
# P1 #4: Multi-stream Plexon disambiguation, single-parse cache, & events
# ---------------------------------------------------------------------------


def test_p1_4_plexon_multistream_disambiguation_cache_and_event_extraction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sig_dtype = np.dtype([("name", "U16"), ("id", "U16"), ("sampling_rate", "f8"), ("stream_id", "U16")])
    stream_dtype = np.dtype([("id", "U16"), ("name", "U16")])
    ev_dtype = np.dtype([("name", "U16"), ("id", "U16"), ("type", "U16")])

    class _MockPlexonRawIO:
        parse_count = 0

        def __init__(self, filename: str) -> None:
            self.filename = filename
            self.header: dict[str, np.ndarray] = {}

        def parse_header(self) -> None:
            _MockPlexonRawIO.parse_count += 1
            self.header = {
                "signal_streams": np.array([("SPKC", "SPKC"), ("WB", "WB"), ("FP", "FP")], dtype=stream_dtype),
                "signal_channels": np.array(
                    [
                        ("SPKC01", "1", 40000.0, "SPKC"),
                        ("WB01", "2", 40000.0, "WB"),
                        ("WB02", "3", 40000.0, "WB"),
                        ("FP01", "4", 1000.0, "FP"),
                        ("FP02", "5", 1000.0, "FP"),
                    ],
                    dtype=sig_dtype,
                ),
                "event_channels": np.array(
                    [
                        ("Start", "258", "event"),
                        ("Stop", "259", "event"),
                        ("KBD1", "10", "event"),
                    ],
                    dtype=ev_dtype,
                ),
            }

        def get_event_timestamps(self, block_index: int = 0, seg_index: int = 0, event_channel_index: int = 0):
            if event_channel_index == 2:
                return np.array([1000, 2000, 3000], dtype=np.int64), None, None
            return np.array([0], dtype=np.int64), None, None

        def rescale_event_timestamp(self, ts: np.ndarray, dtype: str = "float64"):
            return ts.astype(np.float64) / 100.0  # 10.0, 20.0, 30.0 s

    # 1) Stream auto-disambiguation skips SPKC for WBC and selects FP for LFP
    assert (
        _select_default_plexon_stream_id(
            ["SPKC", "WB", "FP"], ["SPKC", "WB", "FP"], stream_domain="WBC", file_name="dummy.plx"
        )
        == "WB"
    )
    assert (
        _select_default_plexon_stream_id(
            ["SPKC", "WB", "FP"], ["SPKC", "WB", "FP"], stream_domain="LFP", file_name="dummy.plx"
        )
        == "FP"
    )
    with pytest.raises(ValueError, match="SPKC"):
        _select_default_plexon_stream_id(
            ["SPKC", "FP"], ["SPKC", "FP"], stream_domain="WBC", file_name="dummy.plx"
        )

    # 2) Cache + inspect_plexon_streams_and_events + init_ephys_project parses header ONCE
    dummy_plx = tmp_path / "rec_pinprick.plx"
    dummy_plx.write_bytes(b"PLEX" + b"\x00" * 64)
    _PLEXON_RAWIO_CACHE.clear()
    _MockPlexonRawIO.parse_count = 0

    import neo.rawio as neo_rawio

    monkeypatch.setattr(neo_rawio, "PlexonRawIO", _MockPlexonRawIO)
    meta1 = inspect_plexon_streams_and_events(dummy_plx)
    meta2 = inspect_plexon_streams_and_events(dummy_plx)
    assert _MockPlexonRawIO.parse_count == 1
    assert meta1["wbc_stream_id"] == "WB"
    assert meta1["lfp_stream_id"] == "FP"
    assert meta1 == meta2
    assert [e["event_name"] for e in meta1["events"]] == ["KBD1", "KBD1", "KBD1"]
    assert np.allclose([e["event_time_s"] for e in meta1["events"]], [10.0, 20.0, 30.0])

    # 3) init_ephys_project populates wbc_stream_id, lfp_stream_id, Events sheet, and 6-decimal duration_s
    import ephysflow.cli_human.excel_sheet as es_mod
    # Init uses the packet inventory independently of the waveform reader.
    monkeypatch.setattr(
        es_mod,
        "scan_plx",
        lambda fp, extract_events: dict(meta1, sampling_rate_hz=40000.0, n_channels=2, n_frames=24228710),
    )
    proj_dir = tmp_path / "proj_plx"
    init_ephys_project(dummy_plx, proj_dir)
    wb = read_excel_workbook(proj_dir / "experiment_sheet.xlsx")
    rec_row = wb["Recordings"].iloc[0]
    assert str(rec_row["wbc_stream_id"]) == "WB"
    assert str(rec_row["lfp_stream_id"]) == "FP"
    assert abs(float(rec_row["duration_s"]) - 605.71775) < 1e-6
    assert len(wb["Events"]) == 3
    assert set(wb["Events"]["event_name"]) == {"KBD1"}


# ---------------------------------------------------------------------------
# P1 #5: 4-decimal duration_s + END rounding tolerance in compile & precheck
# ---------------------------------------------------------------------------


def test_p1_5_end_epoch_4decimal_duration_precision_and_precheck_tolerance(tmp_path: Path) -> None:
    # Exact duration = 400015 / 40000 = 10.000375 s; 4-decimal rounded = 10.0004 s (+25 us overshoot!)
    rng = np.random.default_rng(505)
    sf = 40000.0
    n_frames = 400015
    exact_dur = n_frames / sf
    assert round(exact_dur, 4) == 10.0004

    raw_npy = tmp_path / "rec_frac.npy"
    np.save(raw_npy, rng.normal(0.0, 20.0, size=(n_frames, 2)).astype(np.float32))

    proj = tmp_path / "proj_end"
    init_ephys_project(raw_npy, proj, sampling_rate_hz=sf)
    wb = read_excel_workbook(proj / "experiment_sheet.xlsx")
    # Explicitly write the legacy 4-decimal rounded value (10.0004 > 10.000375)
    wb["Recordings"].loc[0, "duration_s"] = 10.0004
    wb["Recordings"].loc[0, "group"] = "CTRL"
    wb["Recordings"].loc[0, "animal_id"] = "M01"
    wb["Recordings"].loc[0, "wb_input_reference"] = "hardware_native"
    wb["Recordings"].loc[0, "lfp_input_reference"] = "hardware_native"
    hw = wb["Hardware"].set_index("key")["value"].to_dict()
    hw.update(
        {
            "experimental_design": "independent",
            "electrode_type": "microwire",
            "sorting_mode": "per_channel",
            "sorter_name": "mock_threshold",
            "spike_reference": "none",
            "lfp_rereference_mode": "none",
        }
    )
    wb["Hardware"] = pd.DataFrame([{"key": k, "value": v} for k, v in hw.items()])
    wb["Epochs"] = pd.DataFrame(
        [
            {"recording_id": "rec_frac", "epoch_id": "ep_base", "phase": "baseline", "start_time": "0", "stop_time": "5"},
            {"recording_id": "rec_frac", "epoch_id": "ep_post", "phase": "post", "start_time": "5", "stop_time": "END"},
        ]
    )
    write_excel_workbook(proj / "experiment_sheet.xlsx", wb)

    # 1) compile_experiment_sheet snaps END to exact 10.000375 s
    meta_out = tmp_path / "meta_compiled"
    compile_experiment_sheet(proj / "experiment_sheet.xlsx", meta_out)
    ep_comp = pd.read_csv(meta_out / "epochs.csv")
    assert abs(float(ep_comp.loc[1, "stop_s"]) - exact_dur) < 1e-9

    # 2) Even if stop_time is explicitly typed as rounded "10.0004" (+25 us), precheck absorbs & passes!
    wb["Epochs"].loc[1, "stop_time"] = "10.0004"
    write_excel_workbook(proj / "experiment_sheet.xlsx", wb)
    runner = CliRunner()
    res_ok = runner.invoke(cli_app, ["precheck", str(proj)])
    assert res_ok.exit_code == 0, res_ok.output

    # 3) Genuinely out-of-bounds epoch (10.1 s) STILL fails closed with .6f duration reporting
    wb["Epochs"].loc[1, "stop_time"] = "10.1"
    write_excel_workbook(proj / "experiment_sheet.xlsx", wb)
    res_oob = runner.invoke(cli_app, ["precheck", str(proj)])
    assert res_oob.exit_code != 0
    err_txt = (res_oob.output or "") + str(res_oob.exception or "")
    assert "10.000375" in err_txt or "extending past recording end" in err_txt


# ---------------------------------------------------------------------------
# P1 #6: O(C) vectorized per-channel-masked LFP coupling speed & accuracy
# ---------------------------------------------------------------------------


def test_p1_6_vectorized_masked_lfp_coupling_speed_and_accuracy() -> None:
    rng = np.random.default_rng(606)
    sf = 500.0
    n_sec = 40.0
    n_samp = int(n_sec * sf)
    n_ch = 10  # > 4 unique span groups triggers O(C) vectorized masked path
    t = np.arange(n_samp, dtype=np.float64) / sf

    # Shared theta (6 Hz) with phase lag + shared slow envelope modulated beta (20 Hz)
    env = 1.0 + 0.6 * np.sin(2.0 * np.pi * 0.25 * t)
    base_theta = np.sin(2.0 * np.pi * 6.0 * t)
    base_theta_lag = np.sin(2.0 * np.pi * 6.0 * t + 0.6)
    base_beta = env * np.sin(2.0 * np.pi * 20.0 * t)

    ch_names = [f"FP{i + 1:02d}" for i in range(n_ch)]
    cols = []
    spans_by_ch: dict[str, list[tuple[float, float]]] = {}
    for ci in range(n_ch):
        sig = (
            (base_theta if ci % 2 == 0 else base_theta_lag) * 20.0
            + base_beta * 10.0
            + rng.normal(0.0, 5.0, size=n_samp)
        ).astype(np.float32)
        # Give each channel a DISTINCT 1-second local artifact gap (creating 10 unique span groups!)
        gap_s = 4.0 + 3.0 * ci
        gap_e = gap_s + 1.0
        sig[int(gap_s * sf) : int(gap_e * sf)] = 5000.0  # huge artifact that MUST be masked out!
        cols.append(sig)
        spans_by_ch[ch_names[ci]] = [(0.0, gap_s), (gap_e, n_sec)]
    lfp_2d = np.column_stack(cols)
    bands = {"theta": (4.0, 8.0), "beta": (13.0, 30.0)}

    t0 = time.perf_counter()
    _, _, cpl_fast, _ = compute_recording_lfp_products(
        lfp_2d,
        sf,
        ch_names,
        recording_id="R_CPL",
        clean_spans_by_channel=spans_by_ch,
        common_clean_spans=[(0.0, 4.0)],
        bands=bands,
        nperseg_sec=2.0,
        edge_trim_sec=1.0,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"O(C) masked coupling unexpectedly slow: {elapsed:.2f}s"
    assert len(cpl_fast) == (n_ch * (n_ch - 1) // 2) * len(bands)

    # Verify accuracy on representative pairs against exact pairwise_coupling_by_band_multi_span
    for ci, cj in ((0, 1), (0, 2), (3, 7)):
        joint = intersect_intervals(spans_by_ch[ch_names[ci]], spans_by_ch[ch_names[cj]])
        segs = [
            lfp_2d[int(round(a * sf)) : int(round(b * sf)), [ci, cj]]
            for a, b in joint
            if (b - a) >= 4.0
        ]
        ref_rows = pairwise_coupling_by_band_multi_span(
            segs, sf, [ch_names[ci], ch_names[cj]], bands, nperseg_sec=2.0, edge_trim_sec=1.0
        )
        for rr in ref_rows:
            fr = cpl_fast.loc[
                (cpl_fast["channel_i"] == ch_names[ci])
                & (cpl_fast["channel_j"] == ch_names[cj])
                & (cpl_fast["band"] == rr["band"])
            ].iloc[0]
            assert 0.0 <= float(fr["coherence"]) <= 1.0
            assert 0.0 <= float(fr["plv"]) <= 1.0
            assert -1.0 <= float(fr["amplitude_envelope_correlation"]) <= 1.0
            assert abs(float(fr["coherence"]) - float(rr["coherence"])) < 0.05
            assert abs(float(fr["plv"]) - float(rr["plv"])) < 0.05
            assert abs(float(fr["amplitude_envelope_correlation"]) - float(rr["amplitude_envelope_correlation"])) < 0.08
            assert abs(float(fr["wpli_debiased"]) - float(rr["wpli_debiased"])) < 0.08


# ---------------------------------------------------------------------------
# P1 #7: Single-pass shared-population binary cache in sorting.py
# ---------------------------------------------------------------------------


def test_p1_7_shared_population_single_pass_sorting_cache_bit_identity(tmp_path: Path) -> None:
    rng = np.random.default_rng(707)
    sf = 20000.0
    n_frames = int(6.0 * sf)
    ch_ids = [f"WB{i + 1:02d}" for i in range(8)]
    traces = rng.normal(0.0, 10.0, size=(n_frames, 8)).astype(np.float32)
    # Inject clear negative spikes on WB01 (S1) and WB05 (SC)
    t_sp = np.arange(2000, n_frames - 2000, 2000)
    for idx_s in t_sp:
        traces[idx_s - 3 : idx_s + 4, 0] -= np.array([15, 45, 90, 120, 80, 30, 10], dtype=np.float32)
        traces[idx_s - 3 : idx_s + 4, 4] -= np.array([12, 40, 85, 115, 75, 25, 8], dtype=np.float32)
    rec = si.NumpyRecording(traces_list=[traces], sampling_frequency=sf, channel_ids=ch_ids)
    qc_df = pd.DataFrame({"channel_id": ch_ids, "is_usable": [True] * 8})
    bad_df = pd.DataFrame(columns=["recording_id", "stream_domain", "channel_id", "start_s", "stop_s", "reason"])
    ref_groups = {"S1": ch_ids[:4], "SC": ch_ids[4:]}
    reg_map = {c: ("S1" if i < 4 else "SC") for i, c in enumerate(ch_ids)}
    cfg = load_config()
    cfg["sorting"]["primary_sorter"] = "mock_threshold"

    prep_dir = tmp_path / "prepared_wbc"
    sort_dir = tmp_path / "sorting"
    hw_per_ch = {
        "electrode_type": "microwire",
        "sorting_mode": "per_channel",
        "sorter_name": "mock_threshold",
        "spike_reference": "cmr",
        "spike_reference_scope": "hardware_group",
        "reference_groups": ref_groups,
    }
    sort_recording(
        rec,
        recording_id="R_CACHE",
        usable_channel_ids=ch_ids,
        bad_intervals=bad_df,
        hardware_cfg=hw_per_ch,
        pipeline_cfg=cfg,
        sorting_dir=sort_dir,
        prepared_wbc_dir=prep_dir,
        input_reference_status="hardware_native",
        region_by_channel=reg_map,
    )

    # Only 2 population binary caches (S1 and SC) created instead of 8 redundant per-channel job caches!
    pop_dirs = sorted(p.name for p in prep_dir.iterdir() if p.is_dir() and p.name.startswith("pop_"))
    job_dirs = sorted(p.name for p in prep_dir.iterdir() if p.is_dir() and p.name.startswith("job_"))
    assert len(pop_dirs) == 2
    assert len(job_dirs) == 0

    # Verify bit-identity of spike timestamps and SNR vs sorting WB01 alone with the same S1 CMR population
    m_df = pd.read_parquet(sort_dir / "quality_metrics_automatic.parquet")
    sp_df = pd.read_parquet(sort_dir / "sorted_spikes_raw.parquet")
    assert not m_df.empty
    assert set(m_df["peak_channel_id"]) >= {"WB01", "WB05"}
    u0 = m_df.loc[m_df["peak_channel_id"] == "WB01"].iloc[0]
    sp0 = sp_df.loc[sp_df["unit_key"] == u0["unit_key"], "time_s"].to_numpy(float)

    # Compare against explicit single-job run restricted to WB01 via sorting_groups (triggers pop_counts == 1 path!)
    sort_single = tmp_path / "sorting_single"
    hw_single = {
        "electrode_type": "other",
        "sorting_mode": "grouped",
        "sorter_name": "mock_threshold",
        "sorting_groups": {"g_wb01": ["WB01"]},
        "spike_reference": "cmr",
        "spike_reference_scope": "hardware_group",
        "reference_groups": {"S1": ch_ids[:4]},
    }
    sort_recording(
        rec,
        recording_id="R_CACHE",
        usable_channel_ids=ch_ids,
        bad_intervals=bad_df,
        hardware_cfg=hw_single,
        pipeline_cfg=cfg,
        sorting_dir=sort_single,
        prepared_wbc_dir=tmp_path / "prepared_single",
        input_reference_status="hardware_native",
        region_by_channel=reg_map,
        geometry_xy={c: (0.0, 20.0 * i) for i, c in enumerate(ch_ids)},
    )
    m_ref = pd.read_parquet(sort_single / "quality_metrics_automatic.parquet")
    sp_ref_df = pd.read_parquet(sort_single / "sorted_spikes_raw.parquet")
    u0_ref = m_ref.iloc[0]
    sp0_ref = sp_ref_df.loc[sp_ref_df["unit_key"] == u0_ref["unit_key"], "time_s"].to_numpy(float)
    assert np.array_equal(sp0, sp0_ref)
    assert abs(float(u0["snr"]) - float(u0_ref["snr"])) < 1e-12


# ---------------------------------------------------------------------------
# P2 #8: strict_max_isi_violation_ratio=0.20, template hints, & fast AR forecast
# ---------------------------------------------------------------------------


def test_p2_8_isi_ratio_default_review_template_hint_and_fast_ar_forecast(tmp_path: Path) -> None:
    # 8A: Default config & fallback threshold = 0.20
    cfg = load_config()
    assert float(cfg["curation"]["strict_max_isi_violation_ratio"]) == pytest.approx(0.20)
    assert float(cfg["qc"]["min_plausible_median_rms_uv"]) == pytest.approx(0.35)

    # Clean unit with isi_violations_ratio ~ 0.08 (old 0.01 rejected it; 0.20 retains strict_sua)
    rng = np.random.default_rng(808)
    sf = 20000.0
    n_frames = int(60.0 * sf)
    tr = rng.normal(0.0, 5.0, size=(n_frames, 1)).astype(np.float32)
    # 450 spikes (7.5 Hz over 60 s) with 1 refractory pair (1.0 ms apart): Hill ratio ~ 0.099 < 0.20 (but > 0.01!)
    sp_times = np.linspace(0.5, 59.5, 449)
    sp_times = np.sort(np.append(sp_times, sp_times[10] + 0.0010))
    for ts in sp_times:
        i0 = int(round(ts * sf))
        tr[i0 - 4 : i0 + 5, 0] -= np.array([10, 30, 60, 90, 100, 70, 35, 15, 5], dtype=np.float32)
    w_rec = si.NumpyRecording(traces_list=[tr], sampling_frequency=sf, channel_ids=["WB01"])
    m_df, _, _ = _compute_unit_metrics_and_templates(
        recording_id="R_ISI",
        sorting_mode="per_channel",
        sorter_name="mountainsort5",
        mask_key="WB01",
        channel_ids=["WB01"],
        wave_recording=w_rec,
        unit_spikes_s={"1": sp_times},
        analysis_spans=[(0.0, 60.0)],
        curation_cfg={},  # tests fallback default in sorting.py!
    )
    row = m_df.iloc[0]
    assert 0.01 < float(row["isi_violations_ratio"]) < 0.20
    assert row["auto_tier"] == "strict_sua"

    # 8B: curation_overrides_template.csv carries inline hint in `note` while keeping `decision=""` fail-closed
    q_path = tmp_path / "unit_quality_metrics.parquet"
    m_df.to_parquet(q_path, index=False)
    rev_dir = tmp_path / "review"
    export_unit_review(
        quality_metrics_path=q_path,
        waveform_templates_path=None,
        review_dir=rev_dir,
        curation_cfg=cfg["curation"],
        recording_id="R_ISI",
    )
    tpl = pd.read_csv(rev_dir / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    assert (tpl["decision"] == "").all()
    assert (tpl["reviewer"] == "").all()
    assert all("retain" in n and "excluded" in n for n in tpl["note"].tolist())
    with pytest.raises(ReviewRefused):
        apply_manual_review(
            quality_metrics_path=q_path,
            review_dir=rev_dir,
            curation_cfg=cfg["curation"],
            overrides_csv_path=rev_dir / "curation_overrides_template.csv",
        )

    # Empty cohort template hints 'confirm_empty'
    q_empty = tmp_path / "unit_quality_metrics_empty.parquet"
    m_df.iloc[0:0].to_parquet(q_empty, index=False)
    rev_empty = tmp_path / "review_empty"
    export_unit_review(
        quality_metrics_path=q_empty,
        waveform_templates_path=None,
        review_dir=rev_empty,
        curation_cfg=cfg["curation"],
        recording_id="R_EMPTY",
    )
    tpl_e = pd.read_csv(rev_empty / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    assert tpl_e.loc[0, "decision"] == ""
    assert "confirm_empty" in tpl_e.loc[0, "note"]

    # 8C: Fast NumPy _fit_ar_ridge & _ar_forecast match reference formula to <1e-12 & FIR cache hits!
    sig_ar = np.sin(2.0 * np.pi * 6.0 * np.arange(1500) / 1000.0) + 0.05 * rng.normal(size=1500)
    order = 120
    coef_fast = _fit_ar_ridge(sig_ar, order, 1e-3)
    # Reference loop design matrix
    rows = sig_ar.size - order
    des_ref = np.empty((rows, order), dtype=float)
    for k in range(order):
        des_ref[:, k] = sig_ar[order - 1 - k : sig_ar.size - 1 - k]
    gram_ref = des_ref.T @ des_ref
    gram_ref[np.diag_indices_from(gram_ref)] += 1e-3 * max(float(np.trace(gram_ref)) / order, 1e-12)
    coef_ref = np.linalg.solve(gram_ref, des_ref.T @ sig_ar[order:])
    assert np.allclose(coef_fast, coef_ref, atol=1e-12, rtol=1e-12)

    fc_fast = _ar_forecast(sig_ar, coef_fast, 500)
    hist = list(sig_ar[-order:][::-1])
    fc_ref = np.empty(500, dtype=float)
    for i in range(500):
        v = float(np.dot(coef_fast, hist[:order]))
        fc_ref[i] = v
        hist.insert(0, v)
        hist.pop()
    assert np.allclose(fc_fast, fc_ref, atol=1e-11, rtol=1e-11)

    _cached_causal_phase_fir_taps.cache_clear()
    t1 = _cached_causal_phase_fir_taps(1000.0, 4.0, 8.0, 3.0, (50.0,))
    t2 = _cached_causal_phase_fir_taps(1000.0, 4.0, 8.0, 3.0, (50.0,))
    assert t1 is t2
    assert not t1.flags.writeable
    assert _cached_causal_phase_fir_taps.cache_info().hits == 1


# ===========================================================================
# Round-2 Real-Data Blind Trial Regressions (TRMP8_INHI BRUSH 12 raw .plx)
# ===========================================================================


def test_trmp8_dead_headstage_bank_breakdown_and_quantized_stuck_wbc_qc() -> None:
    """Dead headstage banks (33% or 50% of contacts at ~2-3 uV with ADC quantization) MUST be
    100% rejected without falsely rejecting quiet live channels (e.g. WB33) or single-hum 4-ch probes."""
    rng = np.random.default_rng(202601)
    sf = 10000.0
    n = int(12.0 * sf)
    t = np.arange(n, dtype=np.float64) / sf
    slow_lfp = (100.0 * np.sin(2.0 * np.pi * 6.0 * t)).astype(np.float32)

    # 1) 24-ch probe mirroring AFT_M01_BRUSH:
    #    - 15 live channels (~110 uV broadband, ~40 uV spike-band)
    #    - 1 quiet live contact WB33 (~43 uV broadband, ~14 uV spike-band)
    #    - 8 dead bank-2 contacts WB09-WB16 (~2.1-3.0 uV broadband, ~1.6-2.4 uV spike-band, quantized 0.5 uV steps -> stuck ~8%)
    ch_ids = [f"WB{i:02d}" for i in range(1, 17)] + [f"WB{i:02d}" for i in range(33, 41)]
    sig = np.empty((n, 24), dtype=np.float32)
    for ci, cid in enumerate(ch_ids):
        if 8 <= ci <= 15:  # WB09..WB16 dead headstage bank
            sd_dead = 2.35 if cid in {"WB10", "WB14"} else (1.95 if cid == "WB15" else 1.75)
            raw_dead = rng.normal(0.0, sd_dead, size=n)
            # Quantize to 0.5 uV ADC LSB -> ~7-9% consecutive repeated samples (matching real Plexon 16-bit dead wire)
            sig[:, ci] = (np.round(raw_dead / 0.5) * 0.5).astype(np.float32)
        elif cid == "WB33":
            sig[:, ci] = (0.4 * slow_lfp + rng.normal(0.0, 14.5, size=n)).astype(np.float32)
        else:
            sig[:, ci] = (slow_lfp + rng.normal(0.0, 41.0, size=n)).astype(np.float32)

    rec24 = si.NumpyRecording([sig], sampling_frequency=sf, channel_ids=ch_ids)
    qc24, _ = compute_channel_qc(rec24, recording_id="AFT_M01_SYN", stream_domain="WBC")
    usable_map = dict(zip(qc24["channel_id"], qc24["is_usable"]))
    for dead_cid in [f"WB{i:02d}" for i in range(9, 17)]:
        assert usable_map[dead_cid] is False, f"Dead contact {dead_cid} escaped QC:\n{qc24[qc24['channel_id'] == dead_cid]}"
    for live_cid in [f"WB{i:02d}" for i in range(1, 9)] + [f"WB{i:02d}" for i in range(33, 41)]:
        assert usable_map[live_cid] is True, f"Live contact {live_cid} falsely rejected:\n{qc24[qc24['channel_id'] == live_cid]}"

    # 2) 50% dead bank (8 dead at 2.3 uV + 8 live at 40 uV) -> breakdown-resistant P75 catches all 8 dead!
    sig16 = np.column_stack(
        [
            *[rng.normal(0.0, 40.0, size=n).astype(np.float32) for _ in range(8)],
            *[rng.normal(0.0, 2.3, size=n).astype(np.float32) for _ in range(8)],
        ]
    )
    rec16 = si.NumpyRecording([sig16], sampling_frequency=sf, channel_ids=[f"WB{i:02d}" for i in range(1, 17)])
    qc16, _ = compute_channel_qc(rec16, recording_id="HALF_DEAD", stream_domain="WBC")
    assert int(qc16["is_usable"].sum()) == 8
    assert all(bool(qc16.loc[qc16["channel_id"] == f"WB{i:02d}", "is_usable"].iloc[0]) is False for i in range(9, 17))

    # 3) 4-channel probe with 1 open-circuit 2000 uV hum wire -> only hum wire rejected; 3 live stay usable!
    sig4 = rng.normal(0.0, 10.0, size=(n, 4)).astype(np.float32)
    sig4[:, 3] += (2000.0 * np.sin(2.0 * np.pi * 50.0 * t)).astype(np.float32)
    rec4 = si.NumpyRecording([sig4], sampling_frequency=sf, channel_ids=["WB01", "WB02", "WB03", "WB04"])
    qc4, _ = compute_channel_qc(rec4, recording_id="HUM4", stream_domain="WBC")
    assert list(qc4["is_usable"].astype(bool)) == [True, True, True, False]


def test_trmp8_usable_responsive_isi_ratio_cap_preserves_sparse_evoked_burst() -> None:
    """`usable_max_isi_violation_ratio` (20.0) excludes ghost/MUA collision clusters (high fraction AND
    >20x Poisson) while preserving sparse evoked sensory neurons with <=2% refractory doublets."""
    rng = np.random.default_rng(202602)
    sf = 10000.0
    dur_s = 360.0
    n = int(dur_s * sf)
    traces = rng.normal(0.0, 8.0, size=(n, 2)).astype(np.float32)
    wf_t = np.linspace(-0.4, 0.8, 13)
    wf = (-110.0 * np.exp(-0.5 * (wf_t / 0.14) ** 2) + 35.0 * np.exp(-0.5 * ((wf_t - 0.38) / 0.20) ** 2)).astype(
        np.float32
    )

    # Unit 1 (ghost/MUA collision on ch0): ~290 spikes (~0.8 Hz), 20 refractory violations (~6.9%, ratio ~28 > 20)
    ghost_base = np.linspace(2.0, 355.0, 270)
    ghost_viols = ghost_base[:20] + 0.0012
    ghost_times = np.sort(np.concatenate([ghost_base, ghost_viols]))
    for ts in ghost_times:
        k = int(round(ts * sf))
        if 4 <= k < n - len(wf) - 4:
            traces[k - 4 : k - 4 + len(wf), 0] += wf

    # Unit 2 (sparse evoked sensory burst on ch1): 70 spikes (~0.19 Hz) with only 1 doublet (1.45% <= 2%, ratio ~24.5 > 20)
    evoked_base = np.linspace(5.0, 350.0, 69)
    evoked_times = np.sort(np.concatenate([evoked_base, np.array([evoked_base[10] + 0.0012])]))
    for ts in evoked_times:
        k = int(round(ts * sf))
        if 4 <= k < n - len(wf) - 4:
            traces[k - 4 : k - 4 + len(wf), 1] += wf

    rec = si.NumpyRecording([traces], sampling_frequency=sf, channel_ids=["WB01", "WB02"])
    cfg = load_config(None)
    qm, _, _ = _compute_unit_metrics_and_templates(
        recording_id="R_TRMP8_ISI",
        sorting_mode="per_channel",
        sorter_name="mountainsort5",
        mask_key="ref_S1__WB01",
        channel_ids=["WB01", "WB02"],
        wave_recording=rec,
        unit_spikes_s={"ghost": ghost_times, "evoked": evoked_times},
        analysis_spans=[(0.0, dur_s)],
        curation_cfg=cfg["curation"],
    )
    row_ghost = qm.loc[qm["unit_id"] == "ghost"].iloc[0]
    row_evoked = qm.loc[qm["unit_id"] == "evoked"].iloc[0]
    assert float(row_ghost["isi_violation_fraction"]) > 0.05
    assert float(row_ghost["isi_violations_ratio"]) > 20.0
    assert str(row_ghost["auto_tier"]) == "excluded"

    assert float(row_evoked["isi_violation_fraction"]) < 0.02
    assert float(row_evoked["isi_violations_ratio"]) > 20.0
    assert str(row_evoked["auto_tier"]) == "usable_responsive"


def test_trmp8_precheck_and_upstream_default_cache_reuse_and_force_recompute(tmp_path: Path) -> None:
    """Plain `ephys precheck` and `ephys upstream` MUST reuse fresh per-recording caches by default
    (preventing accidental multi-hour recomputation after parallel `--recording-id` shards), while
    `--force` recomputes and deleting a derived artifact or editing Events invalidates selectively."""
    rng = np.random.default_rng(202603)
    sf = 2000.0
    n = int(8.0 * sf)
    raw_d = tmp_path / "raw_cache"
    raw_d.mkdir()
    for rid in ("R1", "R2"):
        sig = rng.normal(0.0, 10.0, size=(n, 2)).astype(np.float32)
        np.save(raw_d / f"{rid}.npy", sig)

    proj = tmp_path / "proj_cache"
    runner = CliRunner()
    assert runner.invoke(cli_app, ["init", "--raw-dir", str(raw_d), "--out", str(proj), "--fs", "2000"]).exit_code == 0
    wb = read_excel_workbook(proj / "experiment_sheet.xlsx")
    wb["Recordings"]["group"] = ["PRE", "AFT"]
    wb["Recordings"]["animal_id"] = ["M01", "M01"]
    wb["Recordings"]["wb_input_reference"] = "hardware_native"
    wb["Recordings"]["lfp_input_reference"] = "hardware_native"
    hw = dict(zip(wb["Hardware"]["key"], wb["Hardware"]["value"]))
    hw.update(
        {
            "experimental_design": "paired",
            "electrode_type": "microwire",
            "sorting_mode": "per_channel",
            "sorter_name": "mock_threshold",
            "spike_reference": "none",
        }
    )
    wb["Hardware"] = pd.DataFrame([{"key": k, "value": v} for k, v in hw.items()])
    wb["Events"] = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "e1", "event_name": "BRUSH", "event_time_s": "3.0"},
            {"recording_id": "R2", "event_id": "e1", "event_name": "BRUSH", "event_time_s": "3.0"},
        ]
    )
    write_excel_workbook(proj / "experiment_sheet.xlsx", wb)

    # Sharded precheck R1 then R2 -> partial hint mentions --skip-completed and --force
    r_s1 = runner.invoke(cli_app, ["precheck", str(proj), "--recording-id", "R1"])
    assert r_s1.exit_code == 0, r_s1.output
    assert "--skip-completed" in r_s1.output
    r_s2 = runner.invoke(cli_app, ["precheck", str(proj), "--recording-id", "R2"])
    assert r_s2.exit_code == 0, r_s2.output

    from ephysflow.paths import RecordingLayout

    deriv = proj / "derivatives"
    lay_r1 = RecordingLayout(deriv, "R1", sorting_mode="per_channel", sorter="mock_threshold")
    lay_r2 = RecordingLayout(deriv, "R2", sorting_mode="per_channel", sorter="mock_threshold")
    qc_r1 = lay_r1.qc / "qc_summary.json"
    qc_r2 = lay_r2.qc / "qc_summary.json"
    mt_r1 = qc_r1.stat().st_mtime_ns
    mt_r2 = qc_r2.stat().st_mtime_ns

    # Plain `ephys precheck <proj>` (NO --skip-completed flag!) MUST reuse fresh caches!
    r_plain = runner.invoke(cli_app, ["precheck", str(proj)])
    assert r_plain.exit_code == 0, r_plain.output
    assert "reusing fresh precheck cache" in r_plain.output
    assert qc_r1.stat().st_mtime_ns == mt_r1
    assert qc_r2.stat().st_mtime_ns == mt_r2
    assert (deriv / "qc_precheck_manifest.json").is_file()

    # `--force` forces recomputation!
    time.sleep(0.02)
    r_force = runner.invoke(cli_app, ["precheck", str(proj), "--recording-id", "R1", "--force"])
    assert r_force.exit_code == 0, r_force.output
    assert qc_r1.stat().st_mtime_ns > mt_r1
    assert qc_r2.stat().st_mtime_ns == mt_r2

    # Deleting a derived file on R2 triggers recomputation of R2 only while R1 hits cache!
    mt_r1_after = qc_r1.stat().st_mtime_ns
    qc_r2.unlink()
    r_heal = runner.invoke(cli_app, ["precheck", str(proj)])
    assert r_heal.exit_code == 0, r_heal.output
    assert qc_r1.stat().st_mtime_ns == mt_r1_after
    assert qc_r2.is_file()

    # Sharded upstream R1 then R2, followed by plain `ephys upstream <proj>` -> reuses both!
    assert runner.invoke(cli_app, ["upstream", str(proj), "--recording-id", "R1"]).exit_code == 0
    assert runner.invoke(cli_app, ["upstream", str(proj), "--recording-id", "R2"]).exit_code == 0
    qm_r1 = lay_r1.sorting / "quality_metrics_automatic.parquet"
    qm_r2 = lay_r2.sorting / "quality_metrics_automatic.parquet"
    up_mt1 = qm_r1.stat().st_mtime_ns
    up_mt2 = qm_r2.stat().st_mtime_ns

    r_up_plain = runner.invoke(cli_app, ["upstream", str(proj)])
    assert r_up_plain.exit_code == 0, r_up_plain.output
    assert "reusing fresh sorting cache" in r_up_plain.output
    assert qm_r1.stat().st_mtime_ns == up_mt1
    assert qm_r2.stat().st_mtime_ns == up_mt2

    time.sleep(0.02)
    r_up_force = runner.invoke(cli_app, ["upstream", str(proj), "--recording-id", "R2", "--force"])
    assert r_up_force.exit_code == 0, r_up_force.output
    assert qm_r1.stat().st_mtime_ns == up_mt1
    assert qm_r2.stat().st_mtime_ns > up_mt2


def test_trmp8_init_repeatable_raw_dir_and_parallel_jobs_disambiguates_stems(tmp_path: Path) -> None:
    """`ephys init` accepts repeatable `--raw-dir` and `--jobs` for parallel multi-folder scans,
    disambiguating identical stems across folders in deterministic order."""
    rng = np.random.default_rng(202604)
    dir_pre = tmp_path / "PRE_AP20"
    dir_aft = tmp_path / "AFT_AP20"
    dir_pre.mkdir()
    dir_aft.mkdir()
    np.save(dir_pre / "1_BRUSH.npy", rng.normal(0.0, 10.0, size=(4000, 2)).astype(np.float32))
    np.save(dir_aft / "1_BRUSH.npy", rng.normal(0.0, 10.0, size=(6000, 2)).astype(np.float32))

    proj = tmp_path / "proj_multi_init"
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "init",
            "--raw-dir",
            str(dir_pre),
            "--raw-dir",
            str(dir_aft),
            "--out",
            str(proj),
            "--fs",
            "2000",
            "--jobs",
            "2",
            "--overwrite",
        ],
    )
    assert res.exit_code == 0, res.output
    wb = read_excel_workbook(proj / "experiment_sheet.xlsx")
    recs = wb["Recordings"]
    assert len(recs) == 2
    rids = set(recs["recording_id"].astype(str).tolist())
    assert rids == {"PRE_AP20__1_BRUSH", "AFT_AP20__1_BRUSH"}, rids
    durs = dict(zip(recs["recording_id"].astype(str), pd.to_numeric(recs["duration_s"])))
    assert abs(durs["PRE_AP20__1_BRUSH"] - 2.0) < 1e-6
    assert abs(durs["AFT_AP20__1_BRUSH"] - 3.0) < 1e-6


def test_trmp8_cached_plexon_rawio_emits_zero_spikeinterface_init_deprecation_warnings(tmp_path: Path) -> None:
    """`_use_cached_plexon_rawio` must import `PlexonRecordingExtractor` via `extractor_classes`
    without emitting SpikeInterface's `__init__` class-import deprecation UserWarning."""
    from ephysflow.io import _use_cached_plexon_rawio

    dummy_plx = tmp_path / "dummy.plx"
    dummy_plx.write_bytes(b"")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _use_cached_plexon_rawio(dummy_plx, object()):
            pass
    dep_warns = [
        str(w.message)
        for w in caught
        if "Importing classes at __init__ has been deprecated" in str(w.message)
    ]
    assert not dep_warns, f"Unexpected SpikeInterface deprecation warning(s): {dep_warns}"


def test_tetrode_ppc_reused_coordinates_and_nonconsecutive_wiring():
    """Local XY offsets on another tetrode cannot identify a nearest wire."""
    channels = ["WB01", "WB02", "WB03", "WB04", "WB05", "WB06", "WB07", "WB08"]
    groups = {"A": channels[::2], "B": channels[1::2]}
    xy = [(0, 0), (12.5, 12.5), (0, 12.5), (12.5, 0)]
    geometry = pd.DataFrame(
        [(ch, *xy[i // 2]) for i, ch in enumerate(channels)], columns=["channel_id", "x_um", "y_um"]
    )
    t = np.arange(12000) / 1000
    signals = np.column_stack([np.cos(2 * np.pi * t * 8 + j / 4) for j in range(len(channels))])
    kwargs = dict(
        recording_id="r",
        unit_spike_trains={"u": np.arange(2.5, 9.5, 0.125)},
        curated_units_df=pd.DataFrame({"unit_key": ["u"], "peak_channel_id": ["WB01"]}),
        regions_df=pd.DataFrame({"channel_id": channels, "region": "Hippocampus"}),
        geometry_df=geometry,
        bands={"theta": (6.0, 10.0)},
    )
    # The zero-distance wire WB02 belongs to the other tetrode. WB03 on
    # the correct tetrode is farther away than WB05 and WB07.
    out = compute_spike_field_ppc(signals, 1000, channels, tetrode_groups=groups, **kwargs)
    assert out.channel_id.tolist() == ["WB05"]
    assert out.lfp_pairing_scope.tolist() == ["same_region_other_channel"]
    same = compute_spike_field_ppc(
        signals, 1000, channels, tetrode_groups=groups, prefer_other_channel_in_region=False, **kwargs
    )
    assert same.channel_id.tolist() == ["WB01"]
    # A separate stream has its own geometry and no declared WBC group membership.
    other = compute_spike_field_ppc(
        signals, 1000, channels, tetrode_groups=groups, lfp_source_domain="LFP", **kwargs
    )
    assert other.channel_id.tolist() == ["WB02"]
    with pytest.raises(ValueError, match="Ambiguous tetrode"):
        compute_spike_field_ppc(signals, 1000, channels, tetrode_groups={**groups, "X": ["WB01"]}, **kwargs)
