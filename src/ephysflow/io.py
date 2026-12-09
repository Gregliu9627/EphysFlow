"""Lazy, chunk-streamable recording I/O adapters for in-vivo electrophysiology.

Eliminates full-recording in-memory NumPy materialization so high-channel-count
silicon probes (64–384+ channels, 1–2 hours) run safely on modest RAM.
Supports `.npy`, binary `.dat`/`.bin`, Plexon `.plx`/`.pl2`, and any
SpikeInterface-readable continuous format (`intan`, `openephys`, `neuralynx`,
`blackrock`, `spikegadgets`, `maxwell`, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np


@dataclass(frozen=True)
class StreamInfo:
    recording_id: str
    file_path: str
    file_format: str
    stream_domain: str  # WBC | LFP
    sampling_rate_hz: float
    n_channels: int
    n_frames: int
    duration_s: float
    channel_ids: tuple[str, ...]
    estimated_cache_gib: float


def detect_file_format(path: Path, explicit_format: str | None = None) -> str:
    if explicit_format and str(explicit_format).strip():
        return str(explicit_format).strip().lower()
    name_l = path.name.lower()
    if name_l.endswith((".ap.bin", ".lf.bin")) and path.with_suffix(".meta").is_file():
        return "spikeglx"
    suf = path.suffix.lower()
    if suf in {".plx", ".pl2"}:
        return "plexon"
    if suf == ".npy":
        return "npy"
    if suf in {".bin", ".dat", ".raw"}:
        return "binary"
    if suf == ".nwb":
        return "nwb"
    if suf in {".rhd", ".rhs"}:
        return "intan"
    if suf in {".ns1", ".ns2", ".ns3", ".ns4", ".ns5", ".ns6"}:
        return "blackrock"
    if suf == ".ncs":
        return "neuralynx"
    if suf in {".edf", ".bdf"}:
        return "edf"
    if suf == ".rec":
        return "spikegadgets"
    if suf in {".h5", ".hdf5"}:
        return "maxwell"
    if path.is_dir():
        return "openephys"
    return "spikeinterface"


def _parse_channel_ids(raw: Any, n_channels: int, prefix: str) -> list[str]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)) or not str(raw).strip():
        return [f"{prefix}{i + 1:02d}" for i in range(n_channels)]
    text = str(raw).replace(";", ",")
    ids = [tok.strip() for tok in text.split(",") if tok.strip()]
    if len(ids) != n_channels:
        raise ValueError(f"channel_ids length ({len(ids)}) does not match n_channels ({n_channels})")
    return ids


def open_stream_recording(
    file_path: str | Path,
    *,
    stream_domain: str = "WBC",
    file_format: str | None = None,
    sampling_rate_hz: float | None = None,
    dtype: str | None = None,
    num_channels: int | None = None,
    channel_ids: str | list[str] | None = None,
    stream_id: str | None = None,
    stream_name: str | None = None,
    gain_to_uV: float | None = None,
) -> Any:
    """Open a continuous stream as a lazy SpikeInterface `BaseRecording` without loading into RAM."""
    import spikeinterface as si
    import spikeinterface.extractors as se

    p = Path(file_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Recording path does not exist: {p}")

    fmt = detect_file_format(p, file_format)
    prefix = "WB" if stream_domain.upper() == "WBC" else "LFP"

    if fmt == "npy":
        if sampling_rate_hz is None or not np.isfinite(float(sampling_rate_hz)):
            raise ValueError(f"{p.name}: npy input requires explicit sampling_rate_hz")
        arr = np.load(p, mmap_mode="r")
        if arr.ndim == 1:
            arr = arr[:, None]
        n_ch = int(arr.shape[1])
        ch_ids = (
            list(channel_ids)
            if isinstance(channel_ids, (list, tuple))
            else _parse_channel_ids(channel_ids, n_ch, prefix)
        )
        # Keep memory-mapped backing via NumpyRecording
        rec = si.NumpyRecording([arr], sampling_frequency=float(sampling_rate_hz), channel_ids=ch_ids)
    elif fmt == "binary":
        if sampling_rate_hz is None or num_channels is None or not dtype:
            raise ValueError(f"{p.name}: binary input requires sampling_rate_hz, num_channels, and dtype")
        n_ch_int = int(num_channels)
        itemsize = int(np.dtype(str(dtype)).itemsize)
        if n_ch_int <= 0 or itemsize <= 0:
            raise ValueError(f"{p.name}: binary input requires positive num_channels and valid dtype")
        frame_bytes = n_ch_int * itemsize
        file_bytes = int(p.stat().st_size)
        if file_bytes <= 0 or (file_bytes % frame_bytes) != 0:
            rem = file_bytes % frame_bytes
            raise ValueError(
                f"{p.name}: binary file size ({file_bytes} bytes) is not an integer multiple of frame size "
                f"({frame_bytes} bytes = {n_ch_int} channels x {itemsize} bytes/{dtype}); "
                f"trailing {rem} incomplete byte(s) indicate a truncated or misconfigured binary file."
            )
        ch_ids = (
            list(channel_ids)
            if isinstance(channel_ids, (list, tuple))
            else _parse_channel_ids(channel_ids, n_ch_int, prefix)
        )
        rec = se.read_binary(
            file_paths=str(p),
            sampling_frequency=float(sampling_rate_hz),
            dtype=str(dtype),
            num_channels=n_ch_int,
            channel_ids=ch_ids,
        )
    elif fmt == "plexon":
        kwargs: dict[str, Any] = {}
        if stream_id:
            kwargs["stream_id"] = str(stream_id)
        elif stream_name:
            kwargs["stream_name"] = str(stream_name)
        reader = se.read_plexon2 if p.suffix.lower() == ".pl2" else se.read_plexon
        rec = reader(str(p), **kwargs)
    elif fmt == "nwb":
        reader_nwb = getattr(se, "read_nwb_recording", None) or getattr(se, "read_nwb", None)
        if reader_nwb is None:
            raise ValueError("Installed SpikeInterface version lacks NWB recording reader (`read_nwb_recording`).")
        kwargs = {}
        if stream_name:
            kwargs["electrical_series_name"] = str(stream_name)
        elif stream_id:
            kwargs["electrical_series_name"] = str(stream_id)
        rec = reader_nwb(str(p), **kwargs)
    elif fmt == "spikeglx":
        sglx_folder = p.parent if p.is_file() else p
        kwargs = {}
        if stream_id:
            kwargs["stream_id"] = str(stream_id)
        elif stream_name:
            kwargs["stream_name"] = str(stream_name)
        elif p.is_file():
            want_suf = ".lf" if p.name.lower().endswith(".lf.bin") else ".ap"
            try:
                stream_names, stream_ids = se.get_neo_streams("spikeglx", str(sglx_folder))
                matched = [
                    sid for sid in stream_ids if str(sid).lower().endswith(want_suf)
                ] or [
                    sid for sid, sn in zip(stream_ids, stream_names) if want_suf.lstrip(".") in str(sn).lower()
                ]
                if matched:
                    kwargs["stream_id"] = matched[0]
            except Exception:
                pass
        rec = se.read_spikeglx(str(sglx_folder), **kwargs)
    else:
        reader_fn = getattr(se, f"read_{fmt}", None)
        if reader_fn is None:
            raise ValueError(f"Unsupported SpikeInterface reader format: {fmt!r}")
        kwargs = {}
        if stream_id:
            kwargs["stream_id"] = str(stream_id)
        if stream_name:
            kwargs["stream_name"] = str(stream_name)
        rec = reader_fn(str(p), **kwargs)

    if gain_to_uV is not None and np.isfinite(float(gain_to_uV)):
        rec.set_channel_gains(float(gain_to_uV))
        rec.set_channel_offsets(0.0)
    _validate_recording_timeline(rec, p, fmt)
    return rec


def _validate_recording_timeline(rec: Any, path: Path, fmt: str) -> None:
    """Fail closed on multi-segment recordings or internal acquisition gaps/discontinuities.

    Downstream event/epoch alignment maps physical timestamps directly onto continuous
    sample indices (`idx = t * fs`). Silently dropping segments 1..K or flattening paused
    Plexon `.plx` data blocks would silently lose recordings or align events to wrong samples.
    """
    sf = float(rec.get_sampling_frequency())
    if not np.isfinite(sf) or sf <= 0.0:
        raise ValueError(f"{path.name}: invalid non-positive sampling frequency {sf!r}.")

    # 1. Multi-segment guard (e.g., Open Ephys multi-segment sessions or multi-segment containers)
    n_segs = int(rec.get_num_segments()) if hasattr(rec, "get_num_segments") else 1
    if n_segs != 1:
        seg_durs = [
            round(int(rec.get_num_frames(segment_index=s)) / sf, 3)
            for s in range(n_segs)
        ]
        raise ValueError(
            f"{path.name}: multi-segment recording detected ({n_segs} segments, durations_s={seg_durs}); "
            "EphysFlow requires a single continuous segment per recording row so later segments are never "
            "silently dropped. Split multi-segment sessions into separate recording entries or continuous files."
        )

    # 2. Explicit sample time-vector discontinuity & cumulative mid-recording drift guard (chunked for low RAM!)
    if hasattr(rec, "has_time_vector") and rec.has_time_vector(segment_index=0):
        raw_tv = None
        segs = getattr(rec, "segments", None) or getattr(rec, "_recording_segments", None)
        if segs and len(segs) > 0:
            raw_tv = getattr(segs[0], "time_vector", None)
            if raw_tv is None:
                raw_tv = getattr(segs[0], "_time_vector", None)
        times_src = raw_tv if (raw_tv is not None and hasattr(raw_tv, "__len__") and hasattr(raw_tv, "__getitem__")) else rec.get_times(segment_index=0)
        n_tv = len(times_src)
        if n_tv >= 2:
            expected_dt = 1.0 / sf
            tol = max(1.5 * expected_dt, 1.0e-3)
            cum_tol = max(2.0 * expected_dt, 2.0e-3)
            t0_tv = float(times_src[0])
            if not np.isfinite(t0_tv):
                raise ValueError(f"{path.name}: non-finite starting sample timestamp detected.")
            tv_chunk = 1_000_000
            for start in range(0, n_tv - 1, tv_chunk):
                stop = min(n_tv, start + tv_chunk + 1)
                seg_t = np.asarray(times_src[start:stop], dtype=np.float64)
                if not np.all(np.isfinite(seg_t)):
                    raise ValueError(f"{path.name}: non-finite sample timestamps detected.")
                dt = np.diff(seg_t)
                if float(np.min(dt)) <= 0.0 or float(np.max(np.abs(dt - expected_dt))) > tol:
                    raise ValueError(
                        f"{path.name}: discontinuous or non-uniform sample timestamps detected "
                        f"(expected dt={expected_dt:.6g}s, observed [{float(np.min(dt)):.6g}, {float(np.max(dt)):.6g}]s); "
                        "cannot map physical event/epoch times onto sample indices."
                    )
                exp_seg = t0_tv + np.arange(start, stop, dtype=np.float64) * expected_dt
                drift_seg = seg_t - exp_seg
                max_local = int(np.argmax(np.abs(drift_seg)))
                if abs(float(drift_seg[max_local])) > cum_tol:
                    max_idx = start + max_local
                    raise ValueError(
                        f"{path.name}: cumulative mid-recording timestamp drift detected at sample {max_idx} "
                        f"(expected t={float(exp_seg[max_local]):.4f}s, observed t={float(seg_t[max_local]):.4f}s, "
                        f"drift={float(drift_seg[max_local]):.4f}s)."
                    )

    # 3. Plexon .plx continuous slow-channel block timestamp discontinuity guard
    # Neo's PlexonRawIO concatenates type-5 continuous data blocks into a single segment even when
    # acquisition paused mid-file, flattening gaps and shifting all post-gap samples earlier.
    if str(fmt).lower() == "plexon" and path.suffix.lower() == ".plx":
        neo_reader = getattr(rec, "neo_reader", None)
        data_blocks = getattr(neo_reader, "_data_blocks", None) if neo_reader is not None else None
        if isinstance(data_blocks, dict) and 5 in data_blocks:
            tick_hz = float(
                getattr(
                    neo_reader,
                    "_global_ssampling_rate",
                    getattr(neo_reader, "_global_sampling_rate", 0.0),
                )
                or 0.0
            )
            if tick_hz <= 0.0:
                tick_hz = sf

            sig_chs = (getattr(neo_reader, "header", None) or {}).get("signal_channels", [])
            active_rec_ids = {str(c) for c in rec.get_channel_ids()}
            checked_any = False
            ch_candidates: list[tuple[int, str, float]] = []
            for ch in sig_chs:
                cid_str = str(ch["id"])
                cname = str(ch["name"])
                if not active_rec_ids or cid_str in active_rec_ids or cname in active_rec_ids:
                    try:
                        ch_candidates.append((int(cid_str), cname, float(ch["sampling_rate"])))
                    except (TypeError, ValueError):
                        continue
            if not ch_candidates:
                for raw_cid in data_blocks[5].keys():
                    try:
                        ch_candidates.append((int(raw_cid), str(raw_cid), sf))
                    except (TypeError, ValueError):
                        continue

            for int_cid, ch_label, ch_sr in ch_candidates:
                blks = data_blocks[5].get(int_cid)
                if blks is None or len(blks) == 0:
                    continue
                checked_any = True
                ch_sf = float(ch_sr if (np.isfinite(ch_sr) and ch_sr > 0.0) else sf)
                per_block_tol_s = max(2.0 / ch_sf, 5.0e-4)
                cum_tol_s = max(2.0 / ch_sf, 2.0e-3)
                ts_s = np.asarray(blks["timestamp"], dtype=np.float64) / tick_hz
                n_samp = (np.asarray(blks["size"], dtype=np.int64) // 2).astype(np.float64)
                if abs(float(ts_s[0])) > cum_tol_s:
                    raise ValueError(
                        f"{path.name}: Plexon .plx channel {ch_label!r} starts at non-zero timestamp "
                        f"t={float(ts_s[0]):.4f}s (expected 0.0s); sample-index alignment would shift events and epochs."
                    )
                if ts_s.size >= 2:
                    expected_next = ts_s[:-1] + (n_samp[:-1] / ch_sf)
                    gaps = ts_s[1:] - expected_next
                    bad_idx = np.flatnonzero(np.abs(gaps) > per_block_tol_s)
                    if bad_idx.size > 0:
                        k = int(bad_idx[0])
                        raise ValueError(
                            f"{path.name}: Plexon .plx acquisition gap/discontinuity detected on channel "
                            f"{ch_label!r} at t={float(expected_next[k]):.4f}s (gap={float(gaps[k]):.4f}s; "
                            f"next block starts at t={float(ts_s[k + 1]):.4f}s). Flattening paused .plx blocks "
                            "would misalign events and epochs to the wrong samples."
                        )
                    # Cumulative drift guard: even micro-gaps individually below per-block tolerance
                    # MUST NOT accumulate into macro event/epoch misalignment across many blocks!
                    cum_samples = np.concatenate([[0.0], np.cumsum(n_samp[:-1])])
                    expected_ts = ts_s[0] + (cum_samples / ch_sf)
                    cum_drift = ts_s - expected_ts
                    bad_cum = np.flatnonzero(np.abs(cum_drift) > cum_tol_s)
                    if bad_cum.size > 0:
                        k_c = int(bad_cum[0])
                        max_k = int(np.argmax(np.abs(cum_drift)))
                        raise ValueError(
                            f"{path.name}: Plexon .plx cumulative timestamp drift detected on channel "
                            f"{ch_label!r} at block {k_c} (expected t={float(expected_ts[k_c]):.4f}s, "
                            f"observed t={float(ts_s[k_c]):.4f}s, drift={float(cum_drift[k_c]):.4f}s, "
                            f"max_drift={float(cum_drift[max_k]):.4f}s). Flattening gapped .plx blocks "
                            "would misalign events and epochs."
                        )
            _ = checked_any

    # 4. Open Ephys single-segment internal timestamp/sample-number discontinuity guard
    # SpikeInterface OpenEphysBinaryRecordingExtractor defaults to `load_sync_timestamps=False`
    # and assumes linear timestamps, silently flattening jumps in timestamps.npy / sample_numbers.npy!
    neo_reader_oe = getattr(rec, "neo_reader", None)
    if str(fmt).lower() == "openephys" or (
        neo_reader_oe is not None and "openephys" in type(neo_reader_oe).__name__.lower()
    ):
        _validate_openephys_single_segment_timestamps(rec, neo_reader_oe, path, sf)


def _check_1d_timestamp_array_continuity(
    arr: np.ndarray,
    *,
    sf: float,
    expected_frames: int,
    label: str,
    path: Path,
) -> None:
    """Chunked, low-RAM continuity check on an Open Ephys `sample_numbers.npy` or `timestamps.npy` array."""
    n = int(arr.shape[0]) if arr.ndim >= 1 else 0
    if n != expected_frames:
        raise ValueError(
            f"{path.name}: Open Ephys {label} length ({n}) does not match continuous data frames ({expected_frames})."
        )
    if n < 2:
        return

    is_int = np.issubdtype(arr.dtype, np.integer)
    chunk = 1_000_000
    if is_int:
        # Allow constant positive integer step >= 1 (e.g. step=1 on 30 kHz AP or constant step=30
        # on decimated 1 kHz Open Ephys LFP streams) while failing closed on ANY step change/gap!
        expected_step = int(arr[1]) - int(arr[0])
        if expected_step < 1:
            raise ValueError(
                f"{path.name}: Open Ephys {label} has non-positive initial step ({expected_step}) at sample 0."
            )
        for start in range(0, n - 1, chunk):
            stop = min(n, start + chunk + 1)
            seg = np.asarray(arr[start:stop], dtype=np.int64)
            diffs = np.diff(seg)
            bad = np.flatnonzero(diffs != expected_step)
            if bad.size > 0:
                idx = start + int(bad[0])
                step = int(diffs[int(bad[0])])
                raise ValueError(
                    f"{path.name}: Open Ephys {label} acquisition gap/discontinuity at sample {idx} "
                    f"(step={step} ticks, expected constant {expected_step}; gap={(step - expected_step) / (sf * expected_step):.4f}s). "
                    "Flattening discontinuous Open Ephys streams would misalign events and epochs."
                )
    else:
        expected_dt = 1.0 / sf
        step_tol = max(1.5 * expected_dt, 5.0e-4)
        cum_tol = max(2.0 * expected_dt, 2.0e-3)
        t0 = float(arr[0])
        if not np.isfinite(t0):
            raise ValueError(f"{path.name}: Open Ephys {label} contains non-finite starting timestamp.")
        for start in range(0, n - 1, chunk):
            stop = min(n, start + chunk + 1)
            seg = np.asarray(arr[start:stop], dtype=np.float64)
            if not np.all(np.isfinite(seg)):
                raise ValueError(f"{path.name}: Open Ephys {label} contains non-finite timestamps.")
            diffs = np.diff(seg)
            bad = np.flatnonzero((diffs <= 0.0) | (np.abs(diffs - expected_dt) > step_tol))
            if bad.size > 0:
                idx = start + int(bad[0])
                dt_v = float(diffs[int(bad[0])])
                raise ValueError(
                    f"{path.name}: Open Ephys {label} timestamp jump/discontinuity at sample {idx} "
                    f"(t={float(seg[int(bad[0])]):.4f}s, dt={dt_v:.6g}s vs expected {expected_dt:.6g}s, "
                    f"gap={dt_v - expected_dt:.4f}s). Flattening gapped Open Ephys streams would misalign events and epochs."
                )
            # Check cumulative drift at EVERY sample inside the chunk (catches mid-recording drift
            # that later recovers so start & end timestamps still match!).
            expected_seg = t0 + np.arange(start, stop, dtype=np.float64) * expected_dt
            drift_seg = seg - expected_seg
            bad_drift = np.flatnonzero(np.abs(drift_seg) > cum_tol)
            if bad_drift.size > 0:
                b0 = int(bad_drift[0])
                idx_d = start + b0
                max_b = int(np.argmax(np.abs(drift_seg)))
                raise ValueError(
                    f"{path.name}: Open Ephys {label} cumulative timestamp drift detected at sample {idx_d} "
                    f"(expected t={float(expected_seg[b0]):.4f}s, observed t={float(seg[b0]):.4f}s, "
                    f"drift={float(drift_seg[b0]):.4f}s, chunk_max_drift={float(drift_seg[max_b]):.4f}s). "
                    "Sample-index alignment would map events to wrong timestamps."
                )
        t_end = float(arr[n - 1])
        exp_span = float(n - 1) * expected_dt
        obs_span = t_end - t0
        if abs(obs_span - exp_span) > cum_tol:
            raise ValueError(
                f"{path.name}: Open Ephys {label} cumulative timestamp drift detected "
                f"(observed span {obs_span:.4f}s vs continuous {exp_span:.4f}s, drift={obs_span - exp_span:.4f}s)."
            )


def _validate_openephys_single_segment_timestamps(
    rec: Any,
    neo_reader: Any,
    path: Path,
    sf: float,
) -> None:
    """Inspect Open Ephys binary (`sample_numbers.npy` / `timestamps.npy`) or legacy (`.continuous`)
    timestamps so single-segment internal acquisition pauses never get flattened."""
    if neo_reader is None:
        return

    # Legacy OpenEphysRawIO (.continuous): Neo computes `_sig_has_gap` and `_gap_mode` (logging only
    # a warning while flattening gapped records into a contiguous array!). Fail closed on any gap!
    sig_has_gap = getattr(neo_reader, "_sig_has_gap", None)
    if isinstance(sig_has_gap, dict) and 0 in sig_has_gap:
        gap_chs = [ch for ch, has_gap in sig_has_gap[0].items() if bool(has_gap)]
        if gap_chs:
            raise ValueError(
                f"{path.name}: Open Ephys legacy .continuous recording has internal timestamp gap(s) "
                f"on channel index(es) {gap_chs[:5]}; acquisition pause would misalign events and epochs."
            )
    if bool(getattr(neo_reader, "_gap_mode", False)):
        raise ValueError(
            f"{path.name}: Open Ephys legacy .continuous recording entered Neo _gap_mode due to internal "
            "timestamp discontinuities; acquisition pause would misalign events and epochs."
        )
    sigs_mm = getattr(neo_reader, "_sigs_memmap", None)
    if isinstance(sigs_mm, dict) and 0 in sigs_mm and isinstance(sigs_mm[0], dict):
        for ch_idx, mm in sigs_mm[0].items():
            if len(mm) >= 2 and "timestamp" in mm.dtype.names and "nb_sample" in mm.dtype.names:
                ts_blk = np.asarray(mm["timestamp"], dtype=np.int64)
                nb_blk = np.asarray(mm["nb_sample"], dtype=np.int64)
                if np.any(np.diff(ts_blk) != nb_blk[:-1]):
                    raise ValueError(
                        f"{path.name}: Open Ephys legacy .continuous channel {ch_idx} has discontinuous "
                        "block timestamps; acquisition pause would misalign events and epochs."
                    )

    # Binary OpenEphysBinaryRawIO (`structure.oebin` + `continuous/<stream>/continuous.dat`)
    sig_streams = getattr(neo_reader, "_sig_streams", None)
    if not isinstance(sig_streams, dict) or not sig_streams:
        return
    block_idx = int(getattr(rec, "block_index", 0) or 0)
    seg_map = (sig_streams.get(block_idx) or {}).get(0) or {}
    if not seg_map:
        return

    target_stream_name = getattr(rec, "stream_name", None)
    target_stream_id = getattr(rec, "stream_id", None)
    matched_dirs: list[Path] = []
    for s_idx, info in seg_map.items():
        if not isinstance(info, dict):
            continue
        s_name = info.get("stream_name")
        raw_fn = info.get("raw_filename")
        if not raw_fn:
            continue
        if (
            (target_stream_name is not None and str(s_name) == str(target_stream_name))
            or (target_stream_id is not None and str(s_idx) == str(target_stream_id))
            or len(seg_map) == 1
        ):
            matched_dirs.append(Path(str(raw_fn)).parent)
    if not matched_dirs:
        for info in seg_map.values():
            if isinstance(info, dict) and info.get("raw_filename"):
                matched_dirs.append(Path(str(info["raw_filename"])).parent)

    n_frames = int(rec.get_num_frames(segment_index=0))
    checked_dirs: set[Path] = set()
    for cdir in matched_dirs:
        cdir_res = cdir.resolve()
        if cdir_res in checked_dirs or not cdir_res.is_dir():
            continue
        checked_dirs.add(cdir_res)
        for fname in ("sample_numbers.npy", "timestamps.npy", "synchronized_timestamps.npy"):
            fp = cdir_res / fname
            if not fp.is_file():
                continue
            arr = np.load(fp, mmap_mode="r")
            _check_1d_timestamp_array_continuity(
                arr,
                sf=sf,
                expected_frames=n_frames,
                label=fname,
                path=path,
            )


def get_recording_start_time_s(rec: Any) -> float:
    """Return physical start time (seconds) of segment 0 on a SpikeInterface recording (0.0 if unset).

    Priority:
    1. Open Ephys synchronized / float timestamps (`synchronized_timestamps.npy` -> float `timestamps.npy`)
       so a shared hardware sync clock ALWAYS takes precedence over local zero-based stream `t_start`!
    2. Explicit SpikeInterface segment `time_vector[0]` or `t_start`.
    3. Open Ephys `info['t_start']` or Neo `get_signal_t_start`.
    """
    neo_reader = getattr(rec, "neo_reader", None)
    if neo_reader is not None:
        # 1. Open Ephys binary synchronized_timestamps.npy / float timestamps.npy ALWAYS win over local t_start=0
        sig_streams = getattr(neo_reader, "_sig_streams", None)
        if isinstance(sig_streams, dict) and sig_streams:
            block_idx = int(getattr(rec, "block_index", 0) or 0)
            seg_map = (sig_streams.get(block_idx) or {}).get(0) or {}
            target_sname = getattr(rec, "stream_name", None)
            target_sid = getattr(rec, "stream_id", None)
            for s_idx, info in seg_map.items():
                if not isinstance(info, dict):
                    continue
                if (
                    (target_sname is not None and str(info.get("stream_name")) == str(target_sname))
                    or (target_sid is not None and str(s_idx) == str(target_sid))
                    or len(seg_map) == 1
                ):
                    raw_fn = info.get("raw_filename")
                    if raw_fn:
                        cdir = Path(str(raw_fn)).parent
                        for fname in ("synchronized_timestamps.npy", "timestamps.npy"):
                            fp = cdir / fname
                            if fp.is_file():
                                arr = np.load(fp, mmap_mode="r")
                                if arr.ndim >= 1 and arr.shape[0] > 0 and not np.issubdtype(arr.dtype, np.integer):
                                    v0 = float(arr[0])
                                    if np.isfinite(v0):
                                        return v0

    # 2. Explicit SpikeInterface segment time_vector[0] or t_start (supports SI 0.101-0.106+)
    segs = getattr(rec, "segments", None) or getattr(rec, "_recording_segments", None)
    if segs:
        seg0 = segs[0]
        tv = getattr(seg0, "time_vector", None)
        if tv is None:
            tv = getattr(seg0, "_time_vector", None)
        if tv is not None and len(tv) > 0:
            val = float(tv[0])
            if np.isfinite(val):
                return val
        ts_val = getattr(seg0, "t_start", None)
        if ts_val is None:
            ts_val = getattr(seg0, "_t_start", None)
        if ts_val is not None and np.isfinite(float(ts_val)):
            return float(ts_val)

    # 3. Fallback to Neo info["t_start"] / get_signal_t_start
    if neo_reader is not None:
        sig_streams = getattr(neo_reader, "_sig_streams", None)
        if isinstance(sig_streams, dict) and sig_streams:
            block_idx = int(getattr(rec, "block_index", 0) or 0)
            seg_map = (sig_streams.get(block_idx) or {}).get(0) or {}
            target_sname = getattr(rec, "stream_name", None)
            target_sid = getattr(rec, "stream_id", None)
            for s_idx, info in seg_map.items():
                if not isinstance(info, dict):
                    continue
                if (
                    (target_sname is not None and str(info.get("stream_name")) == str(target_sname))
                    or (target_sid is not None and str(s_idx) == str(target_sid))
                    or len(seg_map) == 1
                ):
                    if info.get("t_start") is not None and np.isfinite(float(info["t_start"])):
                        return float(info["t_start"])
        if hasattr(neo_reader, "get_signal_t_start"):
            try:
                block_idx = int(getattr(rec, "block_index", 0) or 0)
                stream_idx = int(getattr(rec, "stream_index", 0) or 0)
                v0 = float(neo_reader.get_signal_t_start(block_idx, 0, stream_index=stream_idx))
                if np.isfinite(v0):
                    return v0
            except Exception:
                pass
    if hasattr(rec, "get_start_time"):
        try:
            v_pub = float(rec.get_start_time(segment_index=0))
            if np.isfinite(v_pub):
                return v_pub
        except Exception:
            pass
    return 0.0


def inspect_recording(
    file_path: str | Path,
    *,
    recording_id: str | None = None,
    stream_domain: str = "WBC",
    metadata_row: Mapping[str, Any] | None = None,
) -> StreamInfo:
    """Inspect a recording lazily (zero full-array copy) and return dimensions & cache estimate."""
    p = Path(file_path).expanduser().resolve()
    meta = dict(metadata_row or {})
    dom = stream_domain.upper()
    pref = "wbc" if dom == "WBC" else "lfp"

    fmt = meta.get(f"{pref}_file_format") or meta.get("file_format")
    fs = meta.get(f"{pref}_sampling_rate_hz") or meta.get("sampling_rate_hz") or meta.get("fs")
    dtype = meta.get(f"{pref}_dtype") or meta.get("dtype")
    n_ch = meta.get(f"{pref}_num_channels") or meta.get("num_channels")
    ch_ids = meta.get(f"{pref}_channel_ids") or meta.get("channel_ids")
    sid = meta.get(f"{pref}_stream_id") or meta.get("stream_id")
    sname = meta.get(f"{pref}_stream_name") or meta.get("stream_name")

    rec = open_stream_recording(
        p,
        stream_domain=dom,
        file_format=str(fmt) if fmt is not None and str(fmt).strip() else None,
        sampling_rate_hz=float(fs) if fs is not None and str(fs).strip() != "" else None,
        dtype=str(dtype) if dtype is not None and str(dtype).strip() else None,
        num_channels=int(float(n_ch)) if n_ch is not None and str(n_ch).strip() != "" else None,
        channel_ids=str(ch_ids) if ch_ids is not None and str(ch_ids).strip() else None,
        stream_id=str(sid) if sid is not None and str(sid).strip() else None,
        stream_name=str(sname) if sname is not None and str(sname).strip() else None,
    )
    sf = float(rec.get_sampling_frequency())
    n_frames = int(rec.get_num_frames(segment_index=0))
    ids = tuple(str(c) for c in rec.get_channel_ids())
    est_gib = (len(ids) * n_frames * 4) / (1024.0**3)
    return StreamInfo(
        recording_id=str(recording_id or p.stem),
        file_path=str(p),
        file_format=detect_file_format(p, str(fmt) if fmt else None),
        stream_domain=dom,
        sampling_rate_hz=sf,
        n_channels=len(ids),
        n_frames=n_frames,
        duration_s=n_frames / sf if sf > 0 else 0.0,
        channel_ids=ids,
        estimated_cache_gib=round(est_gib, 4),
    )


def get_traces_in_uV(
    recording: Any,
    *,
    segment_index: int = 0,
    start_frame: int | None = None,
    end_frame: int | None = None,
    channel_ids: list[str] | None = None,
) -> np.ndarray:
    """Version-safe scaled trace reader (`return_in_uV` on SI >=0.103, fallback `return_scaled`)."""
    kwargs: dict[str, Any] = {"segment_index": segment_index}
    if start_frame is not None:
        kwargs["start_frame"] = start_frame
    if end_frame is not None:
        kwargs["end_frame"] = end_frame
    if channel_ids is not None:
        kwargs["channel_ids"] = channel_ids
    try:
        return recording.get_traces(return_in_uV=True, **kwargs)
    except TypeError:
        return recording.get_traces(return_scaled=True, **kwargs)


def iter_recording_chunks(
    recording: Any,
    *,
    chunk_duration_sec: float = 10.0,
    channel_ids: list[str] | None = None,
    return_scaled: bool = True,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield `(start_frame, end_frame, traces_float32)` lazily across segment 0."""
    sf = float(recording.get_sampling_frequency())
    n_frames = int(recording.get_num_frames(segment_index=0))
    step = max(1, int(round(float(chunk_duration_sec) * sf)))
    for start in range(0, n_frames, step):
        stop = min(n_frames, start + step)
        if return_scaled:
            traces = get_traces_in_uV(
                recording, segment_index=0, start_frame=start, end_frame=stop, channel_ids=channel_ids
            )
        else:
            traces = recording.get_traces(
                segment_index=0, start_frame=start, end_frame=stop, channel_ids=channel_ids
            )
        yield start, stop, np.asarray(traces, dtype=np.float32)
