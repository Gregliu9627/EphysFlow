"""Lazy, chunk-streamable recording I/O adapters for in-vivo electrophysiology.

Eliminates full-recording in-memory NumPy materialization so high-channel-count
silicon probes (64–384+ channels, 1–2 hours) run safely on modest RAM.
Supports `.npy`, binary `.dat`/`.bin`, Plexon `.plx`/`.pl2`, and any
SpikeInterface-readable continuous format (`intan`, `openephys`, `neuralynx`,
`blackrock`, `spikegadgets`, `maxwell`, etc.).
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
from dataclasses import dataclass
import inspect
from pathlib import Path
import re
import threading
import types
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

_PLEXON_RAWIO_CACHE: OrderedDict[tuple[str, int, int, int], Any] = OrderedDict()
_PLEXON_CACHE_LOCK = threading.Lock()
_PLEXON_PATCH_LOCK = threading.Lock()
_PLEXON_CACHE_MAX = 2


def _patch_plexon_rawio_tail_slice(neo_reader: Any) -> Any:
    """Restore physical origins and index unequal PLX packets by their preceding sample counts.

    Also edge-holds any trailing 1-sample per-channel length delta (e.g. OmniPlex FP streams where
    native channel length is 1 sample shorter than stream length) without crashing or injecting zeros.
    """
    if neo_reader is None or type(neo_reader).__name__ != "PlexonRawIO":
        return neo_reader
    if getattr(neo_reader, "_ephysflow_tail_patched", False):
        return neo_reader

    # A block starts after all *preceding* samples. Some Neo releases instead
    # add the current block length, shifting each transition in packet size.
    blocks = getattr(neo_reader, "_data_blocks", {}).get(5, {})
    for channel, blk in blocks.items():
        if not len(blk):
            continue
        sizes = np.asarray(blk["size"], dtype=np.int64)
        if np.any(sizes <= 0) or np.any(sizes % 2) or np.any(blk["pos"] < 0) or np.any(
            blk["pos"] + sizes > neo_reader._memmap.size
        ):
            raise ValueError(f"Invalid or truncated PLX signal block on channel {channel}")
        blk["cumsum"][0] = 0
        np.cumsum(sizes[:-1] // 2, dtype=np.int64, out=blk["cumsum"][1:])

    def _stream_start(self_nr: Any, block_index: int, seg_index: int, stream_index: int) -> float:
        sid = self_nr.header["signal_streams"][stream_index]["id"]
        ticks = {
            int(blocks[int(ch["id"])]["timestamp"][0])
            for ch in self_nr.header["signal_channels"] if ch["stream_id"] == sid
        }
        if len(ticks) != 1:
            raise ValueError(f"PLX stream {sid} has inconsistent channel start times: {sorted(ticks)}")
        clock = float(getattr(self_nr, "_global_ssampling_rate", getattr(self_nr, "_global_sampling_rate", 0)))
        if not np.isfinite(clock) or clock <= 0:
            raise ValueError("Missing PLX timestamp frequency")
        return ticks.pop() / clock

    neo_reader._get_signal_t_start = types.MethodType(_stream_start, neo_reader)

    def _safe_get_analogsignal_chunk(
        self_nr: Any,
        block_index: int,
        seg_index: int,
        i_start: int | None,
        i_stop: int | None,
        stream_index: int,
        channel_indexes: Any,
    ) -> np.ndarray:
        signal_channels = self_nr.header["signal_channels"]
        signal_streams = self_nr.header["signal_streams"]
        stream_id = signal_streams[stream_index]["id"]

        start_i = 0 if i_start is None else int(i_start)
        stop_i = int(self_nr._stream_id_samples[stream_id]) if i_stop is None else int(i_stop)

        stream_length = int(self_nr._stream_id_samples[stream_id])
        if not 0 <= start_i <= stop_i <= stream_length:
            raise ValueError(f"Invalid PLX frame range [{start_i}, {stop_i}) for {stream_length} frames")
        mask = signal_channels["stream_id"] == stream_id
        sel_chs = signal_channels[mask]
        if channel_indexes is not None:
            sel_chs = sel_chs[channel_indexes]
        channel_ids = sel_chs["id"]

        n_need = max(0, stop_i - start_i)
        raw_signals = np.zeros((n_need, channel_ids.size), dtype="int16")
        if n_need == 0:
            return raw_signals

        blocks_type5 = self_nr._data_blocks[5]
        for c, channel_id in enumerate(channel_ids):
            chan_int = int(channel_id)
            data_blocks = blocks_type5.get(np.int32(chan_int))
            if data_blocks is None:
                data_blocks = blocks_type5.get(chan_int)
            if data_blocks is None or len(data_blocks) == 0:
                raise ValueError(f"Missing PLX data for channel {chan_int}")
            last = data_blocks[-1]
            actual = int(last["cumsum"]) + int(last["size"]) // 2
            if stream_length - actual not in (0, 1):
                raise ValueError(f"PLX channel {chan_int} has {actual} frames, expected {stream_length}")
            offsets = data_blocks["cumsum"]
            first = max(0, int(np.searchsorted(offsets, start_i, side="right")) - 1)
            end = int(np.searchsorted(offsets, stop_i, side="left"))
            written = 0
            for block in data_blocks[first:end]:
                origin = int(block["cumsum"])
                left = max(start_i - origin, 0)
                right = min(stop_i - origin, int(block["size"]) // 2)
                if right <= left:
                    continue
                pos = int(block["pos"])
                data = self_nr._memmap[pos + 2 * left : pos + 2 * right].view("<i2")
                raw_signals[written : written + len(data), c] = data
                written += len(data)
            if written == n_need - 1 and actual == stream_length - 1 and stop_i == stream_length:
                # The request may contain only the final frame of the shorter contact.
                pos = int(last["pos"]) + int(last["size"])
                raw_signals[-1, c] = self_nr._memmap[pos - 2 : pos].view("<i2")[0]
            elif written != n_need:
                raise ValueError(f"Short PLX read on channel {chan_int}: {written} of {n_need} frames")
        return raw_signals

    neo_reader._get_analogsignal_chunk = types.MethodType(_safe_get_analogsignal_chunk, neo_reader)
    neo_reader._ephysflow_tail_patched = True
    return neo_reader


def _get_cached_plexon_rawio(p: Path) -> Any:
    """Parse a Plexon `.plx` header at most once per process for a given `(path, size, mtime_ns, ctime_ns)`."""
    import neo.rawio

    resolved = p.expanduser().resolve()
    st = resolved.stat()
    cache_key = (str(resolved), int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))
    with _PLEXON_CACHE_LOCK:
        cached = _PLEXON_RAWIO_CACHE.get(cache_key)
        if cached is not None:
            _PLEXON_RAWIO_CACHE.move_to_end(cache_key)
            return cached

    sig = inspect.signature(neo.rawio.PlexonRawIO.__init__).parameters
    init_kw: dict[str, Any] = {"filename": str(resolved)}
    if "progress_bar" in sig:
        init_kw["progress_bar"] = False
    reader = neo.rawio.PlexonRawIO(**init_kw)
    reader.parse_header()
    _patch_plexon_rawio_tail_slice(reader)

    with _PLEXON_CACHE_LOCK:
        _PLEXON_RAWIO_CACHE[cache_key] = reader
        _PLEXON_RAWIO_CACHE.move_to_end(cache_key)
        while len(_PLEXON_RAWIO_CACHE) > _PLEXON_CACHE_MAX:
            _PLEXON_RAWIO_CACHE.popitem(last=False)
    return reader


@contextlib.contextmanager
def _use_cached_plexon_rawio(p: Path, cached_reader: Any) -> Iterator[None]:
    """Inject a pre-parsed `PlexonRawIO` into `PlexonRecordingExtractor` without changing extractor class."""
    resolved_s = str(p.expanduser().resolve())
    ext_cls = None
    try:
        from spikeinterface.extractors import extractor_classes as _se_classes

        ext_cls = getattr(_se_classes, "PlexonRecordingExtractor", None)
    except ImportError:
        import spikeinterface.extractors as se

        ext_cls = getattr(se, "PlexonRecordingExtractor", None)
    if ext_cls is None or not hasattr(ext_cls, "get_neo_io_reader"):
        yield
        return

    with _PLEXON_PATCH_LOCK:
        orig_fn = ext_cls.get_neo_io_reader

        @classmethod  # type: ignore[misc]
        def _cached_get_neo_io_reader(cls: Any, rawio_class: Any, **neo_kwargs: Any) -> Any:
            fn = neo_kwargs.get("filename")
            if str(rawio_class) == "PlexonRawIO" and fn is not None:
                try:
                    if str(Path(fn).expanduser().resolve()) == resolved_s:
                        return cached_reader
                except Exception:
                    pass
            return orig_fn(rawio_class, **neo_kwargs)

        ext_cls.get_neo_io_reader = _cached_get_neo_io_reader
        try:
            yield
        finally:
            ext_cls.get_neo_io_reader = orig_fn


def _select_default_plexon_stream_id(
    stream_ids: Sequence[str],
    stream_names: Sequence[str],
    *,
    stream_domain: str,
    file_name: str,
    allow_wbc_fallback_for_lfp: bool = True,
) -> str:
    """Auto-disambiguate multi-stream Plexon `.plx`/`.pl2` files (`WB` for WBC, `FP` for LFP, skipping `SPKC`)."""
    sids = [str(s) for s in stream_ids]
    snames = [str(s) for s in stream_names]
    if not sids:
        raise ValueError(f"{file_name}: Plexon file contains no continuous signal streams.")
    if len(sids) == 1:
        return sids[0]

    dom_up = str(stream_domain or "WBC").strip().upper()

    def _is_lfp(sid: str, sname: str) -> bool:
        sl = sid.strip().lower()
        nl = sname.strip().lower()
        return sl in {"fp", "fpl", "lfp", "lf"} or ("low pass" in nl) or ("lfp" in nl)

    def _is_spkc(sid: str, sname: str) -> bool:
        sl = sid.strip().lower()
        nl = sname.strip().lower()
        return sl in {"spkc", "sp"} or ("spkc" in nl) or ("high pass" in nl)

    def _is_wb(sid: str, sname: str) -> bool:
        if _is_spkc(sid, sname) or _is_lfp(sid, sname):
            return False
        sl = sid.strip().lower()
        nl = sname.strip().lower()
        return sl in {"wb", "wbc", "wideband"} or ("wideband" in nl)

    lfp_cands = [sid for sid, sn in zip(sids, snames) if _is_lfp(sid, sn)]
    wb_cands = [sid for sid, sn in zip(sids, snames) if _is_wb(sid, sn)]
    spkc_cands = [sid for sid, sn in zip(sids, snames) if _is_spkc(sid, sn)]

    if dom_up == "LFP":
        if len(lfp_cands) == 1:
            return lfp_cands[0]
        if len(lfp_cands) > 1:
            raise ValueError(
                f"{file_name}: multiple Plexon LFP streams found ({lfp_cands}); specify explicit lfp_stream_id."
            )
        if allow_wbc_fallback_for_lfp and len(wb_cands) == 1:
            return wb_cands[0]
        raise ValueError(
            f"{file_name}: multi-stream Plexon file ({sids}) has no unambiguous LFP stream; specify explicit lfp_stream_id."
        )

    if len(wb_cands) == 1:
        return wb_cands[0]
    if len(wb_cands) > 1:
        raise ValueError(
            f"{file_name}: multiple Plexon wideband streams found ({wb_cands}); specify explicit wbc_stream_id."
        )
    if spkc_cands:
        raise ValueError(
            f"{file_name}: multi-stream Plexon file ({sids}) lacks a wideband ('WB') stream and only exposes "
            f"hardware high-passed stream(s) {spkc_cands} (which distort spike waveform morphology). "
            "Specify explicit wbc_stream_id (e.g. 'SPKC') if intentionally using hardware-filtered traces."
        )
    raise ValueError(
        f"{file_name}: ambiguous multi-stream Plexon file ({sids}); specify explicit wbc_stream_id."
    )


def _fix_plexon_plx_mv_gain_to_uv(rec: Any) -> Any:
    """Correct Neo PlexonRawIO `.plx` channels whose `units == ''` causes SpikeInterface to store `mV/bit` as `gain_to_uV`."""
    prop_keys = set(rec.get_property_keys()) if hasattr(rec, "get_property_keys") else set()
    if "physical_unit" not in prop_keys:
        return rec
    phys_u = rec.get_property("physical_unit")
    cur_g = rec.get_channel_gains() if hasattr(rec, "get_channel_gains") else None
    if phys_u is None or cur_g is None or len(phys_u) != len(cur_g):
        return rec
    empty_u = np.array([str(u).strip() == "" for u in phys_u], dtype=bool)
    if not bool(np.any(empty_u)):
        return rec
    new_g = np.asarray(cur_g, dtype=np.float64).copy()
    new_g[empty_u] *= 1000.0
    cur_o = rec.get_channel_offsets() if hasattr(rec, "get_channel_offsets") else None
    new_o = np.asarray(cur_o, dtype=np.float64).copy() if cur_o is not None else np.zeros_like(new_g)
    new_o[empty_u] *= 1000.0
    rec.set_channel_gains(new_g)
    rec.set_channel_offsets(new_o)
    new_phys = np.array([("uV" if is_e else str(u)) for u, is_e in zip(phys_u, empty_u)], dtype=object)
    rec.set_property("physical_unit", new_phys)
    return rec


def inspect_plexon_streams_and_events(file_path: str | Path) -> dict[str, Any]:
    """Return auto-resolved `(wbc_stream_id, lfp_stream_id)` and non-empty `.plx` event timestamps."""
    import spikeinterface.extractors as se

    p = Path(file_path).expanduser().resolve()
    out: dict[str, Any] = {"wbc_stream_id": "", "lfp_stream_id": "", "events": []}
    if p.suffix.lower() == ".pl2":
        stream_names, stream_ids = se.get_neo_streams("plexon2", str(p))
        try:
            out["wbc_stream_id"] = _select_default_plexon_stream_id(
                stream_ids, stream_names, stream_domain="WBC", file_name=p.name
            )
        except ValueError:
            pass
        try:
            lfp_sid = _select_default_plexon_stream_id(
                stream_ids,
                stream_names,
                stream_domain="LFP",
                file_name=p.name,
                allow_wbc_fallback_for_lfp=False,
            )
            if lfp_sid and lfp_sid != out["wbc_stream_id"]:
                out["lfp_stream_id"] = lfp_sid
        except ValueError:
            pass
        return out

    if p.suffix.lower() != ".plx":
        return out

    nr = _get_cached_plexon_rawio(p)
    sig_streams = nr.header.get("signal_streams", [])
    stream_ids = [str(s["id"]) for s in sig_streams]
    stream_names = [str(s["name"]) for s in sig_streams]
    try:
        out["wbc_stream_id"] = _select_default_plexon_stream_id(
            stream_ids, stream_names, stream_domain="WBC", file_name=p.name
        )
    except ValueError:
        pass
    try:
        lfp_sid = _select_default_plexon_stream_id(
            stream_ids,
            stream_names,
            stream_domain="LFP",
            file_name=p.name,
            allow_wbc_fallback_for_lfp=False,
        )
        if lfp_sid and lfp_sid != out["wbc_stream_id"]:
            out["lfp_stream_id"] = lfp_sid
    except ValueError:
        pass

    ev_chs = nr.header.get("event_channels", [])
    ev_list: list[dict[str, Any]] = []
    for ev_idx, ev_ch in enumerate(ev_chs):
        ev_name = str(ev_ch["name"]).strip()
        ev_cid = str(ev_ch["id"]).strip()
        if ev_cid in {"258", "259"} or ev_name.lower() in {"start", "stop"}:
            continue
        try:
            ts_raw, _, _ = nr.get_event_timestamps(block_index=0, seg_index=0, event_channel_index=ev_idx)
            if ts_raw is None or len(ts_raw) == 0:
                continue
            ts_sec = nr.rescale_event_timestamp(ts_raw, dtype="float64")
        except Exception as exc:
            raise ValueError(f"{p.name}: failed reading event channel {ev_name}") from exc
        for t_v in np.asarray(ts_sec, dtype=np.float64).tolist():
            if np.isfinite(t_v) and t_v >= 0.0:
                ev_list.append({"event_name": ev_name or f"EVT_{ev_cid}", "event_time_s": float(t_v)})
    ev_list.sort(key=lambda item: (item["event_time_s"], item["event_name"]))
    out["events"] = ev_list
    return out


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
    if name_l.endswith((".ap.bin", ".lf.bin", ".nidq.bin", ".obx.bin")) and path.with_suffix(".meta").is_file():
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
        if (path / "structure.oebin").is_file() or any(path.glob("*.continuous")):
            return "openephys"
        if any(path.glob("*.meta")) and any(path.glob("*.bin")):
            return "spikeglx"
        if any(path.glob("*imec*/*.meta")) and any(path.glob("*imec*/*.bin")):
            return "spikeglx"
        if any(path.glob("*obx*/*.meta")) and any(path.glob("*obx*/*.bin")):
            return "spikeglx"
        if any(path.glob("*.ncs")):
            return "neuralynx"
        if any(path.glob("*.rhd")) or any(path.glob("*.rhs")):
            return "intan"
        return "openephys"
    return "spikeinterface"


def _parse_channel_ids(raw: Any, n_channels: int, prefix: str) -> list[str]:
    if raw is None or type(raw).__name__ in {"NAType", "NaTType"}:
        return [f"{prefix}{i + 1:02d}" for i in range(n_channels)]
    if isinstance(raw, (list, tuple)):
        ids = [
            str(tok).strip()
            for tok in raw
            if tok is not None
            and type(tok).__name__ not in {"NAType", "NaTType"}
            and not (isinstance(tok, (float, np.floating)) and np.isnan(float(tok)))
            and str(tok).strip()
        ]
        if not ids:
            return [f"{prefix}{i + 1:02d}" for i in range(n_channels)]
        if len(ids) != n_channels:
            raise ValueError(f"channel_ids length ({len(ids)}) does not match n_channels ({n_channels})")
        return ids
    if (isinstance(raw, (float, np.floating)) and np.isnan(float(raw))) or not str(raw).strip():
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
        ch_ids = _parse_channel_ids(channel_ids, n_ch, prefix)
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
        ch_ids = _parse_channel_ids(channel_ids, n_ch_int, prefix)
        rec = se.read_binary(
            file_paths=str(p),
            sampling_frequency=float(sampling_rate_hz),
            dtype=str(dtype),
            num_channels=n_ch_int,
            channel_ids=ch_ids,
        )
    elif fmt == "plexon":
        sid_str = _meta_stream_id_str(stream_id)
        sname_str = _meta_id_str(stream_name)
        kwargs: dict[str, Any] = {}
        if sid_str is not None:
            kwargs["stream_id"] = sid_str
        elif sname_str is not None:
            kwargs["stream_name"] = sname_str
        if p.suffix.lower() == ".pl2":
            if "stream_id" not in kwargs and "stream_name" not in kwargs:
                sn_pl2, si_pl2 = se.get_neo_streams("plexon2", str(p))
                if len(si_pl2) > 1:
                    kwargs["stream_id"] = _select_default_plexon_stream_id(
                        si_pl2, sn_pl2, stream_domain=stream_domain, file_name=p.name
                    )
            rec = se.read_plexon2(str(p), **kwargs)
        else:
            cached_nr = _get_cached_plexon_rawio(p)
            if "stream_id" not in kwargs and "stream_name" not in kwargs:
                sig_streams = cached_nr.header.get("signal_streams", [])
                si_plx = [str(s["id"]) for s in sig_streams]
                sn_plx = [str(s["name"]) for s in sig_streams]
                if len(si_plx) > 1:
                    kwargs["stream_id"] = _select_default_plexon_stream_id(
                        si_plx, sn_plx, stream_domain=stream_domain, file_name=p.name
                    )
            with _use_cached_plexon_rawio(p, cached_nr):
                rec = se.read_plexon(str(p), **kwargs)
            _, nr_live = _unwrap_neo_reader(rec)
            _patch_plexon_rawio_tail_slice(nr_live)
            if gain_to_uV is None:
                _fix_plexon_plx_mv_gain_to_uv(rec)
    elif fmt == "nwb":
        reader_nwb = getattr(se, "read_nwb_recording", None) or getattr(se, "read_nwb", None)
        if reader_nwb is None:
            raise ValueError("Installed SpikeInterface version lacks NWB recording reader (`read_nwb_recording`).")
        sid_str = _meta_stream_id_str(stream_id)
        sname_str = _meta_id_str(stream_name)
        kwargs = {}
        series_sel = sname_str if sname_str is not None else (sid_str if sid_str is not None else "")
        if series_sel:
            try:
                sig_params = inspect.signature(reader_nwb).parameters
            except (TypeError, ValueError):
                sig_params = {}
            if "electrical_series_path" in sig_params:
                kwargs["electrical_series_path"] = series_sel
            else:
                kwargs["electrical_series_name"] = series_sel
        rec = reader_nwb(str(p), **kwargs)
    elif fmt == "spikeglx":
        sglx_folder = p.parent if p.is_file() else p
        sid_str = _meta_stream_id_str(stream_id)
        sname_str = _meta_id_str(stream_name)
        kwargs = {}
        if sid_str is not None:
            kwargs["stream_id"] = sid_str
        elif sname_str is not None:
            kwargs["stream_name"] = sname_str
        else:
            stream_names, stream_ids = se.get_neo_streams("spikeglx", str(sglx_folder))
            if p.is_file():
                pl = p.name.lower()
                if pl.endswith(".lf.bin"):
                    want_suf = ".lf"
                elif pl.endswith(".nidq.bin"):
                    want_suf = ".nidq"
                elif pl.endswith(".obx.bin"):
                    want_suf = ".obx"
                else:
                    want_suf = ".ap"
                # Preserve explicit probe token (e.g. 'imec1.ap', 'obx0.obx') so multi-probe folders never pick wrong probe!
                m_probe = re.search(r"(?:^|[._-])((?:imec|obx)\d+)\.(ap|lf|obx)\.bin$", pl)
                exact_tok = f"{m_probe.group(1)}.{m_probe.group(2)}" if m_probe else None
                matched_exact = (
                    [
                        sid
                        for sid in stream_ids
                        if str(sid).lower() == exact_tok or str(sid).lower().endswith(f".{exact_tok}") or str(sid).lower().endswith(exact_tok)
                    ]
                    if exact_tok
                    else []
                )
                if matched_exact:
                    kwargs["stream_id"] = matched_exact[0]
                else:
                    matched_suf = [
                        sid for sid in stream_ids if str(sid).lower().endswith(want_suf)
                    ] or [
                        sid for sid, sn in zip(stream_ids, stream_names) if want_suf.lstrip(".") in str(sn).lower()
                    ]
                    if len(matched_suf) == 1:
                        kwargs["stream_id"] = matched_suf[0]
                    elif len(matched_suf) > 1:
                        raise ValueError(
                            f"{p.name}: ambiguous SpikeGLX multi-probe folder ({matched_suf}); "
                            "specify explicit stream_id (e.g. 'imec1.ap') or point to a probe-qualified filename."
                        )
            elif len(stream_ids) > 1:
                dom_up = stream_domain.upper()
                if dom_up == "LFP":
                    lf_streams = [sid for sid in stream_ids if str(sid).lower().endswith(".lf")]
                    if len(lf_streams) == 1:
                        kwargs["stream_id"] = lf_streams[0]
                    elif len(lf_streams) > 1:
                        raise ValueError(
                            f"{p.name}: multi-probe SpikeGLX directory has multiple LFP streams ({list(lf_streams)}); "
                            "specify explicit lfp_stream_id or point lfp_file_path to the desired *.imecX.lf.bin file."
                        )
                    else:
                        ap_streams = [sid for sid in stream_ids if str(sid).lower().endswith(".ap")]
                        if len(ap_streams) == 1:
                            kwargs["stream_id"] = ap_streams[0]
                        else:
                            raise ValueError(
                                f"{p.name}: SpikeGLX directory has multiple streams ({list(stream_ids)}) and no unique .lf stream; "
                                "specify explicit lfp_stream_id."
                            )
                else:
                    ap_streams = [sid for sid in stream_ids if str(sid).lower().endswith(".ap")]
                    if len(ap_streams) == 1 and dom_up == "WBC":
                        kwargs["stream_id"] = ap_streams[0]
                    elif len(ap_streams) > 1:
                        raise ValueError(
                            f"{p.name}: multi-probe SpikeGLX directory has multiple streams ({list(stream_ids)}); "
                            "specify explicit stream_id or point file_path to the desired *.imecX.ap.bin file."
                        )
        rec = se.read_spikeglx(str(sglx_folder), **kwargs)
    elif fmt == "neuralynx":
        nlx_target = p.parent if p.is_file() else p
        sid_str = _meta_stream_id_str(stream_id)
        sname_str = _meta_id_str(stream_name)
        kwargs = {}
        if sid_str is not None:
            kwargs["stream_id"] = sid_str
        elif sname_str is not None:
            kwargs["stream_name"] = sname_str
        rec = se.read_neuralynx(str(nlx_target), **kwargs)
        if p.is_file() and sid_str is None and sname_str is None:
            raw_cids_nlx = list(rec.get_channel_ids())
            if len(raw_cids_nlx) > 1:
                stem_low = p.stem.lower()
                exact_ch = [c for c in raw_cids_nlx if str(c).lower() == stem_low]
                if not exact_ch and hasattr(rec, "get_property"):
                    try:
                        ch_names_nlx = rec.get_property("channel_name")
                    except Exception:
                        ch_names_nlx = None
                    if ch_names_nlx is not None and len(ch_names_nlx) == len(raw_cids_nlx):
                        exact_ch = [
                            cid_raw
                            for cid_raw, cname in zip(raw_cids_nlx, ch_names_nlx)
                            if str(cname).strip().lower() == stem_low
                        ]
                if exact_ch:
                    rec = rec.select_channels(exact_ch)
    elif fmt == "intan":
        intan_target = p
        if p.is_dir():
            hdrs = sorted([*p.glob("*.rhd"), *p.glob("*.rhs")])
            if len(hdrs) == 1:
                intan_target = hdrs[0]
            elif len(hdrs) > 1:
                raise ValueError(
                    f"{p.name}: Intan folder contains multiple header files ({[h.name for h in hdrs[:5]]}); "
                    "point file_path to the specific .rhd/.rhs file."
                )
            else:
                raise ValueError(f"{p.name}: Intan folder contains no .rhd/.rhs header file.")
        sid_str = _meta_stream_id_str(stream_id)
        sname_str = _meta_id_str(stream_name)
        kwargs = {}
        if sid_str is not None:
            kwargs["stream_id"] = sid_str
        elif sname_str is not None:
            kwargs["stream_name"] = sname_str
        rec = se.read_intan(str(intan_target), **kwargs)
    else:
        if fmt == "spikeinterface":
            raise ValueError(
                f"{p.name}: unrecognized or unsupported recording format (extension {p.suffix!r}). "
                "Pass an explicit file_format supported by SpikeInterface or convert to a supported format."
            )
        reader_fn = getattr(se, f"read_{fmt}", None)
        if reader_fn is None:
            raise ValueError(f"Unsupported SpikeInterface reader format: {fmt!r}")
        sid_str = _meta_stream_id_str(stream_id)
        sname_str = _meta_id_str(stream_name)
        kwargs = {}
        if sid_str is not None:
            kwargs["stream_id"] = sid_str
        elif sname_str is not None:
            kwargs["stream_name"] = sname_str
        rec = reader_fn(str(p), **kwargs)

    if gain_to_uV is not None:
        g_val = float(gain_to_uV)
        if not np.isfinite(g_val) or g_val <= 0.0:
            raise ValueError(f"gain_to_uV must be finite and strictly positive; got {gain_to_uV!r}")
        rec.set_channel_gains(g_val)
        if not hasattr(rec, "get_channel_offsets") or rec.get_channel_offsets() is None:
            rec.set_channel_offsets(0.0)
    if fmt == "openephys":
        _calibrate_openephys_sync_sampling_rate(rec, p)
    _validate_recording_timeline(rec, p, fmt)
    raw_cids = list(rec.get_channel_ids())
    if raw_cids and any(not isinstance(c, str) for c in raw_cids) and hasattr(rec, "rename_channels"):
        rec = rec.rename_channels([str(c) for c in raw_cids])
    return rec


def _unwrap_neo_reader(rec: Any) -> tuple[Any, Any]:
    """Walk SpikeInterface preprocessor parent chain to locate underlying `(base_rec, neo_reader)`."""
    cur = rec
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        nr = getattr(cur, "neo_reader", None)
        if nr is not None:
            return cur, nr
        nxt = getattr(cur, "_parent", None)
        if nxt is None:
            nxt = getattr(cur, "parent_recording", None)
        cur = nxt
    return rec, None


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
        _, neo_reader = _unwrap_neo_reader(rec)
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
                # A non-zero first tick is an origin, not a discontinuity.
                # _stream_start checks that contacts share this origin.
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
    base_rec_oe, neo_reader_oe = _unwrap_neo_reader(rec)
    if str(fmt).lower() == "openephys" or (
        neo_reader_oe is not None and "openephys" in type(neo_reader_oe).__name__.lower()
    ):
        _validate_openephys_single_segment_timestamps(base_rec_oe, neo_reader_oe, path, sf)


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


def _resolve_neo_active_stream_tokens(rec: Any, neo_reader: Any) -> tuple[set[str], set[str], int | None, int]:
    """Resolve active Neo stream's `(names, ids, stream_index, n_header_streams)` cleanly across multi-probe readers."""
    names: set[str] = set()
    ids: set[str] = set()
    raw_sname = getattr(rec, "stream_name", None)
    raw_sid = getattr(rec, "stream_id", None)
    raw_sidx = getattr(rec, "stream_index", None)
    if raw_sname is not None and str(raw_sname).strip():
        names.add(str(raw_sname).strip())
    if raw_sid is not None and str(raw_sid).strip():
        ids.add(str(raw_sid).strip())

    resolved_idx: int | None = None
    if raw_sidx is not None:
        try:
            idx_v = int(raw_sidx)
            if idx_v >= 0:
                resolved_idx = idx_v
        except (TypeError, ValueError):
            resolved_idx = None

    n_hdr = 0
    hdr = getattr(neo_reader, "header", None)
    sig_hdr = hdr.get("signal_streams") if isinstance(hdr, dict) else None
    if sig_hdr is not None and len(sig_hdr) > 0:
        n_hdr = int(len(sig_hdr))
        matched_row = None
        if resolved_idx is not None and 0 <= resolved_idx < n_hdr:
            matched_row = sig_hdr[resolved_idx]
        else:
            for pos_i, entry in enumerate(sig_hdr):
                try:
                    e_id = str(entry["id"]).strip()
                    e_nm = str(entry["name"]).strip()
                except Exception:
                    continue
                if (raw_sid is not None and str(raw_sid).strip() == e_id) or (
                    raw_sname is not None and str(raw_sname).strip() == e_nm
                ):
                    matched_row = entry
                    resolved_idx = pos_i
                    break
            if matched_row is None and raw_sid is not None:
                sid_s = str(raw_sid).strip()
                if sid_s.isdigit() and 0 <= int(sid_s) < n_hdr:
                    resolved_idx = int(sid_s)
                    matched_row = sig_hdr[resolved_idx]
        if matched_row is not None:
            try:
                m_nm = str(matched_row["name"]).strip()
                if m_nm:
                    names.add(m_nm)
            except Exception:
                pass
            try:
                m_id = str(matched_row["id"]).strip()
                if m_id:
                    ids.add(m_id)
            except Exception:
                pass
    elif resolved_idx is None and raw_sid is not None:
        sid_s = str(raw_sid).strip()
        if sid_s.isdigit():
            resolved_idx = int(sid_s)
    return names, ids, resolved_idx, n_hdr


def _match_openephys_stream_dirs(rec: Any, neo_reader: Any) -> list[Path]:
    """Match the active Open Ephys Binary stream directory cleanly even when AP + LFP or multi-probe streams coexist."""
    sig_streams = getattr(neo_reader, "_sig_streams", None)
    if not isinstance(sig_streams, dict) or not sig_streams:
        return []
    block_idx = int(getattr(rec, "block_index", 0) or 0)
    seg_map = (sig_streams.get(block_idx) or {}).get(0) or {}
    if not seg_map:
        return []

    target_names, target_ids, resolved_idx, n_hdr = _resolve_neo_active_stream_tokens(rec, neo_reader)
    try:
        n_frames = int(rec.get_num_frames(segment_index=0))
    except Exception:
        n_frames = -1
    try:
        sf_rec = float(rec.get_sampling_frequency())
    except Exception:
        sf_rec = float("nan")

    matched_dirs: list[Path] = []
    for s_idx, info in seg_map.items():
        if not isinstance(info, dict):
            continue
        s_name = info.get("stream_name")
        raw_fn = info.get("raw_filename")
        if not raw_fn:
            continue
        s_name_s = str(s_name).strip() if s_name is not None else ""
        s_idx_s = str(s_idx).strip()
        if (
            (target_names and (s_name_s in target_names or s_idx_s in target_names))
            or (target_ids and (s_idx_s in target_ids or s_name_s in target_ids))
            or len(seg_map) == 1
        ):
            matched_dirs.append(Path(str(raw_fn)).parent)

    if not matched_dirs and resolved_idx is not None:
        seg_vals = list(seg_map.values())
        if 0 <= resolved_idx < len(seg_vals) and (n_hdr == 0 or len(seg_vals) == n_hdr):
            cand_info = seg_vals[resolved_idx]
            if isinstance(cand_info, dict) and cand_info.get("raw_filename"):
                matched_dirs.append(Path(str(cand_info["raw_filename"])).parent)

    if not matched_dirs:
        stream_folders_attr = getattr(rec, "_stream_folders", None)
        if isinstance(stream_folders_attr, (list, tuple)):
            for sf_p in stream_folders_attr:
                cand_sf = Path(str(sf_p))
                if cand_sf.is_dir():
                    matched_dirs.append(cand_sf)
    if not matched_dirs:
        # NeoBaseRecordingExtractor often exposes integer stream_id="0" while seg_map keys are stream names:
        # disambiguate strictly by matching frame length & sampling rate so LFP is never checked against AP!
        for info in seg_map.values():
            if not isinstance(info, dict) or not info.get("raw_filename"):
                continue
            cdir = Path(str(info["raw_filename"])).parent
            info_sf = info.get("sample_rate") if info.get("sample_rate") is not None else info.get("sampling_rate")
            if info_sf is not None and np.isfinite(sf_rec) and abs(float(info_sf) - sf_rec) > max(1.0, 0.01 * sf_rec):
                continue
            if n_frames > 0:
                len_ok = True
                for probe_fn in ("sample_numbers.npy", "timestamps.npy", "synchronized_timestamps.npy"):
                    fp = cdir / probe_fn
                    if fp.is_file():
                        arr = np.load(fp, mmap_mode="r")
                        if arr.ndim == 1 and int(arr.shape[0]) != n_frames:
                            len_ok = False
                        break
                if not len_ok:
                    continue
            matched_dirs.append(cdir)
    if not matched_dirs and len(seg_map) == 1:
        only_info = next(iter(seg_map.values()))
        if isinstance(only_info, dict) and only_info.get("raw_filename"):
            matched_dirs.append(Path(str(only_info["raw_filename"])).parent)
    return matched_dirs


def _calibrate_openephys_sync_sampling_rate(rec: Any, path: Path) -> None:
    """Calibrate nominal Open Ephys sampling rate to linear <=100 ppm hardware-sync quartz clock when gap-free."""
    base_rec, neo_reader = _unwrap_neo_reader(rec)
    if neo_reader is None:
        return
    try:
        if int(rec.get_num_segments()) != 1:
            return
        n_frames = int(rec.get_num_frames(segment_index=0))
        sf_nom = float(rec.get_sampling_frequency())
    except Exception:
        return
    if n_frames < 2 or not (np.isfinite(sf_nom) and sf_nom > 0.0):
        return
    for cdir in _match_openephys_stream_dirs(base_rec, neo_reader):
        for fname in ("synchronized_timestamps.npy", "timestamps.npy"):
            fp = cdir / fname
            if not fp.is_file():
                continue
            arr = np.load(fp, mmap_mode="r")
            if arr.ndim != 1 or int(arr.shape[0]) != n_frames or np.issubdtype(arr.dtype, np.integer):
                continue
            t0 = float(arr[0])
            t1 = float(arr[n_frames - 1])
            if not (np.isfinite(t0) and np.isfinite(t1) and t1 > t0):
                continue
            dt_emp = (t1 - t0) / float(n_frames - 1)
            sf_emp = 1.0 / dt_emp
            rel_ppm = abs(sf_emp - sf_nom) / sf_nom
            if 0.0 < rel_ppm <= 1.0e-4:
                # Verify strict linearity (zero gaps, zero non-linear mid-recording drift) at calibrated rate
                try:
                    _check_1d_timestamp_array_continuity(
                        arr,
                        sf=sf_emp,
                        expected_frames=n_frames,
                        label=fname,
                        path=path,
                    )
                except ValueError:
                    return
                cur_layer = rec
                seen_l: set[int] = set()
                while cur_layer is not None and id(cur_layer) not in seen_l:
                    seen_l.add(id(cur_layer))
                    if hasattr(cur_layer, "_sampling_frequency"):
                        cur_layer._sampling_frequency = float(sf_emp)
                    for seg_obj in getattr(cur_layer, "_recording_segments", ()) or ():
                        if hasattr(seg_obj, "sampling_frequency"):
                            seg_obj.sampling_frequency = float(sf_emp)
                    cur_layer = getattr(cur_layer, "_parent", None) or getattr(cur_layer, "parent_recording", None)
                return
            # First valid floating-point clock (synchronized_timestamps.npy if present) is authoritative;
            # never fall through to unsynchronized timestamps.npy when rel_ppm == 0.0 or > 100 ppm!
            return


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
    matched_dirs = _match_openephys_stream_dirs(rec, neo_reader)
    if not matched_dirs:
        return

    n_frames = int(rec.get_num_frames(segment_index=0))
    checked_dirs: set[Path] = set()
    for cdir in matched_dirs:
        cdir_res = cdir.resolve()
        if cdir_res in checked_dirs or not cdir_res.is_dir():
            continue
        checked_dirs.add(cdir_res)
        # Always validate integer sample ticks (`sample_numbers.npy` or legacy integer `timestamps.npy`),
        # and among float timestamp arrays validate ONLY the authoritative active clock
        # (`synchronized_timestamps.npy` when present and floating-point, else `timestamps.npy`) against `sf`!
        fp_sn = cdir_res / "sample_numbers.npy"
        if fp_sn.is_file():
            _check_1d_timestamp_array_continuity(
                np.load(fp_sn, mmap_mode="r"),
                sf=sf,
                expected_frames=n_frames,
                label="sample_numbers.npy",
                path=path,
            )
        fp_sync = cdir_res / "synchronized_timestamps.npy"
        fp_ts = cdir_res / "timestamps.npy"
        has_float_sync = False
        if fp_sync.is_file():
            arr_sync = np.load(fp_sync, mmap_mode="r")
            has_float_sync = not np.issubdtype(arr_sync.dtype, np.integer)
            _check_1d_timestamp_array_continuity(
                arr_sync,
                sf=sf,
                expected_frames=n_frames,
                label="synchronized_timestamps.npy",
                path=path,
            )
        if fp_ts.is_file():
            arr_ts = np.load(fp_ts, mmap_mode="r")
            if np.issubdtype(arr_ts.dtype, np.integer) or not has_float_sync:
                _check_1d_timestamp_array_continuity(
                    arr_ts,
                    sf=sf,
                    expected_frames=n_frames,
                    label="timestamps.npy",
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
    base_rec, neo_reader = _unwrap_neo_reader(rec)
    if neo_reader is not None:
        # 1. Open Ephys binary synchronized_timestamps.npy / float timestamps.npy ALWAYS win over local t_start=0
        for cdir in _match_openephys_stream_dirs(base_rec, neo_reader):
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
        t_names, t_ids, r_idx, n_hdr_t = _resolve_neo_active_stream_tokens(base_rec, neo_reader)
        sig_streams = getattr(neo_reader, "_sig_streams", None)
        if isinstance(sig_streams, dict) and sig_streams:
            block_idx = int(getattr(base_rec, "block_index", 0) or 0)
            seg_map = (sig_streams.get(block_idx) or {}).get(0) or {}
            for s_idx, info in seg_map.items():
                if not isinstance(info, dict):
                    continue
                s_nm_i = str(info.get("stream_name") or "").strip()
                s_idx_i = str(s_idx).strip()
                if (
                    (t_names and (s_nm_i in t_names or s_idx_i in t_names))
                    or (t_ids and (s_idx_i in t_ids or s_nm_i in t_ids))
                    or len(seg_map) == 1
                ):
                    if info.get("t_start") is not None and np.isfinite(float(info["t_start"])):
                        return float(info["t_start"])
            if r_idx is not None:
                seg_vals_t = list(seg_map.values())
                if 0 <= r_idx < len(seg_vals_t) and (n_hdr_t == 0 or len(seg_vals_t) == n_hdr_t):
                    info_pos = seg_vals_t[r_idx]
                    if isinstance(info_pos, dict) and info_pos.get("t_start") is not None and np.isfinite(float(info_pos["t_start"])):
                        return float(info_pos["t_start"])
        if hasattr(neo_reader, "get_signal_t_start"):
            try:
                block_idx = int(getattr(base_rec, "block_index", 0) or 0)
                raw_sidx = getattr(base_rec, "stream_index", None)
                stream_idx = int(r_idx) if r_idx is not None else int(raw_sidx or 0)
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


def _pick_meta(meta: Mapping[str, Any], *keys: str) -> Any:
    """Return first non-missing, non-blank metadata value while preserving integer 0."""
    for k in keys:
        if k not in meta:
            continue
        v = meta.get(k)
        if v is None:
            continue
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(float(v)):
                continue
            return v
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            return v
        try:
            # Handle pandas.NA / NaT without requiring a top-level pandas import
            if v is not v or str(v).strip() in {"", "<NA>", "NaT", "nan", "NaN", "None"}:
                continue
        except Exception:
            continue
        return v
    return None


def _meta_id_str(v: Any) -> str | None:
    if v is None or type(v).__name__ in {"NAType", "NaTType"}:
        return None
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if not np.isfinite(fv):
            return None
        return str(int(fv)) if fv.is_integer() else str(fv)
    s = str(v).strip()
    return s if s else None


def _meta_stream_id_str(v: Any) -> str | None:
    s = _meta_id_str(v)
    if s is None:
        return None
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        return s[:-2]
    return s


def inspect_recording(
    file_path: str | Path,
    *,
    recording_id: str | None = None,
    stream_domain: str = "WBC",
    metadata_row: Mapping[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> StreamInfo:
    """Inspect a recording lazily (zero full-array copy) and return dimensions & cache estimate."""
    raw_fp = Path(file_path).expanduser()
    if not raw_fp.is_absolute() and base_dir is not None:
        p = (Path(base_dir).expanduser().resolve() / raw_fp).resolve()
    else:
        p = raw_fp.resolve()
    meta = dict(metadata_row or {})
    dom = stream_domain.upper()
    pref = "wbc" if dom == "WBC" else "lfp"

    def _resolve_meta_path(raw_v: Any) -> Path | None:
        if raw_v is None:
            return None
        cand = Path(str(raw_v)).expanduser()
        if not cand.is_absolute() and base_dir is not None:
            return (Path(base_dir).expanduser().resolve() / cand).resolve()
        return cand.resolve()

    # Isolate independent LFP files / separate LFP streams from unprefixed WBC metadata columns!
    wbc_ref_raw = _pick_meta(meta, "wbc_file_path", "file_path")
    lfp_ref_raw = _pick_meta(meta, "lfp_file_path")
    wbc_ref_path = _resolve_meta_path(wbc_ref_raw)
    lfp_ref_path = _resolve_meta_path(lfp_ref_raw)
    wbc_rel_same_name = bool(
        base_dir is None
        and lfp_ref_raw is None
        and wbc_ref_raw is not None
        and not Path(str(wbc_ref_raw)).expanduser().is_absolute()
        and Path(str(wbc_ref_raw)).name == p.name
    )
    has_distinct_lfp_file = bool(
        dom == "LFP"
        and (
            (lfp_ref_path is not None and (wbc_ref_path is None or lfp_ref_path != wbc_ref_path))
            or (wbc_ref_path is not None and p != wbc_ref_path and not wbc_rel_same_name)
        )
    )
    has_sep_lfp_stream = bool(
        dom == "LFP"
        and (has_distinct_lfp_file or _pick_meta(meta, "lfp_stream_id", "lfp_stream_name") is not None)
    )
    if has_sep_lfp_stream:
        fmt = _pick_meta(meta, "lfp_file_format") if has_distinct_lfp_file else _pick_meta(meta, "lfp_file_format", "file_format")
        fs = _pick_meta(meta, "lfp_sampling_rate_hz")
        dtype = _pick_meta(meta, "lfp_dtype")
        n_ch = _pick_meta(meta, "lfp_num_channels", "lfp_n_channels")
        ch_ids = _pick_meta(meta, "lfp_channel_ids")
        sid = _pick_meta(meta, "lfp_stream_id")
        sname = _pick_meta(meta, "lfp_stream_name")
        gain = _pick_meta(meta, "lfp_gain_to_uV")
    else:
        fmt = _pick_meta(meta, f"{pref}_file_format", "file_format")
        fs = _pick_meta(meta, f"{pref}_sampling_rate_hz", "sampling_rate_hz", "fs")
        dtype = _pick_meta(meta, f"{pref}_dtype", "dtype")
        n_ch = _pick_meta(meta, f"{pref}_num_channels", f"{pref}_n_channels", "num_channels", "n_channels")
        ch_ids = _pick_meta(meta, f"{pref}_channel_ids", "channel_ids")
        sid = _pick_meta(meta, f"{pref}_stream_id", "stream_id")
        sname = _pick_meta(meta, f"{pref}_stream_name", "stream_name")
        gain = _pick_meta(meta, f"{pref}_gain_to_uV", "gain_to_uV")

    rec = open_stream_recording(
        p,
        stream_domain=dom,
        file_format=_meta_id_str(fmt),
        sampling_rate_hz=float(fs) if fs is not None else None,
        dtype=_meta_id_str(dtype),
        num_channels=int(float(n_ch)) if n_ch is not None else None,
        channel_ids=list(ch_ids) if isinstance(ch_ids, (list, tuple)) else _meta_id_str(ch_ids),
        stream_id=_meta_stream_id_str(sid),
        stream_name=_meta_id_str(sname),
        gain_to_uV=float(gain) if gain is not None else None,
    )
    sf = float(rec.get_sampling_frequency())
    n_frames = int(rec.get_num_frames(segment_index=0))
    ids = tuple(str(c) for c in rec.get_channel_ids())
    est_gib = (len(ids) * n_frames * 4) / (1024.0**3)
    return StreamInfo(
        recording_id=str(recording_id or p.stem),
        file_path=str(p),
        file_format=detect_file_format(p, _meta_id_str(fmt)),
        stream_domain=dom,
        sampling_rate_hz=sf,
        n_channels=len(ids),
        n_frames=n_frames,
        duration_s=n_frames / sf if sf > 0 else 0.0,
        channel_ids=ids,
        estimated_cache_gib=round(est_gib, 4),
    )


def _resolve_native_channel_ids(recording: Any, channel_ids: Sequence[Any] | None) -> list[Any] | None:
    if channel_ids is None:
        return None
    req = list(channel_ids)
    if not req:
        return req
    native_ids = list(recording.get_channel_ids())
    if not native_ids:
        return req
    native_set = set(native_ids)
    if all(c in native_set for c in req):
        return req
    str_to_native = {str(c): c for c in native_ids}
    resolved: list[Any] = []
    missing: list[Any] = []
    for c in req:
        if c in native_set:
            resolved.append(c)
        elif str(c) in str_to_native:
            resolved.append(str_to_native[str(c)])
        else:
            missing.append(c)
    if missing:
        raise ValueError(f"Unknown channel_ids {missing[:8]} not found in recording (available: {native_ids[:8]})")
    return resolved


def get_traces_in_uV(
    recording: Any,
    *,
    segment_index: int = 0,
    start_frame: int | None = None,
    end_frame: int | None = None,
    channel_ids: Sequence[Any] | None = None,
) -> np.ndarray:
    """Version-safe scaled trace reader (`return_in_uV` on SI >=0.103, fallback `return_scaled` / unscaled)."""
    kwargs: dict[str, Any] = {"segment_index": segment_index}
    if start_frame is not None:
        kwargs["start_frame"] = start_frame
    if end_frame is not None:
        kwargs["end_frame"] = end_frame
    native_cids = _resolve_native_channel_ids(recording, channel_ids)
    if native_cids is not None:
        kwargs["channel_ids"] = native_cids
    has_scaleable_fn = getattr(recording, "has_scaleable_traces", None)
    if callable(has_scaleable_fn) and not bool(has_scaleable_fn()):
        return recording.get_traces(**kwargs)
    try:
        return recording.get_traces(return_in_uV=True, **kwargs)
    except TypeError:
        try:
            return recording.get_traces(return_scaled=True, **kwargs)
        except ValueError:
            return recording.get_traces(**kwargs)
    except ValueError as exc:
        msg = str(exc).lower()
        if "gain" in msg or "scale" in msg or "return_in_uv" in msg or "return_scaled" in msg:
            return recording.get_traces(**kwargs)
        raise


def iter_recording_chunks(
    recording: Any,
    *,
    chunk_duration_sec: float = 10.0,
    channel_ids: Sequence[Any] | None = None,
    return_scaled: bool = True,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield `(start_frame, end_frame, traces_float32)` lazily across segment 0."""
    sf = float(recording.get_sampling_frequency())
    n_frames = int(recording.get_num_frames(segment_index=0))
    step = max(1, int(round(float(chunk_duration_sec) * sf)))
    native_cids = _resolve_native_channel_ids(recording, channel_ids)
    for start in range(0, n_frames, step):
        stop = min(n_frames, start + step)
        if return_scaled:
            traces = get_traces_in_uV(
                recording, segment_index=0, start_frame=start, end_frame=stop, channel_ids=native_cids
            )
        else:
            traces = recording.get_traces(
                segment_index=0, start_frame=start, end_frame=stop, channel_ids=native_cids
            )
        yield start, stop, np.asarray(traces, dtype=np.float32)
