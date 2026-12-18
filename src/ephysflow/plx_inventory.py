"""Bounded-memory PLX inventory. Read packet headers, never materialize DSP waveforms."""

from __future__ import annotations

import mmap
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np

from .io import _select_default_plexon_stream_id

_PACKET = struct.Struct("<HHIHHHH")


def scan_plx(path: Path, *, origin_stream: str | None = None, extract_events: bool = True) -> dict[str, Any]:
    """Scan the inventory, or stop at the selected stream's first packet for clock conversion.

    Full waveform reads and discontinuity checks remain in the recording adapter. In
    particular we never use nominal header counts to infer actual signal duration.
    """
    from neo.rawio import plexonrawio as definitions

    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        pos = 0

        def headers(schema: list, n: int) -> np.ndarray:
            nonlocal pos
            dtype = np.dtype(schema).newbyteorder("<")
            end = pos + n * dtype.itemsize
            if n < 0 or end > len(data):
                raise ValueError(f"{path.name}: invalid or truncated PLX header at byte {pos}")
            arr = np.frombuffer(data, dtype=dtype, count=n, offset=pos).copy()
            pos = end
            return arr

        h = headers(definitions.GlobalHeader, 1)[0]
        hz = int(h["ADFrequency"])
        if data[:4] != b"PLEX" or hz <= 0:
            raise ValueError(f"{path.name}: invalid PLX signature or timestamp frequency")
        headers(definitions.DspChannelHeader, int(h["NumDSPChannels"]))
        ev = headers(definitions.EventChannelHeader, int(h["NumEventChannels"]))
        slow = headers(definitions.SlowChannelHeader, int(h["NumSlowChannels"]))
        names = {int(c["Channel"]): c["Name"].decode(errors="replace").strip() for c in ev}
        streams = {int(c["Channel"]): re.split(r"\d", c["Name"].decode(errors="replace"), maxsplit=1)[0] for c in slow}
        rates = {int(c["Channel"]): int(c["ADFreq"]) for c in slow}
        totals: dict[int, int] = {}
        starts: dict[int, int] = {}
        events: list[dict[str, Any]] = []
        while pos < len(data):
            if pos + _PACKET.size > len(data):
                raise ValueError(f"{path.name}: truncated PLX packet header at byte {pos}")
            kind, upper, low, ch, _, count, words = _PACKET.unpack_from(data, pos)
            size = count * words
            stop = pos + _PACKET.size + 2 * size
            if kind not in (1, 4, 5) or stop > len(data):
                raise ValueError(f"{path.name}: invalid or truncated PLX packet at byte {pos}")
            pos = stop
            if kind == 5 and size:
                if ch not in streams:
                    raise ValueError(f"{path.name}: undeclared PLX signal channel {ch}")
                if origin_stream is not None and streams[ch] == origin_stream:
                    return {"origin_s": ((upper << 32) + low) / hz}
                if ch not in totals:
                    starts[ch] = (upper << 32) + low
                totals[ch] = totals.get(ch, 0) + size
            elif kind == 4 and extract_events:
                name = names.get(ch) or f"EVT_{ch}"
                if ch not in (258, 259) and name.lower() not in ("start", "stop"):
                    events.append({"event_name": name, "event_time_s": ((upper << 32) + low) / hz})
    if origin_stream is not None:
        raise ValueError(f"{path.name}: no PLX samples for stream {origin_stream!r}")
    ids = sorted({streams[c] for c in totals})
    wb = _select_default_plexon_stream_id(ids, ids, stream_domain="WBC", file_name=path.name)
    fp = ""
    if len(ids) > 1:
        try:
            fp = _select_default_plexon_stream_id(ids, ids, stream_domain="LFP", file_name=path.name,
                                                   allow_wbc_fallback_for_lfp=False)
        except ValueError:
            # A WB-only recording with auxiliary streams needs no separate LFP input.
            if any(s.lower() in {"fp", "fpl", "lfp", "lf"} for s in ids):
                raise
    channels = [c for c in totals if streams[c] == wb]
    if len({(rates[c], starts[c], totals[c]) for c in channels}) != 1 or rates[channels[0]] <= 0:
        raise ValueError(f"{path.name}: inconsistent PLX WB sample rates, start ticks or lengths")
    c = channels[0]
    events.sort(key=lambda event: (event["event_time_s"], event["event_name"]))
    return dict(wbc_stream_id=wb, lfp_stream_id=fp if fp != wb else "", events=events,
                n_channels=len(channels), n_frames=totals[c], sampling_rate_hz=rates[c], origin_s=starts[c] / hz)
