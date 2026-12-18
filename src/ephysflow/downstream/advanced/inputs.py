"""Locked, synchronous trial data. No stacking of units across recordings."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

from ..events import EventEpochEngine
from ..exposure import ExposureClock


def review_scope(bundle):
    """Interpret previously written empty, ungraded primary rows in an otherwise legacy lock."""
    entries = {rid: bundle.entry(rid) for rid in bundle.recording_ids}
    if not entries:
        raise ValueError("No recordings in the reviewed bundle")
    scopes = {rid: str(v.get("unit_scope", "legacy")) for rid, v in entries.items()}
    if set(scopes.values()) == {"legacy", "primary"}:
        for rid, row in entries.items():
            if (
                scopes[rid] == "primary"
                and row.get("n_curated_sua_units") == 0
                and not row.get("n_review_retained")
                and not row.get("retained_by_grade")
                and "quality_grade" not in bundle.curated_units(rid)
            ):
                scopes[rid] = "legacy"
    if len(set(scopes.values())) != 1 or not set(scopes.values()) <= {"legacy", "primary", "extended"}:
        raise ValueError("Use a separate lock per review scope")
    return next(iter(scopes.values()))


def channel_map(frame, rid, stream=None):
    """Resolve recording-specific annotations before shared ones. Reject ambiguous maps."""
    if frame.empty:
        return {}
    f = frame.copy()
    f["channel_id"] = f.channel_id.fillna("").astype(str).str.strip()
    f = f.loc[f.channel_id.ne("")].copy()
    if "stream_id" not in f:
        f["stream_id"] = ""
    f["stream_id"] = f.stream_id.fillna("").astype(str).str.strip().str.upper()
    if stream is not None:
        stream = str(stream).strip().upper()
        f = f.loc[f.stream_id.isin(["", stream])].copy()
    if "recording_id" not in f:
        f["recording_id"] = ""
    f["recording_id"] = f.recording_id.fillna("").astype(str).str.strip()
    rid = str(rid).strip()
    f = f[f.recording_id.isin(["", rid])]
    out = {}
    for ch, g in f.groupby("channel_id", observed=True):
        h = g[g.recording_id == str(rid)]
        if h.empty:
            h = g
        if stream is not None and h.stream_id.eq(stream).any():
            h = h[h.stream_id == stream]
        if len(h) != 1:
            raise ValueError(f"Ambiguous {stream} map for {rid} / {ch}")
        out[str(ch)] = h.iloc[0].to_dict()
    return out


def channels(bundle, rid, stream="WBC"):
    return {
        k: str(v["region"]).strip()
        for k, v in channel_map(bundle.regions, rid, stream).items()
        if pd.notna(v.get("region"))
        and str(v["region"]).strip().lower() not in ("", "unknown", "unmapped", "nan", "none")
    }


def inside(spans, start, stop):
    """Windows must lie within a single contiguous observed segment."""
    ok = np.zeros(np.shape(start), dtype=bool)
    for a, b in spans:
        ok |= (start >= a - 1e-12) & (stop <= b + 1e-12)
    return ok


@dataclass
class Session:
    rid: str
    animal: str
    group: str
    roster: pd.DataFrame
    clock: ExposureClock
    trains: dict
    events: pd.DataFrame
    edges: np.ndarray
    counts: np.ndarray
    baseline: np.ndarray
    valid: np.ndarray
    spans: dict
    excluded: int
    span: tuple | None

    @property
    def common(self):
        return self.valid.all(axis=1) if self.valid.shape[1] else np.zeros(len(self.valid), bool)

    @property
    def rates(self):
        return self.counts / np.diff(self.edges)[None, :, None]


def event_table(events):
    """Normalize identifiers before counting, filtering or joining locked events."""
    data = events.copy()
    for name in ("recording_id", "event_name", "event_id"):
        if name in data:
            data[name] = data[name].astype(str).str.strip()
    return data


def session(bundle, rid, names, baseline, post_s, bin_s, phase):
    row = bundle.recordings.loc[bundle.recordings.recording_id.astype(str).str.strip() == rid].iloc[0]
    roster = bundle.curated_units(rid).copy()
    trains = bundle.unit_spike_trains(rid)
    if not roster.empty:
        roster = roster.sort_values("unit_key").reset_index(drop=True)
        roster["unit_key"] = roster.unit_key.astype(str)
        roster["region"] = (
            roster.peak_channel_id.astype(str).str.strip().map(channels(bundle, rid)).fillna("unmapped")
        )
        geom = channel_map(bundle.geometry, rid, "WBC")
        for x in ["x_um", "y_um"]:
            roster[x] = [geom.get(str(ch).strip(), {}).get(x, np.nan) for ch in roster.peak_channel_id]
        roster["animal_id"] = str(row.animal_id)
        roster["group"] = str(row.group)
    clock = ExposureClock.from_bundle(bundle, rid, domain="WBC")
    span = (clock.active_start_s, clock.active_stop_s)
    if phase:
        epochs = bundle.epochs
        same = epochs[(epochs.recording_id.astype(str) == rid) & (epochs.phase.astype(str) == phase)]
        if len(same) > 1:
            raise ValueError("Activity phase requires one contiguous epoch per recording")
        span = (float(same.iloc[0].start_s), float(same.iloc[0].stop_s)) if len(same) else None
    eng = EventEpochEngine(clock, overlap_policy="exclude")
    kept = []
    excluded = 0
    protocol = event_table(bundle.events)
    for name in names:
        retained, _ = eng.audit_event_overlaps(
            protocol,
            event_name=name,
            baseline_start_s=baseline[0],
            baseline_stop_s=baseline[1],
            response_start_s=0.0,
            response_stop_s=post_s,
            check_cross_event_names=True,
        )
        excluded += int(((protocol.recording_id == rid) & (protocol.event_name == name)).sum()) - len(
            retained
        )
        if len(retained):
            kept.append(retained)
    events = (
        pd.concat(kept).sort_values("event_time_s", kind="mergesort").reset_index(drop=True)
        if kept
        else pd.DataFrame(columns=["event_id", "event_name", "trial_index", "event_time_s"])
    )
    edges = np.linspace(0, post_s, round(post_s / bin_s) + 1)
    time = events.event_time_s.to_numpy(float)
    starts = time + baseline[0]
    stops = time + baseline[1]
    bins = time[:, None] + edges[None, :]
    shape = (len(time), len(roster))
    valid = np.zeros(shape, bool)
    base = np.full(shape, np.nan)
    if len(time) * len(roster) * len(edges) > 100_000_000:
        raise ValueError("Over 100 million trial cells. Increase --bin-sec or select fewer events.")
    counts = np.full((len(time), len(edges) - 1, len(roster)), np.nan)
    spans = {}
    for i, u in enumerate(roster.itertuples()):
        key = u.unit_key
        tr = trains[key]
        spans[key] = clock.clean_spans(clock.active_start_s, clock.active_stop_s, mask_key=u.mask_key)
        ok = inside(spans[key], starts, stops) & inside(spans[key], time, time + post_s)
        valid[:, i] = ok
        base[ok, i] = (np.searchsorted(tr, stops[ok]) - np.searchsorted(tr, starts[ok])) / (
            baseline[1] - baseline[0]
        )
        counts[ok, :, i] = np.diff(np.searchsorted(tr, bins[ok]), axis=1)
    return Session(
        rid,
        str(row.animal_id),
        str(row.group),
        roster,
        clock,
        trains,
        events,
        edges,
        counts,
        base,
        valid,
        spans,
        excluded,
        span,
    )
