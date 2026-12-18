"""Hash-bound evidence, explicit pair decisions, and replay of clean spike trains for re-extraction."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .provenance import canonical_json_sha256 as digest, full_sha256, read_run_manifest, stale_manifest_inputs
from .split_screen import POLICY, screen

NAME = "pair_review.json"
PIN = "pair_review_sha256"
FIELDS = ("recording_id", "unit_key_a", "unit_key_b", "evidence_sha256", "decision", "reviewer", "note")
TABLES = ("quality_metrics_automatic", "waveform_templates", "sorted_spikes_raw", "clean_interval_map")


def pair_key(row):
    return row["unit_key_a"], row["unit_key_b"]


def _pins(folder):
    return {k: full_sha256(folder / (k + ".parquet")) for k in TABLES}


def inspect_state(folder, extra, *, require_resolved):
    """Validate before committing review and independently at bundle freeze. Older projects remain readable."""
    path = folder / NAME
    pin = extra.get(PIN)
    if pin is None and not path.exists():
        return None
    if not pin or not path.is_file() or full_sha256(path) != pin:
        raise ValueError("Missing or changed pair review")
    state = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(state, dict)
        or state.get("policy") != POLICY
        or not isinstance(state.get("pending"), list)
        or not isinstance(state.get("history"), list)
        or state.get("recording_id") != extra.get("recording_id")
        or len(state["pending"]) != extra.get("n_split_pairs")
        or extra.get("pair_output_sha256") != _pins(folder)
    ):
        raise ValueError("Inconsistent pair review evidence")
    if require_resolved and state["pending"]:
        raise ValueError(
            "Pending split decisions. Open split_review.html and run ephys apply-pairs before waveform review."
        )
    return state


def _is_sha(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def train_hash(times):
    return hashlib.sha256(np.sort(np.asarray(times, dtype="<f8")).tobytes()).hexdigest()


def validate_history(state, rid):
    """Check disjoint human choices, permanent parent retirement, and deterministic lineage."""
    if (
        not isinstance(state, dict)
        or state.get("recording_id") != rid
        or state.get("policy") != POLICY
        or state.get("pending") != []
    ):
        raise ValueError("Invalid or pending split review")
    history = state.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("Missing pair decision history")
    retired = set()
    merged = {}
    seen = set()
    for step in history:
        if not isinstance(step, dict) or not isinstance(step.get("decisions"), list):
            raise ValueError("Invalid pair history")
        pairs = step.get("candidates")
        if not isinstance(pairs, list) or not pairs:
            raise ValueError("Pair history lacks evidence")
        source = step.get("source")
        if (
            not isinstance(source, dict)
            or source.get("policy") != POLICY
            or not isinstance(source.get("tables"), dict)
            or set(source["tables"]) != set(TABLES)
            or not all(_is_sha(h) for h in [source.get("manifest"), *source["tables"].values()])
        ):
            raise ValueError("Missing parent hashes")
        choices = validate_decisions(step["decisions"], pairs, source)
        trains = step.get("merged_train_sha256")
        if (
            not isinstance(trains, dict)
            or not all(_is_sha(x) for x in trains.values())
            or set(trains) != {child_key(r) for r in choices if r["decision"] == "merge"}
        ):
            raise ValueError("Missing merged train hashes")
        for row in choices:
            a, b = pair_key(row)
            if (
                row["recording_id"] != rid
                or {a, b} & retired
                or (a, b) in seen
                or any(k.rsplit("__", 1)[-1].startswith("merge_") and k not in merged for k in (a, b))
            ):
                raise ValueError("Foreign, repeated or retired parent in pair review")
            seen.add((a, b))
        for row in choices:
            if row["decision"] == "merge":
                a, b = pair_key(row)
                new = child_key(row)
                if new in merged or new in retired:
                    raise ValueError("Repeated merge destination")
                retired.update((a, b))
                merged[new] = [a, b]
    return retired, merged


def child_key(row):
    a, b = pair_key(row)
    return a.rsplit("__", 1)[0] + "__merge_" + digest([a, b])[:16]


def validate_decisions(rows, pairs, source):
    for p in pairs:
        if not isinstance(p, dict) or not all(
            isinstance(p.get(k), str) and p[k]
            for k in ("recording_id", "mask_key", "unit_key_a", "unit_key_b")
        ):
            raise ValueError("Invalid candidate")
        prefix = p["recording_id"] + "__" + p["mask_key"]
        a, b = pair_key(p)
        if a >= b or any(k.rpartition("__")[0] != prefix or not k.rpartition("__")[2] for k in (a, b)):
            raise ValueError("Cross-mask or unordered split candidate")
    expected = {pair_key(p): p for p in pairs}
    if len(expected) != len(pairs) or len(rows) != len(expected):
        raise ValueError("Incomplete pair decisions")
    used = set()
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != set(FIELDS)
            or not all(isinstance(v, str) for v in row.values())
        ):
            raise ValueError("Malformed pair decision")
        key = pair_key(row)
        pair = expected.pop(key, None)
        if (
            pair is None
            or row["recording_id"] != pair["recording_id"]
            or row["evidence_sha256"] != digest([source, pair])
        ):
            raise ValueError("Stale, duplicate or foreign pair decision")
        if not row["reviewer"].strip() or row["decision"] not in ("separate", "merge"):
            raise ValueError("Every pair needs a reviewer and a separate or merge decision")
        if row["decision"] == "merge":
            if used.intersection(key) or key[0] == key[1]:
                raise ValueError("One cluster cannot participate in multiple simultaneous merges")
            used.update(key)
    return rows


def read_decisions(path, sources):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Expected a pair decisions CSV exported from split_review.html")
        grouped = {s.rid: [] for s in sources}
        for row in reader:
            if row["recording_id"] not in grouped:
                raise ValueError("Unknown recording in pair decisions")
            grouped[row["recording_id"]].append(row)
    if not any(grouped.values()):
        raise ValueError("No pending pair decisions")
    return {s.rid: s.plan(validate_decisions(grouped[s.rid], s.pairs, s.source)) for s in sources}


def _pending(metrics, spikes, intervals, history):
    resolved = {pair_key(row) for h in history for row in h["decisions"] if row["decision"] == "separate"}
    return [p for p in screen(metrics, spikes, intervals) if pair_key(p) not in resolved]


def write_state(folder, rid, metrics, spikes, intervals, plan):
    """Persist split evidence separately from the overlap and refractory grade contracts."""
    path = folder / NAME
    history = plan.history if plan else []
    pairs = _pending(metrics, spikes, intervals, history)
    if not pairs and not history:
        path.unlink(missing_ok=True)
        return {}
    state = dict(recording_id=rid, policy=POLICY, history=history, pending=pairs)
    path.write_text(json.dumps(state, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    h = full_sha256(path)
    metrics[PIN] = h
    lineage = {
        child_key(r): list(pair_key(r))
        for step in history
        for r in step["decisions"]
        if r["decision"] == "merge"
    }
    metrics["merge_parents"] = metrics.unit_key.map(
        lambda k: json.dumps(lineage.get(k, []), ensure_ascii=False)
    )
    metrics["split_review_required"] = metrics.unit_key.isin({k for p in pairs for k in pair_key(p)})
    return {PIN: h, "n_split_pairs": len(pairs), "n_merged_pairs": len(lineage)}


@dataclass
class Source:
    rid: str
    folder: Path
    source: dict
    metrics: pd.DataFrame
    spikes: pd.DataFrame
    intervals: pd.DataFrame
    pairs: list
    history: list

    @property
    def templates(self):
        return pd.read_parquet(self.folder / "waveform_templates.parquet")

    def plan(self, decisions):
        history = list(self.history)
        if decisions:
            hashes = {
                child_key(row): train_hash(
                    self.spikes.loc[self.spikes.unit_key.isin(pair_key(row)), "time_s"]
                )
                for row in decisions
                if row["decision"] == "merge"
            }
            history.append(
                dict(
                    source=self.source, candidates=self.pairs, decisions=decisions, merged_train_sha256=hashes
                )
            )
        return Replay(self, decisions, history)


def load_source(rid, folder):
    from .neuropixels import diagnostics_valid

    mf = folder / "run_manifest.json"
    manifest = read_run_manifest(mf)
    if not manifest or stale_manifest_inputs(mf):
        raise ValueError(f"{rid}: sorting inputs missing or stale")
    extra = manifest["extra"]
    if (
        extra.get("recording_id") != rid
        or not diagnostics_valid(folder, extra)
        or not extra.get("sorting_provenance_binding")
        or extra.get("sorter_name") == "mock_threshold"
    ):
        raise ValueError(f"{rid}: current graded sorting with intact evidence required")
    state = inspect_state(folder, extra, require_resolved=False)
    pins = _pins(folder)
    source = dict(manifest=full_sha256(mf), tables=pins, policy=POLICY)
    m, s, iv = [pd.read_parquet(folder / (k + ".parquet")) for k in TABLES if k != "waveform_templates"]
    if not m.empty and (
        not m.recording_id.astype(str).eq(rid).all()
        or "quality_grade" not in m
        or not m.unit_key.is_unique
        or not set(s.unit_key) <= set(m.unit_key)
    ):
        raise ValueError("Invalid parent recording or unit roster")
    if (state is not None) != (PIN in m) or (state and not m[PIN].eq(extra[PIN]).all()):
        raise ValueError("Unbound split evidence")
    history = state["history"] if state else []
    if history:
        validate_history(dict(state, pending=[]), rid)
        check_trains({k: g.time_s for k, g in s.groupby("unit_key")}, state)
    pairs = _pending(m, s, iv, history)
    if state and state["pending"] != pairs:
        raise ValueError("Pair evidence disagrees with spike times or templates")
    if _pins(folder) != pins or source["manifest"] != full_sha256(mf):
        raise ValueError("Sorting changed during split review")
    return Source(rid, folder, source, m, s, iv, pairs, history)


@dataclass
class Replay:
    parent: Source
    decisions: list
    history: list

    def check_source(self, binding, quality, curation):
        mf = self.parent.folder / "run_manifest.json"
        extra = read_run_manifest(mf)["extra"]
        if (
            binding != extra["sorting_provenance_binding"]
            or quality != extra.get("quality_policy")
            or digest(curation) != extra["curation_policy_sha256"]
            or full_sha256(mf) != self.parent.source["manifest"]
            or _pins(self.parent.folder) != self.parent.source["tables"]
        ):
            raise ValueError("Parent AP source, settings, masks or split evidence changed")

    def trains(self, mask, spans):
        m = self.parent.metrics
        units = m[m.mask_key.eq(mask)]
        s = self.parent.spikes
        iv = self.parent.intervals
        clean = iv[iv.mask_key.eq(mask)].sort_values("analysis_start_s")
        if not np.array_equal(
            clean[["analysis_start_s", "analysis_stop_s"]].to_numpy(), np.asarray(spans).reshape(-1, 2)
        ):
            raise ValueError("Cannot transfer spike times across different masks")
        raw = {k: g.time_s.to_numpy(float) for k, g in s[s.mask_key.eq(mask)].groupby("unit_key")}
        if not set(raw) <= set(units.unit_key):
            raise ValueError("Unexpected source mask")
        data = {}
        labels = {}
        for r in units.itertuples():
            uid = str(r.unit_id)
            if r.unit_key != f"{self.parent.rid}__{mask}__{uid}" or uid in data:
                raise ValueError("Nonunique or invalid parent identifier")
            t = np.sort(raw.get(r.unit_key, np.empty(0)))
            if len(t) != r.num_spikes or sum(t.searchsorted(e) - t.searchsorted(b) for b, e in spans) != len(
                t
            ):
                raise ValueError("Mismatched parent spike counts or exposure")
            data[uid] = t
            labels[uid] = str(getattr(r, "kilosort_label", ""))
        lookup = dict(zip(units.unit_key, units.unit_id.astype(str)))
        for row in self.decisions:
            if row["decision"] != "merge":
                continue
            a, b = pair_key(row)
            if a not in lookup:
                if b in lookup:
                    raise ValueError("Cannot merge across masks")
                continue
            if b not in lookup:
                raise ValueError("Cannot merge across masks")
            uid = child_key(row).rsplit("__", 1)[1]
            if uid in data:
                raise ValueError("Merged unit identifier collision")
            data[uid] = np.sort(np.concatenate([data.pop(lookup[a]), data.pop(lookup[b])]))
            # A hand-created cluster never inherits a Kilosort 'good' label.
            labels[uid] = ""
        return data, labels

    def check_result(self, metrics, spikes):
        old = self.parent.metrics
        expected = set(old.unit_key)
        for row in self.decisions:
            if row["decision"] == "merge":
                expected.difference_update(pair_key(row))
                expected.add(child_key(row))
        if len(metrics) != len(expected) or set(metrics.unit_key) != expected:
            raise ValueError("Recomputed unit roster differs from reviewed pairs")
        remap = {
            k: child_key(row) for row in self.decisions if row["decision"] == "merge" for k in pair_key(row)
        }
        original = self.parent.spikes
        by_key = original.unit_key.map(lambda k: remap.get(k, k))
        before = {k: train_hash(g.time_s) for k, g in original.groupby(by_key)}
        after = {k: train_hash(g.time_s) for k, g in spikes.groupby("unit_key")}
        if before != after:
            raise ValueError("Re-extraction changed per-unit spike times")


def review_counts(state):
    """Summarize complete rounds before unit scope selection, including retired clusters."""
    history = state["history"] if state else []
    choices = [row["decision"] for step in history for row in step["decisions"]]
    return dict(
        policy=POLICY,
        rounds=len(history),
        n_candidates=len(choices),
        n_merge=choices.count("merge"),
        n_separate=choices.count("separate"),
    )


def check_summary(entry, state):
    if state or "split_screen" in entry:
        if entry.get("split_screen") != review_counts(state):
            raise ValueError("Split screening summary does not match reviewed pairs")


def verify_screen(extra, state, metrics, spikes, intervals):
    """At lock creation repeat the screen on the complete automatic roster, before scope filtering."""
    if not state and "split_screen_policy" not in extra:
        return {}
    if extra.get("split_screen_policy") != POLICY:
        raise ValueError("Missing or stale split screening policy")
    if _pending(metrics, spikes, intervals, state["history"] if state else []):
        raise ValueError("Unresolved pair found at lock time")
    if state:
        check_trains({k: g.time_s for k, g in spikes.groupby("unit_key")}, state)
        retired, merged = validate_history(state, state["recording_id"])
        if not (set(merged) - retired) <= set(metrics.unit_key):
            raise ValueError("Merged unit missing from the automatic roster")
    return {"split_screen": review_counts(state)}


def check_trains(trains, state):
    """Verify every retained child against the exact sorted union of its parent timestamps."""
    if state is not None:
        for step in state["history"]:
            for key, h in step["merged_train_sha256"].items():
                if key in trains and train_hash(trains[key]) != h:
                    raise ValueError("Merged spike train differs from its reviewed parents")


def check_roster(metrics, state, pin, rid):
    """Join retired-parent and child identities to a table (possibly only a retained subset)."""
    if state is None:
        if (
            PIN in metrics
            or pin
            or "merge_parents" in metrics
            or "split_review_required" in metrics
            or ("unit_id" in metrics and metrics.unit_id.astype(str).str.startswith("merge_").any())
        ):
            raise ValueError("Missing required pair review")
        return
    retired, merged = validate_history(state, rid)
    if (
        not pin
        or not {PIN, "merge_parents", "split_review_required"} <= set(metrics)
        or metrics[[PIN, "merge_parents", "split_review_required", "unit_key"]].isna().any().any()
        or not metrics[PIN].eq(pin).all()
        or not metrics.split_review_required.eq(False).all()
        or not metrics.unit_key.is_unique
        or retired.intersection(metrics.unit_key)
        or any(k.rsplit("__", 1)[-1].startswith("merge_") and k not in merged for k in metrics.unit_key)
    ):
        raise ValueError("Unresolved, stale or retired unit in pair review")
    for row in metrics.itertuples():
        if json.loads(row.merge_parents) != merged.get(row.unit_key, []):
            raise ValueError("Incorrect merged-unit provenance")
