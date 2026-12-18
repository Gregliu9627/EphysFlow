"""Recompute automatic grades from response-blind evidence, independently of any reviewer choice."""

from __future__ import annotations

import json

import pandas as pd

from .sua_quality import grade, refractory_evidence, NEUROPIXELS_VERSION as VERSION
from .unit_overlap import PAIR_COLUMNS, screen_pairs

PREVIEWS = (90, 85, 80)
SENSITIVITY_COLUMNS = [
    "recording_id",
    "unit_key",
    "quality_grade",
    "grade_reason",
    "rp_status",
    "num_spikes",
    "clean_duration_s",
    "rp_min_spikes",
    "rp_min_rate_hz",
    "local_separation",
    "min_local_separation",
    "overlap_count",
    *[f"grade_at_{x}" for x in PREVIEWS],
]


def calibrate(metrics, spikes, intervals, policy, curation, dead_ms):
    """Finalize once per recording, including peers in separately sorted groups."""
    if policy["profile"] != "neuropixels" or policy["version"] != VERSION:
        raise ValueError("Expected the current Neuropixels quality policy")
    if metrics.empty and spikes.empty:
        empty = metrics.copy()
        for key in SENSITIVITY_COLUMNS:
            if key not in empty:
                empty[key] = pd.Series(dtype="object")
        return empty, pd.DataFrame(columns=PAIR_COLUMNS)
    from .unit_overlap import screen_inputs
    rid, rows, trains, spans = screen_inputs(metrics, spikes, intervals)
    return apply_screen(rid, rows, trains, spans, policy, curation, dead_ms)


def apply_screen(rid, rows, trains, spans, policy, curation, dead_ms):
    """Apply the same rule to standalone extractions and multi-job recordings."""
    from .provenance import canonical_json_sha256

    digest = canonical_json_sha256(policy)
    alerts = screen_pairs(rid, trains, spans)
    links = {k: [] for k in rows}
    for p in alerts.itertuples():
        for k, peer, count, other in [
            (p.unit_key_a, p.unit_key_b, p.n_a, p.n_b),
            (p.unit_key_b, p.unit_key_a, p.n_b, p.n_a),
        ]:
            links[k].append(
                dict(
                    key=peer,
                    unit_id=str(rows[peer]["unit_id"]),
                    peak=str(rows[peer]["peak_channel_id"]),
                    hits=p.hits,
                    n=count,
                    n_peer=other,
                    shift_max=p.shift_max,
                    shift_median=p.shift_median,
                )
            )
    for key, row in rows.items():
        info = json.loads(row["review_evidence_json"])
        info["overlaps"] = links[key]
        row.update(refractory_evidence(trains[key], spans[key], dead_ms, policy))
        row.update(
            quality_profile="neuropixels",
            quality_version=VERSION,
            quality_policy_sha256=digest,
            min_local_separation=policy["min_local_separation"],
            overlap_count=len(links[key]),
            duplicate_alert=any(2 * d["hits"] >= d["n"] for d in links[key]),
            peer_overlap_alert=any(2 * d["hits"] >= d["n_peer"] for d in links[key]),
        )
        row["review_evidence_json"] = json.dumps(info, separators=(",", ":"), allow_nan=False)
        row["quality_grade"], row["grade_reason"] = grade(row, policy, curation)
        for cutoff in PREVIEWS:
            alt = {**policy, "min_local_separation": cutoff / 100}
            row[f"grade_at_{cutoff}"] = grade(row, alt, curation)[0]
    return pd.DataFrame(list(rows.values())), alerts


def write_diagnostics(folder, metrics, alerts):
    from .contracts import write_table_pair
    from .provenance import full_sha256

    paths = []
    for stem, df in (("unit_overlaps", alerts), ("quality_sensitivity", metrics[SENSITIVITY_COLUMNS])):
        paths.extend(write_table_pair(folder, stem, df))
    paths.extend(
        folder / name
        for name in (
            "quality_metrics_automatic.parquet",
            "waveform_templates.parquet",
            "sorted_spikes_raw.parquet",
            "clean_interval_map.parquet",
        )
    )
    return {
        "quality_outputs_sha256": {p.name: full_sha256(p) for p in paths},
        "n_overlap_pairs": len(alerts),
        "n_rp_insufficient_b": int(
            ((metrics.quality_grade == "B") & (metrics.rp_status == "insufficient")).sum()
        ),
        "preview_A": {f"{k / 100:.2f}": int((metrics[f"grade_at_{k}"] == "A").sum()) for k in PREVIEWS},
    }


def diagnostics_valid(folder, extra):
    from .provenance import full_sha256

    policy = extra.get("quality_policy") or {}
    if not isinstance(policy, dict):
        return False
    if extra.get("sorter_name") == "mock_threshold":
        return True
    version, stems = VERSION, ("unit_overlaps", "quality_sensitivity")
    if policy.get("profile") == "microwire" and policy.get("version") != 3:
        from .microwire import PAIR_STEM, SPECTRUM_STEM, VERSION as wire_version
        version, stems = wire_version, (PAIR_STEM, SPECTRUM_STEM)
    elif policy.get("profile") != "neuropixels":
        return True
    pins = extra.get("quality_outputs_sha256")
    names = {
        "quality_metrics_automatic.parquet",
        "waveform_templates.parquet",
        "sorted_spikes_raw.parquet",
        "clean_interval_map.parquet",
        *(f"{stem}.{ext}" for stem in stems for ext in ("parquet", "csv")),
    }
    return (
        policy.get("version") == version
        and isinstance(pins, dict)
        and set(pins) == names
        and all((folder / k).is_file() and full_sha256(folder / k) == pins[k] for k in names)
    )
