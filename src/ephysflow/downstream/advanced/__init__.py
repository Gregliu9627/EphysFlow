"""Optional advanced analyses with the same locked data contract as standard recipes."""

from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from numbers import Integral, Real
import numpy as np
import pandas as pd

from ...provenance import full_sha256
from .. import CustomAnalysisWriter, load_canonical_bundle
from .inputs import session, review_scope, event_table
from .models import run_models
from .population import run_population
from .profiles import extract, profile_tables, embedding_features
from .spatial import regional, spatial as run_spatial


def read_targets(path, bundle, continuous):
    if not path:
        if continuous:
            raise ValueError("Regression requires --targets with a numeric target column")
        return None, {}
    f = Path(path).expanduser().resolve()
    digest = full_sha256(f)
    t = pd.read_csv(f, dtype=str, keep_default_na=False)
    keys = ["recording_id", "event_id"]
    if set(t) != set(keys + ["target"]) or not len(t):
        raise ValueError("Targets require recording_id,event_id,target")
    for c in t:
        t[c] = t[c].str.strip()
    if t.eq("").any().any() or t.duplicated(keys).any():
        raise ValueError("Blank or ambiguous targets")
    known = pd.MultiIndex.from_frame(event_table(bundle.events)[keys])
    if not known.is_unique:
        raise ValueError("Ambiguous locked event identifiers after whitespace normalization")
    if not pd.MultiIndex.from_frame(t[keys]).isin(known).all():
        raise ValueError("Target references an unknown locked event")
    if continuous:
        t["target"] = pd.to_numeric(t.target, errors="raise")
        if not np.isfinite(t.target).all():
            raise ValueError("Targets must be finite")
    return t, {"targets_path": str(f), "targets_sha256": digest}


def animal_summary(profiles):
    metrics = ["full_rate_hz", "full_cv2", "full_short_isi", "all_change_hz", "test_change_hz"]
    keys = ["region", "animal_id", "group"]
    recordings = profiles.groupby(keys + ["recording_id"], observed=True)[metrics].mean()
    result = recordings.groupby(level=keys, observed=True).mean()
    result["n_recordings"] = recordings.groupby(level=keys, observed=True).size()
    result["units"] = profiles.groupby(keys, observed=True).size()
    return result.reset_index()


def validate_design(tier, baseline_start_s, baseline_stop_s, post_s, bin_s, csd_axis, min_spikes, min_trials):
    """Validate the same numeric and geometry contract during execution and manifest audit."""
    if tier not in ("all", "p0", "p1", "p2"):
        raise ValueError("tier must be p0, p1, p2 or all")
    if csd_axis not in (None, "x_um", "y_um"):
        raise ValueError("Expected x_um or y_um for the confirmed laminar axis")
    windows = (baseline_start_s, baseline_stop_s, post_s, bin_s)
    if not all(isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v) for v in windows) or not (
        baseline_start_s < baseline_stop_s <= 0 and 0 < bin_s <= post_s
    ):
        raise ValueError("Baseline must precede onset, and post duration and bin size must be positive")
    bins = post_s / bin_s
    if (
        not np.isfinite(bins)
        or not 4 <= round(bins) <= 128
        or not np.isclose(round(bins), bins, rtol=1e-8, atol=1e-8)
    ):
        raise ValueError("Use 4 to 128 equal post-event bins")
    if (
        not all(isinstance(v, Integral) for v in (min_spikes, min_trials))
        or min_spikes < 10
        or min_trials < 3
    ):
        raise ValueError("At least 10 spikes per half and 3 trials per split required for clustering")


def run_advanced(
    derivatives,
    output_dir=None,
    *,
    tier="all",
    event_name=None,
    compare_event=None,
    baseline_start_s=-0.2,
    baseline_stop_s=0.0,
    post_s=0.2,
    bin_s=0.025,
    activity_phase=None,
    min_spikes=50,
    min_trials=4,
    targets=None,
    continuous=False,
    csd_axis=None,
    umap=False,
    seed=1729,
    script_path=None,
):
    """All tiers are descriptive. No automatic MUA fallback, no simulation of absent metadata."""
    validate_design(tier, baseline_start_s, baseline_stop_s, post_s, bin_s, csd_axis, min_spikes, min_trials)
    bundle = load_canonical_bundle(derivatives, verify_hashes=True)
    if any(bundle.entry(rid).get("manual_review_complete") is False for rid in bundle.recording_ids):
        raise ValueError("Finish the manual review before using advanced analyses")
    if activity_phase and activity_phase not in set(bundle.epochs.phase):
        raise ValueError("Unknown activity phase")
    if compare_event and not event_name:
        raise ValueError("A reference event is required for a comparison")
    names = [v.strip() for v in (event_name, compare_event) if v]
    if (
        any(not v for v in names)
        or len(set(names)) != len(names)
        or not set(names) <= set(event_table(bundle.events).event_name)
    ):
        raise ValueError("Use distinct locked event names")
    if targets and not names:
        raise ValueError("Specify the event names for decoding")
    if (targets or continuous) and tier not in ("all", "p1"):
        raise ValueError("Targets require p1 or all")
    if csd_axis and tier not in ("all", "p2"):
        raise ValueError("CSD requires p2 or all")
    if umap and tier not in ("all", "p0"):
        raise ValueError("UMAP requires p0 or all")
    target_frame, external = read_targets(targets, bundle, continuous)
    if target_frame is not None:
        locked = event_table(bundle.events)[["recording_id", "event_id", "event_name"]]
        if not target_frame.merge(locked, on=["recording_id", "event_id"]).event_name.isin(names).any():
            raise ValueError("No targets match the selected events")
    config = dict(
        tier=tier,
        embedding_features=embedding_features(bool(event_name)),
        demixing="time and condition including time interaction, trial-mean noise covariance plus ridge",
        prediction_control="Circular shifts excluding zero and adjacent lags, up to 199 admissible shifts",
        subset_draws=32,
        events=names,
        baseline_start_s=baseline_start_s,
        baseline_stop_s=baseline_stop_s,
        post_s=post_s,
        bin_s=bin_s,
        min_spikes=min_spikes,
        min_trials=min_trials,
        activity_phase=activity_phase,
        seed=seed,
        continuous=continuous,
        csd_axis=csd_axis,
        umap=umap,
        overlap_policy="exclude",
        check_cross_event_names=True,
        exposure_rule="Full adjacent bin coverage in baseline and response. Use intersection across simultaneous units for population analyses.",
        **external,
    )
    root = bundle.derivatives.resolve()
    requested = Path(output_dir).expanduser().absolute() if output_dir else root / "advanced" / tier
    dest = requested.resolve()
    if root.is_relative_to(dest) or any(
        requested.is_relative_to(root / child) or dest.is_relative_to((root / child).resolve())
        for child in ("metadata", "recipes", "recordings")
    ):
        raise ValueError("Select a dedicated results directory outside metadata, recipes and recordings")
    config["scope"] = review_scope(bundle)
    previous = dest / "run_manifest.json"
    if previous.is_file():
        from ...provenance import read_run_manifest

        prior = read_run_manifest(previous)
        if (
            not prior
            or prior.get("command") not in {"playbook:advanced_analysis", "analyze:advanced"}
            or (prior.get("config") or {}).get("scope") != config["scope"]
            or str(bundle.lock_path) not in prior.get("input_fingerprints", {})
        ):
            raise ValueError("Choose a dedicated output directory for this analysis and review scope.")
    records = []
    notes = []
    coverage = []
    rosters = []
    combined = defaultdict(list)
    uid = 1
    for num, rid in enumerate(bundle.recording_ids, 1):
        s = session(bundle, rid, names, (baseline_start_s, baseline_stop_s), post_s, bin_s, activity_phase)
        n = len(s.roster)
        coverage.append(
            dict(
                recording_id=rid,
                session_index=num,
                animal_id=s.animal,
                group=s.group,
                units=n,
                trials_retained=len(s.events),
                trials_excluded_overlap=s.excluded,
                trials_common=int(s.common.sum()),
            )
        )
        rows = defaultdict(list)

        def note(module, state, reason):
            notes.append(dict(recording_id=rid, session_index=num, module=module, state=state, detail=reason))

        if n:
            s.roster["profile_id"] = np.arange(uid, uid + n)
            rosters.append(
                s.roster[
                    [
                        "profile_id",
                        "recording_id",
                        "unit_key",
                        "animal_id",
                        "group",
                        "region",
                        "peak_channel_id",
                    ]
                ]
            )
            uid += n
        if len(s.events):
            for j, e in enumerate(s.events.itertuples()):
                rows["trial_coverage"].append(
                    dict(
                        stimulus_id=e.event_id,
                        condition=e.event_name,
                        original_order=int(e.trial_index) + 1,
                        onset_s=e.event_time_s,
                        observed_units=s.valid[j].sum(),
                        all_units_observed=s.common[j],
                    )
                )
        if tier in ("p0", "all"):
            note("profiles", "computed" if n else "insufficient", f"{n} locked units")
            if activity_phase and not s.span:
                note("activity", "insufficient", "No matching epoch")
            if n:
                records.extend(extract(s, bundle.waveform_templates(rid), names[0] if names else None))
        if tier in ("p1", "all"):
            run_population(s, rows, note, seed)
            run_models(s, rows, note, seed, target_frame, continuous)
        if tier in ("p2", "all"):
            regional(s, rows, note, seed)
            run_spatial(bundle, s, rows, note, csd_axis, (baseline_start_s, baseline_stop_s))
        for name, values in rows.items():
            if values:
                combined[name].extend(dict(session_index=num, **v) for v in values)
    tables = {name: pd.DataFrame(rows) for name, rows in combined.items()}
    tables["session_coverage"] = pd.DataFrame(coverage)
    if rosters:
        tables["profile_roster"] = pd.concat(rosters, ignore_index=True)
    if records:
        tables.update(
            profile_tables(
                records,
                bundle.recordings,
                s.edges,
                seed,
                min_spikes,
                min_trials,
                umap,
                has_event=bool(event_name),
            )
        )
        profiles = tables["unit_profiles"]
        tables["animal_profiles"] = animal_summary(profiles)
        # Explicit zero-unit rows preserve recording coverage without inventing a zero rate.
        joint = tables["joint_profiles"]
        missing = [
            dict(
                recording_id=row["recording_id"],
                animal_id=row["animal_id"],
                group=row["group"],
                units=0,
                region="no_units",
                waveform_group="unavailable",
                activity_group="unavailable",
                response_group="unavailable",
            )
            for row in coverage
            if not row["units"]
        ]
        if missing:
            tables["joint_profiles"] = pd.concat([joint, pd.DataFrame(missing)], ignore_index=True)
        if umap:
            for row in coverage:
                group = profiles.loc[profiles.recording_id == row["recording_id"]]
                n_emb = int(group.umap1.notna().sum()) if "umap1" in group else 0
                notes.append(
                    dict(
                        recording_id=row["recording_id"],
                        session_index=row["session_index"],
                        module="umap",
                        state="computed" if n_emb else "insufficient",
                        detail=f"{n_emb} of {len(group)} units projected. Requires 20 complete profiles with variation per region.",
                    )
                )
    tables["analysis_status"] = pd.DataFrame(notes)
    if not names:
        for row in coverage:
            notes.append(
                dict(
                    recording_id=row["recording_id"],
                    session_index=row["session_index"],
                    module="events",
                    state="disabled",
                    detail="No reference event selected. Pass --event-name to enable event analyses.",
                )
            )
        tables["analysis_status"] = pd.DataFrame(notes)
    if external and full_sha256(external["targets_path"]) != external["targets_sha256"]:
        raise RuntimeError("Targets changed during analysis")
    from .figures import render

    aux = {}
    if external:
        path = external["targets_path"]
        aux[path] = {"kind": "file", "size": Path(path).stat().st_size, "sha256": external["targets_sha256"]}
    with CustomAnalysisWriter(
        bundle,
        dest,
        command="playbook:advanced_analysis" if script_path else "analyze:advanced",
        config=config,
        script_path=script_path,
        auxiliary_inputs=aux,
    ) as writer:
        for name, data in tables.items():
            if not data.empty:
                writer.write_table(name, data)
        files = render(writer, tables, config)
        writer.set_extra("n_units", uid - 1)
        writer.set_extra("n_animals", bundle.recordings.animal_id.nunique())
        writer.set_extra(
            "interpretation",
            "Descriptive only. Repeated units within animals are dependent. No cell identity, synapse or causal claims.",
        )
    return dict(output_dir=str(dest), n_units=uid - 1, files=files, status=notes)
