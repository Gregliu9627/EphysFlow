"""Five standard downstream recipes consuming `CanonicalEphysBundle` & guardrailed primitives.

Supported recipes:
1. ``evoked-psth``: Event-aligned SUA PSTH, baseline-vs-response delta, animal-level group stats.
2. ``repeated-stim``: Multi-stimulus average vs first-stimulus & trial-by-trial adaptation/sensitization.
3. ``phase-pharmacology``: Epoch/phase firing & burst kinetics, paired contrasts & optional Vehicle DiD.
4. ``phenotype-compare``: Group-blind `W*` waveform taxonomy, complete-grid 0%-preserving animal
   composition fractions, and per-stratum reactivity.
5. ``lfp-spectral``: Recording-wide relative band power and 1/f aperiodic exponent/offset animal stats.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..contracts import write_table_pair
from ..downstream import (
    CanonicalEphysBundle,
    EventEpochEngine,
    ExposureClock,
    PhenotypeTaxonomyEngine,
    SubjectInferenceEngine,
    bundle_lock_path,
    compute_unit_adaptation_slopes,
    load_canonical_bundle,
    resolve_ordered_epoch_phases,
    trial_label_sort_key,
)
from ..paths import run_manifest_path, safe_slug
from ..downstream import publication
from ..provenance import full_sha256, staged_output_transaction, write_run_manifest


def _expand_recipe_owned(stems: tuple[str, ...], fig_stems: tuple[str, ...]) -> tuple[str, ...]:
    items: list[str] = ["recipe_summary.json"]
    for st in stems:
        items.append(f"{st}.parquet")
        items.append(f"{st}.csv")
    for fst in fig_stems:
        items.append(f"figures/{fst}.png")
        items.append(f"figures/{fst}.svg")
    return tuple(items)


_RECIPE_LEGACY_OWNED_FILES: dict[str, tuple[str, ...]] = {
    "evoked-psth": _expand_recipe_owned(
        (
            "unit_event_trials",
            "unit_event_summary",
            "unit_psth_curves",
            "animal_event_summary",
            "group_comparison_statistics",
            "sub_animal_event_summary",
            "sub_animal_group_comparison_statistics",
        ),
        ("evoked_delta_by_animal",),
    ),
    "repeated-stim": _expand_recipe_owned(
        (
            "unit_repeated_trials",
            "unit_adaptation_slopes",
            "animal_trial_trajectory",
            "animal_adaptation_slopes",
            "group_by_trial_statistics",
            "adaptation_slope_statistics",
            "group_x_trial_omnibus",
            "sub_animal_trial_trajectory",
            "sub_animal_group_by_trial_statistics",
        ),
        ("repeated_stim_by_trial",),
    ),
    "phase-pharmacology": _expand_recipe_owned(
        (
            "unit_phase_rates",
            "animal_phase_summary",
            "paired_phase_contrasts",
            "burst_rate_statistics",
            "group_x_phase_omnibus",
            "vehicle_did_statistics",
            "sub_animal_phase_summary",
            "sub_animal_paired_phase_contrasts",
        ),
        ("phase_pharmacology_rates",),
    ),
    "phenotype-compare": _expand_recipe_owned(
        (
            "unit_waveform_phenotypes",
            "waveform_clustering_diagnostics",
            "animal_phenotype_composition",
            "phenotype_composition_statistics",
            "animal_phenotype_evoked_reactivity",
            "phenotype_evoked_reactivity_statistics",
            "sub_animal_phenotype_evoked_reactivity",
            "sub_animal_phenotype_reactivity_statistics",
        ),
        ("waveform_phenotype_composition",),
    ),
    "lfp-spectral": _expand_recipe_owned(
        (
            "lfp_band_power_channels",
            "lfp_band_power_animal",
            "lfp_band_power_statistics",
            "lfp_band_power_abs_statistics",
            "animal_lfp_region_bands",
            "lfp_region_band_statistics",
            "lfp_aperiodic_animal",
            "lfp_aperiodic_statistics",
            "lfp_epoch_band_power_animal",
            "lfp_epoch_band_power_statistics",
            "sub_animal_lfp_band_power_summary",
            "sub_animal_lfp_band_power_statistics",
            "sub_animal_lfp_aperiodic_summary",
            "sub_animal_lfp_aperiodic_statistics",
        ),
        ("lfp_band_power_fraction_by_animal",),
    ),
}


def _collect_recipe_inventory(out: Path) -> tuple[list[str], dict[str, str]]:
    rels: list[str] = []
    hashes: dict[str, str] = {}
    candidates = list(out.glob("*.parquet")) + list(out.glob("*.csv"))
    candidates.extend(out.glob("publication_*.json"))
    if (out / "recipe_summary.json").is_file():
        candidates.append(out / "recipe_summary.json")
    fig_dir = out / "figures"
    if fig_dir.is_dir():
        candidates.extend(p for p in fig_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".svg", ".pdf"})
    for p in sorted(candidates):
        rel = p.resolve().relative_to(out.resolve()).as_posix()
        rels.append(rel)
        hashes[rel] = full_sha256(p)
    return rels, hashes


AVAILABLE_RECIPES = (
    "evoked-psth",
    "repeated-stim",
    "phase-pharmacology",
    "phenotype-compare",
    "lfp-spectral",
)


def _concat_event_parts(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Keep the event schema for empty cohorts without coercing populated tables to object."""
    populated = [part for part in parts if not part.empty]
    if populated:
        return pd.concat(populated, ignore_index=True)
    return parts[0].iloc[:0].copy() if parts else pd.DataFrame()


def _count_label(counts: pd.Series) -> str:
    lo, hi = int(counts.min()), int(counts.max())
    return f"n={lo}" if lo == hi else f"n={lo}–{hi}"


def _render_group_box_figure(
    out_dir: Path,
    stem: str,
    animal_df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    title: str,
    y_label: str,
) -> list[str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if animal_df is None or animal_df.empty or y_col not in animal_df.columns:
        return []
    saved: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = list(dict.fromkeys(animal_df[x_col].astype(str)))
        groups = list(dict.fromkeys(animal_df["group"].astype(str))) if "group" in animal_df.columns else ["all"]
        palette = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed"]

        fig_w = min(22.0, max(5.8, 1.4 * len(labels) * max(1, len(groups) * 0.55)))
        fig, ax = plt.subplots(figsize=(fig_w, 4.2), dpi=200)
        base = np.arange(len(labels), dtype=float)
        width = 0.72 / max(1, len(groups))
        offsets = np.linspace(-0.36 + width / 2, 0.36 - width / 2, len(groups)) if len(groups) > 1 else [0.0]

        for gi, grp in enumerate(groups):
            color = palette[gi % len(palette)]
            sub_g = animal_df.loc[animal_df["group"].astype(str) == grp] if "group" in animal_df.columns else animal_df
            counts = pd.to_numeric(sub_g[y_col], errors="coerce").groupby(sub_g[x_col].astype(str)).count()
            legend = f"{grp} ({_count_label(counts.reindex(labels, fill_value=0))})"
            for li, lab in enumerate(labels):
                vals = pd.to_numeric(sub_g.loc[sub_g[x_col].astype(str) == lab, y_col], errors="coerce").dropna().to_numpy(float)
                if vals.size == 0:
                    continue
                pos = base[li] + offsets[gi]
                bp = ax.boxplot([vals], positions=[pos], widths=width * 0.8, patch_artist=True, showfliers=False)
                bp["boxes"][0].set(facecolor=color, alpha=0.22, edgecolor=color, linewidth=1.4)
                bp["medians"][0].set(color="#0f172a", linewidth=1.6)
                ax.scatter(
                    np.full(vals.size, pos),
                    vals,
                    s=36,
                    color=color,
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=3,
                    label=legend,
                )
                legend = None

        ax.axhline(0.0, color="#64748b", linestyle="--", linewidth=0.9, alpha=0.6)
        if len(labels) <= 25:
            ax.set_xticks(base)
            ax.set_xticklabels(labels, rotation=18, ha="right")
        else:
            t_idx = sorted(set(np.linspace(0, len(labels) - 1, 12, dtype=int).tolist() + [0, len(labels) - 1]))
            ax.set_xticks(base[t_idx])
            ax.set_xticklabels([labels[i] for i in t_idx], rotation=18, ha="right")
        ax.set_ylabel(y_label)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if len(groups) >= 1:
            ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        for ext in ("png", "svg"):
            target = fig_dir / f"{stem}.{ext}"
            fig.savefig(target, bbox_inches="tight", pad_inches=0.1)
            saved.append(str(target))
        plt.close(fig)
        return saved
    except Exception:
        svg_path = fig_dir / f"{stem}.svg"
        safe_title = html.escape(str(title), quote=True)
        svg_path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="520" height="90">'
            f'<rect width="100%" height="100%" fill="#f8fafc"/>'
            f'<text x="16" y="45" font-size="13">{safe_title}</text></svg>\n',
            encoding="utf-8",
        )
        return [str(svg_path)]


def _resolve_spike_trains_and_masks(
    bundle: CanonicalEphysBundle,
    rid: str,
    *,
    use_mua_fallback: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, str], str]:
    """Return `(entity_spikes, mask_key_by_entity, source_kind)` using SUA or optional MUA fallback."""
    units_df = bundle.curated_units(rid)
    trains = bundle.unit_spike_trains(rid)
    if trains or not use_mua_fallback:
        mk_map = (
            dict(zip(units_df["unit_key"].astype(str), units_df["mask_key"].astype(str)))
            if not units_df.empty and "mask_key" in units_df.columns
            else {}
        )
        return trains, mk_map, "sua"
    if hasattr(bundle, "channel_mua_spike_trains"):
        mua_trains = bundle.channel_mua_spike_trains(rid)
        if mua_trains:
            mua_sum = bundle.channel_mua_summary(rid)
            mk_map: dict[str, str] = {}
            if mua_sum is not None and not mua_sum.empty and "channel_id" in mua_sum.columns:
                for r_m in mua_sum.itertuples(index=False):
                    cid_m = str(getattr(r_m, "channel_id", "")).strip()
                    mk_m = str(getattr(r_m, "mask_key", "") or "").strip() or f"mua__{cid_m}"
                    if cid_m:
                        mk_map[cid_m] = mk_m
            for cid_k in mua_trains:
                mk_map.setdefault(str(cid_k), f"mua__{cid_k}")
            return mua_trains, mk_map, "mua_fallback"
    return {}, {}, "sua"


def _render_evoked_psth_and_delta_figure(
    out_dir: Path,
    stem: str,
    animal_df: pd.DataFrame,
    psth_df: pd.DataFrame,
    recordings_df: pd.DataFrame,
    *,
    event_name: str,
    baseline_start_s: float,
    baseline_stop_s: float,
    response_start_s: float,
    response_stop_s: float,
) -> list[str]:
    """Render a 2-panel evoked figure: group mean±SEM PSTH curve + animal-level delta boxplot."""
    t_col = "time_bin_center_s" if (psth_df is not None and "time_bin_center_s" in psth_df.columns) else "bin_center_s"
    r_col = "mean_rate_hz" if (psth_df is not None and "mean_rate_hz" in psth_df.columns) else "firing_rate_hz"
    has_psth = (
        psth_df is not None
        and not psth_df.empty
        and {"recording_id", t_col, r_col} <= set(psth_df.columns)
    )
    if not has_psth:
        return _render_group_box_figure(
            out_dir,
            stem,
            animal_df,
            x_col="analysis_label",
            y_col="delta_rate_hz",
            title=f"Event-Evoked Firing Rate Delta ({event_name}, Animal-Level)",
            y_label="Response - Baseline (Hz)",
        )
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if animal_df is None or animal_df.empty or "delta_rate_hz" not in animal_df.columns:
        return []
    saved: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rec_meta = recordings_df[["recording_id", "animal_id", "group"]].drop_duplicates("recording_id").copy()
        rec_meta["recording_id"] = rec_meta["recording_id"].astype(str).str.strip()
        ps = psth_df.copy()
        ps["recording_id"] = ps["recording_id"].astype(str).str.strip()
        ps = ps.merge(rec_meta, on="recording_id", how="left")
        ps["firing_rate_hz"] = pd.to_numeric(ps[r_col], errors="coerce")
        ps["bin_center_s"] = pd.to_numeric(ps[t_col], errors="coerce")
        rec_bin = ps.groupby(["recording_id", "animal_id", "group", "bin_center_s"], observed=True)["firing_rate_hz"].mean().reset_index()
        anim_bin = rec_bin.groupby(["animal_id", "group", "bin_center_s"], observed=True)["firing_rate_hz"].mean().reset_index()

        groups = list(dict.fromkeys(animal_df["group"].astype(str))) if "group" in animal_df.columns else ["all"]
        palette = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed"]
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.0]})

        ax_l.axvspan(baseline_start_s, baseline_stop_s, color="#cbd5e1", alpha=0.25, label="Baseline")
        ax_l.axvspan(response_start_s, response_stop_s, color="#fde68a", alpha=0.25, label="Response")
        ax_l.axvline(0.0, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.8)
        for gi, grp in enumerate(groups):
            color = palette[gi % len(palette)]
            sub_p = anim_bin.loc[anim_bin["group"].astype(str) == grp]
            if sub_p.empty:
                continue
            stat_p = (
                sub_p.groupby("bin_center_s", observed=True)["firing_rate_hz"]
                .agg(["mean", "sem", "count"])
                .reset_index()
                .sort_values("bin_center_s")
            )
            t_x = stat_p["bin_center_s"].to_numpy(float)
            m_y = stat_p["mean"].to_numpy(float)
            se_y = stat_p["sem"].to_numpy(dtype=float, na_value=np.nan)
            label = f"{grp} ({_count_label(stat_p['count'])})"
            ax_l.plot(t_x, m_y, color=color, linewidth=1.8, label=label)
            if np.isfinite(se_y).any():
                ax_l.fill_between(t_x, m_y - se_y, m_y + se_y, color=color, alpha=0.18)
        ax_l.set_xlabel("Time Relative to Event Onset (s)")
        ax_l.set_ylabel("Mean firing rate (Hz)")
        ax_l.set_title(f"PSTH ({event_name})", fontsize=10.5, fontweight="bold")
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(frameon=False, fontsize=8.0)

        labels = list(dict.fromkeys(animal_df["analysis_label"].astype(str)))
        base = np.arange(len(labels), dtype=float)
        width = 0.72 / max(1, len(groups))
        offsets = np.linspace(-0.36 + width / 2, 0.36 - width / 2, len(groups)) if len(groups) > 1 else [0.0]
        for gi, grp in enumerate(groups):
            color = palette[gi % len(palette)]
            sub_g = animal_df.loc[animal_df["group"].astype(str) == grp] if "group" in animal_df.columns else animal_df
            for li, lab in enumerate(labels):
                vals = pd.to_numeric(sub_g.loc[sub_g["analysis_label"].astype(str) == lab, "delta_rate_hz"], errors="coerce").dropna().to_numpy(float)
                if vals.size == 0:
                    continue
                pos = base[li] + offsets[gi]
                bp = ax_r.boxplot([vals], positions=[pos], widths=width * 0.8, patch_artist=True, showfliers=False)
                bp["boxes"][0].set(facecolor=color, alpha=0.22, edgecolor=color, linewidth=1.4)
                bp["medians"][0].set(color="#0f172a", linewidth=1.6)
                ax_r.scatter(np.full(vals.size, pos), vals, s=36, color=color, edgecolor="white", linewidth=0.5, zorder=3, label=grp if li == 0 else None)
        ax_r.axhline(0.0, color="#64748b", linestyle="--", linewidth=0.9, alpha=0.6)
        ax_r.set_xticks(base)
        ax_r.set_xticklabels(labels, rotation=15, ha="right")
        ax_r.set_ylabel("Response - Baseline (Hz)")
        ax_r.set_title("Animal-Level Delta", fontsize=10.5, fontweight="bold")
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        fig.text(0.5, 0.015, "All available animals per bin or label. Shading shows SEM for n ≥ 2. "
                 "Paired comparisons use complete pairs only.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.055, 1, 1))
        for ext in ("png", "svg"):
            target = fig_dir / f"{stem}.{ext}"
            fig.savefig(target, dpi=200, bbox_inches="tight")
            saved.append(str(target))
        plt.close(fig)
        return saved
    except Exception:
        return _render_group_box_figure(
            out_dir,
            stem,
            animal_df,
            x_col="analysis_label",
            y_col="delta_rate_hz",
            title=f"Event-Evoked Firing Rate Delta ({event_name}, Animal-Level)",
            y_label="Response - Baseline (Hz)",
        )


def _run_evoked_psth(
    bundle: CanonicalEphysBundle,
    out_dir: Path,
    *,
    event_name: str,
    pre_s: float,
    post_s: float,
    baseline_start_s: float,
    baseline_stop_s: float,
    response_start_s: float,
    response_stop_s: float,
    bin_s: float = 0.25,
    min_bin_valid_fraction: float = 0.20,
    min_bin_valid_s: float = 0.005,
    overlap_policy: str = "exclude",
    minimum_n_for_test: int = 6,
    seed: int = 1729,
    primary_test: str = "auto",
    use_mua_fallback: bool = False,
    inference_level: str = "animal",
) -> dict[str, Any]:
    trial_parts, sum_parts, psth_parts = [], [], []
    mua_fallback_recs: list[str] = []
    for rid in bundle.recording_ids:
        clock = ExposureClock.from_bundle(bundle, rid, domain="WBC")
        trains, mk_map, src_kind = _resolve_spike_trains_and_masks(bundle, rid, use_mua_fallback=use_mua_fallback)
        if src_kind == "mua_fallback":
            mua_fallback_recs.append(rid)
        ev_engine = EventEpochEngine(clock, overlap_policy=overlap_policy)
        tr_df, su_df, ps_df = ev_engine.measure_event_responses(
            trains,
            bundle.events,
            event_name=event_name,
            pre_s=pre_s,
            post_s=post_s,
            baseline_start_s=baseline_start_s,
            baseline_stop_s=baseline_stop_s,
            response_start_s=response_start_s,
            response_stop_s=response_stop_s,
            bin_s=bin_s,
            min_bin_valid_fraction=min_bin_valid_fraction,
            min_bin_valid_s=min_bin_valid_s,
            mask_key_by_entity=mk_map,
        )
        if use_mua_fallback or src_kind == "mua_fallback":
            ent_tag = "channel_mua" if src_kind == "mua_fallback" else "sua"
            tr_df = tr_df.assign(entity_type=ent_tag)
            su_df = su_df.assign(entity_type=ent_tag)
            ps_df = ps_df.assign(entity_type=ent_tag)
        trial_parts.append(tr_df)
        sum_parts.append(su_df)
        psth_parts.append(ps_df)

    trials_df = _concat_event_parts(trial_parts)
    unit_sum_df = _concat_event_parts(sum_parts)
    psth_df = _concat_event_parts(psth_parts)

    inf_engine = SubjectInferenceEngine(
        bundle.recordings,
        experimental_design=bundle.experimental_design,
        minimum_n_for_test=minimum_n_for_test,
        random_seed=seed,
    )
    animal_df = (
        inf_engine.aggregate_to_inference_units(unit_sum_df, label_column="event_name")
        if not unit_sum_df.empty
        else pd.DataFrame(columns=["inference_unit_id", "inference_unit_type", "group", "analysis_label", "delta_rate_hz"])
    )
    stats_df = (
        inf_engine.compare_groups(animal_df, value_column="delta_rate_hz", primary_test=primary_test)
        if not animal_df.empty
        else pd.DataFrame(columns=["analysis_label", "endpoint", "experimental_design", "primary_test", "test_status", "p_value", "fdr_q_value"])
    )

    write_table_pair(out_dir, "unit_event_trials", trials_df)
    write_table_pair(out_dir, "unit_event_summary", unit_sum_df)
    write_table_pair(out_dir, "unit_psth_curves", psth_df)
    write_table_pair(out_dir, "animal_event_summary", animal_df)
    if inference_level in {"animal", "both"}:
        write_table_pair(out_dir, "group_comparison_statistics", stats_df)

    has_sub_animal_stats = False
    if inference_level in {"sub_animal", "both"} and not unit_sum_df.empty:
        sub_df = inf_engine.aggregate_to_inference_units(unit_sum_df, label_column="event_name", level="entity")
        sub_stats_df = inf_engine.compare_groups(sub_df, value_column="delta_rate_hz", primary_test=primary_test)
        write_table_pair(out_dir, "sub_animal_event_summary", sub_df)
        write_table_pair(out_dir, "sub_animal_group_comparison_statistics", sub_stats_df)
        has_sub_animal_stats = True

    figs = _render_evoked_psth_and_delta_figure(
        out_dir,
        "evoked_delta_by_animal",
        animal_df,
        psth_df,
        bundle.recordings,
        event_name=event_name,
        baseline_start_s=baseline_start_s,
        baseline_stop_s=baseline_stop_s,
        response_start_s=response_start_s,
        response_stop_s=response_stop_s,
    )
    figs = publication.save(
        out_dir, "population", publication.population,
        psth_df, unit_sum_df, animal_df, bundle.recordings, [event_name],
        (baseline_start_s, baseline_stop_s, response_start_s, response_stop_s),
        sources=["unit_psth_curves", "unit_event_summary", "animal_event_summary"],
    ) + figs
    n_early_blanked = (
        int(trials_df["early_phasic_window_blanked"].astype("boolean").sum())
        if (not trials_df.empty and "early_phasic_window_blanked" in trials_df.columns)
        else 0
    )
    n_unique_entities = (
        int(unit_sum_df[["recording_id", "unit_key"]].drop_duplicates().shape[0])
        if (not unit_sum_df.empty and {"recording_id", "unit_key"} <= set(unit_sum_df.columns))
        else (int(unit_sum_df["unit_key"].nunique()) if not unit_sum_df.empty else 0)
    )
    mixed_sua_mua = bool(
        mua_fallback_recs and len(mua_fallback_recs) < len(bundle.recording_ids)
    )
    return {
        "recipe": "evoked-psth",
        "event_name": event_name,
        "inference_level": inference_level,
        "primary_inference_level": inference_level,
        "has_sub_animal_statistics": has_sub_animal_stats,
        "n_animals": int(animal_df["inference_unit_id"].nunique()) if not animal_df.empty else 0,
        "n_units": n_unique_entities,
        "n_early_phasic_blanked_trials": n_early_blanked,
        "mua_fallback_recordings": mua_fallback_recs,
        "mixed_sua_mua_cohort": mixed_sua_mua,
        **(
            {
                "mixed_sua_mua_warning": (
                    f"Cohort mixes curated SUA recordings and channel-level MUA fallback recordings "
                    f"({mua_fallback_recs}); interpret pooled statistics with caution."
                )
            }
            if mixed_sua_mua
            else {}
        ),
        "figures": figs,
    }


def _run_repeated_stim(
    bundle: CanonicalEphysBundle,
    out_dir: Path,
    *,
    event_name: str,
    pre_s: float,
    post_s: float,
    baseline_start_s: float,
    baseline_stop_s: float,
    response_start_s: float,
    response_stop_s: float,
    bin_s: float = 0.25,
    min_bin_valid_fraction: float = 0.20,
    min_bin_valid_s: float = 0.005,
    overlap_policy: str = "exclude",
    minimum_n_for_test: int = 6,
    seed: int = 1729,
    primary_test: str = "auto",
    use_mua_fallback: bool = False,
    inference_level: str = "animal",
) -> dict[str, Any]:
    trial_parts = []
    mua_fallback_recs: list[str] = []
    for rid in bundle.recording_ids:
        clock = ExposureClock.from_bundle(bundle, rid, domain="WBC")
        trains, mk_map, src_kind = _resolve_spike_trains_and_masks(bundle, rid, use_mua_fallback=use_mua_fallback)
        if src_kind == "mua_fallback":
            mua_fallback_recs.append(rid)
        ev_engine = EventEpochEngine(clock, overlap_policy=overlap_policy)
        tr_df, _, _ = ev_engine.measure_event_responses(
            trains,
            bundle.events,
            event_name=event_name,
            pre_s=pre_s,
            post_s=post_s,
            baseline_start_s=baseline_start_s,
            baseline_stop_s=baseline_stop_s,
            response_start_s=response_start_s,
            response_stop_s=response_stop_s,
            bin_s=bin_s,
            min_bin_valid_fraction=min_bin_valid_fraction,
            min_bin_valid_s=min_bin_valid_s,
            mask_key_by_entity=mk_map,
        )
        if use_mua_fallback or src_kind == "mua_fallback":
            ent_tag = "channel_mua" if src_kind == "mua_fallback" else "sua"
            tr_df = tr_df.assign(entity_type=ent_tag)
        trial_parts.append(tr_df)

    trials_df = _concat_event_parts(trial_parts)
    if not trials_df.empty:
        trials_df["trial_label"] = trials_df["trial_index"].map(lambda i: f"trial_{int(i) + 1:02d}")
    inf_engine = SubjectInferenceEngine(
        bundle.recordings,
        experimental_design=bundle.experimental_design,
        minimum_n_for_test=minimum_n_for_test,
        random_seed=seed,
    )
    animal_trial_df = (
        inf_engine.aggregate_to_inference_units(trials_df, label_column="trial_label")
        if not trials_df.empty
        else pd.DataFrame(columns=["inference_unit_id", "inference_unit_type", "group", "analysis_label", "delta_rate_hz"])
    )
    if not animal_trial_df.empty:
        ord_idx = sorted(
            range(len(animal_trial_df)),
            key=lambda idx: (
                trial_label_sort_key(animal_trial_df["analysis_label"].iat[idx]),
                str(animal_trial_df["group"].iat[idx]),
                str(animal_trial_df["inference_unit_id"].iat[idx]),
            ),
        )
        animal_trial_df = animal_trial_df.iloc[ord_idx].reset_index(drop=True)
    stats_df = (
        inf_engine.compare_groups(animal_trial_df, value_column="delta_rate_hz", primary_test=primary_test)
        if not animal_trial_df.empty
        else pd.DataFrame(columns=["analysis_label", "endpoint", "experimental_design", "primary_test", "test_status", "p_value", "fdr_q_value"])
    )
    omnibus_df = (
        inf_engine.repeated_factor_omnibus(animal_trial_df, value_column="delta_rate_hz")
        if not animal_trial_df.empty
        else pd.DataFrame(columns=["endpoint", "experimental_design", "primary_test", "test_status", "statistic", "p_value"])
    )
    unit_slopes_df = compute_unit_adaptation_slopes(trials_df)
    animal_slopes_df = (
        inf_engine.aggregate_to_inference_units(unit_slopes_df, label_column="analysis_scope")
        if not unit_slopes_df.empty
        else pd.DataFrame(
            columns=[
                "inference_unit_id",
                "inference_unit_type",
                "group",
                "analysis_label",
                "adaptation_slope_hz_per_trial",
            ]
        )
    )
    slope_stats_df = (
        inf_engine.compare_groups(
            animal_slopes_df, value_column="adaptation_slope_hz_per_trial", primary_test=primary_test
        )
        if not animal_slopes_df.empty
        else pd.DataFrame(
            columns=[
                "analysis_label",
                "endpoint",
                "experimental_design",
                "primary_test",
                "test_status",
                "p_value",
                "fdr_q_value",
            ]
        )
    )
    write_table_pair(out_dir, "unit_repeated_trials", trials_df)
    write_table_pair(out_dir, "animal_trial_trajectory", animal_trial_df)
    write_table_pair(out_dir, "unit_adaptation_slopes", unit_slopes_df)
    write_table_pair(out_dir, "animal_adaptation_slopes", animal_slopes_df)
    if inference_level in {"animal", "both"}:
        write_table_pair(out_dir, "group_by_trial_statistics", stats_df)
        write_table_pair(out_dir, "group_x_trial_omnibus", omnibus_df)
        write_table_pair(out_dir, "adaptation_slope_statistics", slope_stats_df)
    has_sub_animal_stats = False
    if inference_level in {"sub_animal", "both"} and not trials_df.empty:
        sub_trial_df = inf_engine.aggregate_to_inference_units(trials_df, label_column="trial_label", level="entity")
        sub_stats_df = inf_engine.compare_groups(sub_trial_df, value_column="delta_rate_hz", primary_test=primary_test)
        write_table_pair(out_dir, "sub_animal_trial_trajectory", sub_trial_df)
        write_table_pair(out_dir, "sub_animal_group_by_trial_statistics", sub_stats_df)
        has_sub_animal_stats = True
    figs = _render_group_box_figure(
        out_dir,
        "repeated_stim_by_trial",
        animal_trial_df,
        x_col="analysis_label",
        y_col="delta_rate_hz",
        title=f"Repeated-Stimulus Sensitization / Habituation ({event_name})",
        y_label="Response - Baseline (Hz)",
    )
    figs = publication.save(
        out_dir, "adaptation", publication.adaptation,
        trials_df, animal_trial_df, unit_slopes_df, bundle.recordings, event_name,
        sources=["unit_repeated_trials", "animal_trial_trajectory", "unit_adaptation_slopes"],
    ) + figs
    mixed_sua_mua_rep = bool(
        mua_fallback_recs and len(mua_fallback_recs) < len(bundle.recording_ids)
    )
    return {
        "recipe": "repeated-stim",
        "event_name": event_name,
        "inference_level": inference_level,
        "primary_inference_level": inference_level,
        "has_sub_animal_statistics": has_sub_animal_stats,
        "has_adaptation_slopes": not animal_slopes_df.empty,
        "n_trials_max": int(trials_df["trial_index"].max() + 1) if not trials_df.empty else 0,
        "mua_fallback_recordings": mua_fallback_recs,
        "mixed_sua_mua_cohort": mixed_sua_mua_rep,
        **(
            {
                "mixed_sua_mua_warning": (
                    f"Cohort mixes curated SUA recordings and channel-level MUA fallback recordings "
                    f"({mua_fallback_recs}); interpret pooled statistics with caution."
                )
            }
            if mixed_sua_mua_rep
            else {}
        ),
        "figures": figs,
    }


def _run_phase_pharmacology(
    bundle: CanonicalEphysBundle,
    out_dir: Path,
    *,
    baseline_phase: str | None = None,
    treatment_phase: str | None = None,
    vehicle_arm: str | None = None,
    treatment_arm: str | None = None,
    minimum_n_for_test: int = 6,
    seed: int = 1729,
    primary_test: str = "auto",
    epoch_min_valid_fraction: float = 0.25,
    use_mua_fallback: bool = False,
    inference_level: str = "animal",
) -> dict[str, Any]:
    if bundle.epochs.empty:
        raise ValueError("Recipe 'phase-pharmacology' requires epochs.csv in the locked bundle.")
    phases = resolve_ordered_epoch_phases(
        bundle.epochs,
        baseline_phase=baseline_phase,
        treatment_phase=treatment_phase,
    )
    parts = []
    zero_sua_recs: list[str] = []
    mua_fallback_recs: list[str] = []
    for rid in bundle.recording_ids:
        clock = ExposureClock.from_bundle(bundle, rid, domain="WBC")
        trains, mk_map, src_kind = _resolve_spike_trains_and_masks(bundle, rid, use_mua_fallback=use_mua_fallback)
        rec_ep = bundle.epochs.loc[bundle.epochs["recording_id"].astype(str) == rid].sort_values("start_s").copy()
        if rec_ep.empty:
            continue
        if not bundle.unit_spike_trains(rid):
            zero_sua_recs.append(rid)
        if src_kind == "mua_fallback":
            mua_fallback_recs.append(rid)
        measured = clock.measure_spike_trains(
            trains,
            rec_ep,
            window_id_column="epoch_id" if "epoch_id" in rec_ep.columns else "window_id",
            mask_key_by_entity=mk_map,
            min_valid_fraction=epoch_min_valid_fraction,
        )
        if use_mua_fallback or src_kind == "mua_fallback":
            ent_tag = "channel_mua" if src_kind == "mua_fallback" else "sua"
            measured = measured.assign(entity_type=ent_tag)
        parts.append(measured)

    non_empty_parts = [p for p in parts if not p.empty]
    unit_phase_df = pd.concat(non_empty_parts, ignore_index=True) if non_empty_parts else (parts[0] if parts else pd.DataFrame(columns=["recording_id", "unit_key", "epoch_id", "phase", "firing_rate_hz"]))
    inf_engine = SubjectInferenceEngine(
        bundle.recordings,
        experimental_design=bundle.experimental_design,
        minimum_n_for_test=minimum_n_for_test,
        random_seed=seed,
    )
    animal_phase_df = (
        inf_engine.aggregate_to_inference_units(unit_phase_df, label_column="phase")
        if not unit_phase_df.empty
        else pd.DataFrame(columns=["inference_unit_id", "inference_unit_type", "group", "analysis_label", "firing_rate_hz"])
    )
    contrasts = [(phases[0], p) for p in phases[1:]] if len(phases) >= 2 else []
    pt_ph = str(primary_test or "auto").strip().lower()
    if pt_ph in {"parametric", "paired_t"}:
        paired_pt = "paired_t"
    elif pt_ph in {"auto", "nonparametric", "wilcoxon_paired"}:
        paired_pt = "wilcoxon_paired"
    else:
        raise ValueError(
            f"Unsupported primary_test={primary_test!r} for phase-pharmacology paired contrasts; "
            "expected 'auto', 'parametric', 'nonparametric', 'paired_t', or 'wilcoxon_paired'."
        )
    paired_df = (
        inf_engine.paired_contrasts(animal_phase_df, contrasts, value_column="firing_rate_hz", primary_test=paired_pt)
        if (contrasts and not animal_phase_df.empty)
        else pd.DataFrame(columns=["group", "contrast", "endpoint", "n_pairs", "mean_paired_delta", "median_paired_delta", "p_value", "fdr_q_value", "test_status"])
    )
    burst_stats_df = (
        inf_engine.paired_contrasts(animal_phase_df, contrasts, value_column="burst_rate_per_min", primary_test=paired_pt)
        if (
            contrasts
            and not animal_phase_df.empty
            and "burst_rate_per_min" in animal_phase_df.columns
            and pd.to_numeric(animal_phase_df["burst_rate_per_min"], errors="coerce").notna().any()
        )
        else pd.DataFrame()
    )
    omnibus_df = (
        inf_engine.repeated_factor_omnibus(animal_phase_df, value_column="firing_rate_hz")
        if not animal_phase_df.empty
        else pd.DataFrame(columns=["endpoint", "experimental_design", "primary_test", "test_status", "statistic", "p_value"])
    )
    did_df = pd.DataFrame()
    if vehicle_arm and treatment_arm and len(phases) >= 2 and not animal_phase_df.empty:
        did_df = inf_engine.difference_in_differences(
            animal_phase_df,
            pre_label=phases[0],
            post_label=phases[1],
            value_column="firing_rate_hz",
            vehicle_arm=vehicle_arm,
            treatment_arm=treatment_arm,
        )

    write_table_pair(out_dir, "unit_phase_rates", unit_phase_df)
    write_table_pair(out_dir, "animal_phase_summary", animal_phase_df)
    if inference_level in {"animal", "both"}:
        write_table_pair(out_dir, "paired_phase_contrasts", paired_df)
        if not burst_stats_df.empty:
            write_table_pair(out_dir, "burst_rate_statistics", burst_stats_df)
        write_table_pair(out_dir, "group_x_phase_omnibus", omnibus_df)
        if not did_df.empty:
            write_table_pair(out_dir, "vehicle_did_statistics", did_df)
    has_sub_animal_stats = False
    if inference_level in {"sub_animal", "both"} and not unit_phase_df.empty:
        sub_phase_df = inf_engine.aggregate_to_inference_units(unit_phase_df, label_column="phase", level="entity")
        write_table_pair(out_dir, "sub_animal_phase_summary", sub_phase_df)
        if contrasts:
            sub_paired_df = inf_engine.paired_contrasts(
                sub_phase_df, contrasts, value_column="firing_rate_hz", primary_test=paired_pt
            )
            write_table_pair(out_dir, "sub_animal_paired_phase_contrasts", sub_paired_df)
        has_sub_animal_stats = True
    figs = _render_group_box_figure(
        out_dir,
        "phase_pharmacology_rates",
        animal_phase_df,
        x_col="analysis_label",
        y_col="firing_rate_hz",
        title="Phase Firing Rate Across Biological Replicates",
        y_label="Firing Rate (Hz)",
    )
    figs = publication.save(
        out_dir, "phases", publication.phases,
        unit_phase_df, animal_phase_df, phases,
        sources=["unit_phase_rates", "animal_phase_summary"],
    ) + figs
    return {
        "recipe": "phase-pharmacology",
        "inference_level": inference_level,
        "primary_inference_level": inference_level,
        "has_sub_animal_statistics": has_sub_animal_stats,
        "has_burst_rate_statistics": bool(inference_level in {"animal", "both"} and not burst_stats_df.empty),
        "phases": phases,
        "baseline_phase": phases[0] if phases else None,
        "treatment_phase": phases[1] if len(phases) >= 2 else None,
        "vehicle_arm": vehicle_arm,
        "treatment_arm": treatment_arm,
        "has_vehicle_did": bool(inference_level in {"animal", "both"} and not did_df.empty),
        "zero_sua_recordings": zero_sua_recs,
        "mua_fallback_recordings": mua_fallback_recs,
        "figures": figs,
    }


def _run_phenotype_compare(
    bundle: CanonicalEphysBundle,
    out_dir: Path,
    *,
    minimum_n_for_test: int = 6,
    seed: int = 1729,
    primary_test: str = "auto",
    event_name: str | None = None,
    pre_s: float = 5.0,
    post_s: float = 5.0,
    baseline_start_s: float = -5.0,
    baseline_stop_s: float = 0.0,
    response_start_s: float = 0.0,
    response_stop_s: float = 5.0,
    bin_s: float = 0.25,
    overlap_policy: str = "exclude",
    inference_level: str = "animal",
) -> dict[str, Any]:
    unit_parts = [bundle.curated_units(rid) for rid in bundle.recording_ids]
    units_all = pd.concat([d for d in unit_parts if not d.empty], ignore_index=True) if unit_parts else pd.DataFrame()
    if units_all.empty:
        raise ValueError("No curated SUA units available in bundle for phenotype-compare.")

    tax = PhenotypeTaxonomyEngine(random_seed=seed)
    assigned_df, diag_df, meta = tax.fit_waveform_strata(units_all, recordings_df=bundle.recordings)
    assigned_df = tax.annotate_exploratory_rs_fs(assigned_df)
    n_excluded_quality = int(
        assigned_df["waveform_cluster"].astype(str).isin({"waveform_invalid", "waveform_ambiguous"}).sum()
    )

    inf_engine = SubjectInferenceEngine(
        bundle.recordings,
        experimental_design=bundle.experimental_design,
        minimum_n_for_test=minimum_n_for_test,
        random_seed=seed,
    )
    # FIX (P0): Complete animal x waveform_cluster grid preserving 0.0% animals
    # while excluding waveform_invalid / waveform_ambiguous quality sentinels from biological denominators!
    comp_df = inf_engine.aggregate_composition(assigned_df, cluster_column="waveform_cluster")
    comp_stats = inf_engine.compare_groups(comp_df, value_column="cluster_fraction", primary_test=primary_test)

    write_table_pair(out_dir, "unit_waveform_phenotypes", assigned_df)
    write_table_pair(
        out_dir,
        "waveform_clustering_diagnostics",
        diag_df,
        default_columns=[
            "k",
            "min_cluster_size",
            "bic_improvement_over_k1",
            "silhouette",
            "subsample_ari",
            "leave_one_animal_out_ari",
            "ward_agreement_ari",
            "accepted",
        ],
    )
    write_table_pair(out_dir, "animal_phenotype_composition", comp_df)
    if inference_level in {"animal", "both"}:
        write_table_pair(out_dir, "phenotype_composition_statistics", comp_stats)

    # Per-stratum evoked reactivity when bundle.events is present
    has_evoked_reactivity = False
    has_sub_animal_stats = False
    analyzed_event_name: str | None = None
    evoked_reactivity_error: str | None = None
    if not bundle.events.empty and "event_name" in bundle.events.columns:
        avail_evs = sorted(set(bundle.events["event_name"].fillna("").astype(str).str.strip()) - {""})
        target_ev = event_name if (event_name and event_name in avail_evs) else (avail_evs[0] if avail_evs else None)
        analyzed_event_name = target_ev
        if target_ev:
            try:
                ev_sum_parts = []
                for rid in bundle.recording_ids:
                    clock = ExposureClock.from_bundle(bundle, rid, domain="WBC")
                    trains, mk_map, _ = _resolve_spike_trains_and_masks(bundle, rid, use_mua_fallback=False)
                    if not trains:
                        continue
                    ev_eng = EventEpochEngine(clock, overlap_policy=overlap_policy)
                    _, su_df, _ = ev_eng.measure_event_responses(
                        trains,
                        bundle.events,
                        event_name=target_ev,
                        pre_s=pre_s,
                        post_s=post_s,
                        baseline_start_s=baseline_start_s,
                        baseline_stop_s=baseline_stop_s,
                        response_start_s=response_start_s,
                        response_stop_s=response_stop_s,
                        bin_s=bin_s,
                        mask_key_by_entity=mk_map,
                    )
                    if not su_df.empty:
                        ev_sum_parts.append(su_df)
                if ev_sum_parts:
                    ev_sum_all = pd.concat(ev_sum_parts, ignore_index=True)
                    cl_map = assigned_df[["recording_id", "unit_key", "waveform_cluster"]].drop_duplicates(["recording_id", "unit_key"])
                    strat_ev = ev_sum_all.merge(cl_map, on=["recording_id", "unit_key"], how="inner")
                    strat_ev = strat_ev.loc[~strat_ev["waveform_cluster"].astype(str).isin({"waveform_invalid", "waveform_ambiguous"})].copy()
                    if not strat_ev.empty and "delta_rate_hz" in strat_ev.columns and strat_ev["delta_rate_hz"].notna().any():
                        anim_react = inf_engine.aggregate_to_inference_units(strat_ev, label_column="waveform_cluster")
                        react_stats = inf_engine.compare_groups(
                            anim_react, value_column="delta_rate_hz", primary_test=primary_test
                        )
                        write_table_pair(out_dir, "animal_phenotype_evoked_reactivity", anim_react)
                        if inference_level in {"animal", "both"}:
                            write_table_pair(out_dir, "phenotype_evoked_reactivity_statistics", react_stats)
                        has_evoked_reactivity = True
                        if inference_level in {"sub_animal", "both"}:
                            sub_react = inf_engine.aggregate_to_inference_units(
                                strat_ev, label_column="waveform_cluster", level="entity"
                            )
                            sub_react_stats = inf_engine.compare_groups(
                                sub_react, value_column="delta_rate_hz", primary_test=primary_test
                            )
                            write_table_pair(out_dir, "sub_animal_phenotype_evoked_reactivity", sub_react)
                            write_table_pair(out_dir, "sub_animal_phenotype_reactivity_statistics", sub_react_stats)
                            has_sub_animal_stats = True
            except Exception as exc:
                evoked_reactivity_error = str(exc)

    figs = _render_group_box_figure(
        out_dir,
        "waveform_phenotype_composition",
        comp_df,
        x_col="analysis_label",
        y_col="cluster_fraction",
        title="Waveform Phenotype Composition (0%-Preserving Animal Fractions)",
        y_label="Fraction of Curated Units per Animal",
    )
    figs = publication.save(
        out_dir, "phenotype", publication.phenotype,
        assigned_df, comp_df,
        sources=["unit_waveform_phenotypes", "animal_phenotype_composition"],
    ) + figs
    out_summary = {
        "recipe": "phenotype-compare",
        "inference_level": inference_level,
        "primary_inference_level": inference_level,
        "analyzed_event_name": analyzed_event_name,
        "has_evoked_reactivity": has_evoked_reactivity,
        "has_sub_animal_statistics": has_sub_animal_stats,
        **meta,
        "n_excluded_quality_units": n_excluded_quality,
        "figures": figs,
    }
    if evoked_reactivity_error:
        out_summary["evoked_reactivity_error"] = evoked_reactivity_error
    return out_summary


def _resolve_lfp_region_lookup(
    regions_df: pd.DataFrame, *, allow_wbc_fallback: bool
) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    per_rec: dict[tuple[str, str], str] = {}
    glob: dict[str, str] = {}
    if regions_df is None or regions_df.empty or not {"channel_id", "region"} <= set(regions_df.columns):
        return per_rec, glob
    order = ["WBC", "", "LFP"] if allow_wbc_fallback else ["", "LFP"]
    df = regions_df.copy()
    df["_s"] = df["stream_id"].fillna("").astype(str).str.strip().str.upper() if "stream_id" in df.columns else ""
    for s_pref in order:
        for row in df.loc[df["_s"] == s_pref].itertuples(index=False):
            cid = str(row.channel_id).strip()
            reg = str(row.region).strip()
            rid = str(getattr(row, "recording_id", "") or "").strip() if hasattr(row, "recording_id") else ""
            if rid.lower() == "nan":
                rid = ""
            if not cid or not reg:
                continue
            if rid:
                per_rec[(rid, cid)] = reg
            else:
                glob[cid] = reg
    return per_rec, glob


def _resolve_lfp_channel_region(
    bundle: CanonicalEphysBundle,
    rid: str,
    cid: str,
    lfp_strict: tuple[dict[tuple[str, str], str], dict[str, str]],
    lfp_wbc: tuple[dict[tuple[str, str], str], dict[str, str]],
) -> str:
    rid_s = str(rid).strip()
    cid_s = str(cid).strip()
    pr_m, gl_m = lfp_wbc if bundle.lfp_source_domain(rid_s) == "WBC" else lfp_strict
    direct = pr_m.get((rid_s, cid_s), gl_m.get(cid_s, ""))
    if direct:
        return direct
    if "-" in cid_s:
        known = {c for (r, c) in pr_m.keys() if r == rid_s} | set(gl_m.keys())
        for idx_c, ch in enumerate(cid_s):
            if ch == "-":
                left, right = cid_s[:idx_c].strip(), cid_s[idx_c + 1 :].strip()
                if left and right and (left in known or right in known):
                    rl = pr_m.get((rid_s, left), gl_m.get(left, ""))
                    rr = pr_m.get((rid_s, right), gl_m.get(right, ""))
                    if rl and rl == rr:
                        return rl
                    return "unmapped"
    return "unmapped"


def _run_lfp_spectral(
    bundle: CanonicalEphysBundle,
    out_dir: Path,
    *,
    minimum_n_for_test: int = 6,
    seed: int = 1729,
    primary_test: str = "auto",
    inference_level: str = "animal",
) -> dict[str, Any]:
    bp_parts = []
    ap_parts = []
    ep_bp_parts = []
    for rid in bundle.recording_ids:
        bp = bundle.lfp_band_power(rid)
        if bp is not None and not bp.empty:
            bp_parts.append(bp)
        ap = bundle.lfp_aperiodic(rid)
        if ap is not None and not ap.empty:
            ap_parts.append(ap)
        if hasattr(bundle, "lfp_epoch_band_power"):
            ep_bp = bundle.lfp_epoch_band_power(rid)
            if ep_bp is not None and not ep_bp.empty:
                ep_bp_parts.append(ep_bp)
    if not bp_parts:
        raise ValueError("No LFP band-power tables found in locked bundle.")
    bp_all = pd.concat(bp_parts, ignore_index=True)
    inf_engine = SubjectInferenceEngine(
        bundle.recordings,
        experimental_design=bundle.experimental_design,
        minimum_n_for_test=minimum_n_for_test,
        random_seed=seed,
    )
    animal_bp = inf_engine.aggregate_to_inference_units(bp_all, label_column="band")
    bp_stats = inf_engine.compare_groups(animal_bp, value_column="band_power_fraction", primary_test=primary_test)

    write_table_pair(out_dir, "lfp_band_power_channels", bp_all)
    write_table_pair(out_dir, "lfp_band_power_animal", animal_bp)
    if inference_level in {"animal", "both"}:
        write_table_pair(out_dir, "lfp_band_power_statistics", bp_stats)

    has_sub_animal_stats = False
    if inference_level in {"sub_animal", "both"} and not bp_all.empty:
        sub_bp = inf_engine.aggregate_to_inference_units(bp_all, label_column="band", level="entity")
        sub_bp_val = "band_power_fraction" if sub_bp["band_power_fraction"].notna().any() else "band_power"
        sub_bp_stats = inf_engine.compare_groups(sub_bp, value_column=sub_bp_val, primary_test=primary_test)
        write_table_pair(out_dir, "sub_animal_lfp_band_power_summary", sub_bp)
        write_table_pair(out_dir, "sub_animal_lfp_band_power_statistics", sub_bp_stats)
        has_sub_animal_stats = True

    # For low-fs recordings (Nyquist < 100 Hz) where 1-100 Hz fraction is NaN, also emit absolute/covered-range stats
    if inference_level in {"animal", "both"} and animal_bp["band_power_fraction"].isna().all() and "band_power" in animal_bp.columns:
        alt_col = "covered_band_power_fraction" if ("covered_band_power_fraction" in animal_bp.columns and animal_bp["covered_band_power_fraction"].notna().any()) else "band_power"
        bp_abs_stats = inf_engine.compare_groups(animal_bp, value_column=alt_col, primary_test=primary_test)
        write_table_pair(out_dir, "lfp_band_power_abs_statistics", bp_abs_stats)

    has_region_lfp = False
    if not bundle.regions.empty and {"recording_id", "channel_id", "band"} <= set(bp_all.columns):
        lfp_strict = _resolve_lfp_region_lookup(bundle.regions, allow_wbc_fallback=False)
        lfp_wbc = _resolve_lfp_region_lookup(bundle.regions, allow_wbc_fallback=True)
        bp_reg_df = bp_all.copy()
        bp_reg_df["region"] = [
            _resolve_lfp_channel_region(bundle, r_v, c_v, lfp_strict, lfp_wbc)
            for r_v, c_v in zip(bp_reg_df["recording_id"].astype(str), bp_reg_df["channel_id"].astype(str))
        ]
        if any(r != "unmapped" for r in bp_reg_df["region"].tolist()):
            bp_reg_df = bp_reg_df.loc[bp_reg_df["region"].astype(str) != "unmapped"].copy()
            bp_reg_df["region_band"] = bp_reg_df["region"].astype(str) + "__" + bp_reg_df["band"].astype(str)
            anim_reg_bp = inf_engine.aggregate_to_inference_units(bp_reg_df, label_column="region_band")
            write_table_pair(out_dir, "animal_lfp_region_bands", anim_reg_bp)
            if inference_level in {"animal", "both"}:
                reg_bp_stats = inf_engine.compare_groups(
                    anim_reg_bp, value_column="band_power_fraction", primary_test=primary_test
                )
                write_table_pair(out_dir, "lfp_region_band_statistics", reg_bp_stats)
            has_region_lfp = True

    if ap_parts:
        from ..lfp import resolve_aperiodic_fit_labels

        ap_all = pd.concat(ap_parts, ignore_index=True)
        ap_all["aperiodic_fit_range"] = resolve_aperiodic_fit_labels(ap_all, bundle=bundle)
        # Stratify by actual measured fit range so 1-32 Hz fits are NEVER mislabeled `aperiodic_1_45Hz`
        # and heterogeneous fit ranges across recordings are NEVER pooled into one group comparison!
        animal_ap = inf_engine.aggregate_to_inference_units(ap_all, label_column="aperiodic_fit_range")
        ap_stats = inf_engine.compare_groups(animal_ap, value_column="aperiodic_exponent", primary_test=primary_test)
        write_table_pair(out_dir, "lfp_aperiodic_animal", animal_ap)
        if inference_level in {"animal", "both"}:
            write_table_pair(out_dir, "lfp_aperiodic_statistics", ap_stats)
        if inference_level in {"sub_animal", "both"} and not ap_all.empty:
            sub_ap = inf_engine.aggregate_to_inference_units(ap_all, label_column="aperiodic_fit_range", level="entity")
            sub_ap_stats = inf_engine.compare_groups(
                sub_ap, value_column="aperiodic_exponent", primary_test=primary_test
            )
            write_table_pair(out_dir, "sub_animal_lfp_aperiodic_summary", sub_ap)
            write_table_pair(out_dir, "sub_animal_lfp_aperiodic_statistics", sub_ap_stats)
            has_sub_animal_stats = True

    has_epoch_lfp = False
    if ep_bp_parts:
        ep_bp_all = pd.concat(ep_bp_parts, ignore_index=True)
        if {"phase", "band"} <= set(ep_bp_all.columns) and not ep_bp_all.empty:
            ep_bp_all["phase_band"] = ep_bp_all["phase"].astype(str) + "__" + ep_bp_all["band"].astype(str)
            ep_val_col = "band_power_fraction" if ep_bp_all["band_power_fraction"].notna().any() else "band_power"
            animal_ep_bp = inf_engine.aggregate_to_inference_units(ep_bp_all, label_column="phase_band")
            ep_bp_stats = inf_engine.compare_groups(animal_ep_bp, value_column=ep_val_col, primary_test=primary_test)
            write_table_pair(out_dir, "lfp_epoch_band_power_animal", animal_ep_bp)
            if inference_level in {"animal", "both"}:
                write_table_pair(out_dir, "lfp_epoch_band_power_statistics", ep_bp_stats)
            has_epoch_lfp = True

    plot_y = "band_power_fraction" if animal_bp["band_power_fraction"].notna().any() else "band_power"
    figs = _render_group_box_figure(
        out_dir,
        "lfp_band_power_fraction_by_animal",
        animal_bp,
        x_col="analysis_label",
        y_col=plot_y,
        title="LFP Relative Band Power (Animal-Level)",
        y_label="Relative Band Power Fraction" if plot_y == "band_power_fraction" else "Band Power (uV^2)",
    )
    figs = publication.save(
        out_dir, "spectral", publication.spectral,
        animal_bp,
        sources=["lfp_band_power_animal"],
    ) + figs
    return {
        "recipe": "lfp-spectral",
        "inference_level": inference_level,
        "primary_inference_level": inference_level,
        "has_sub_animal_statistics": has_sub_animal_stats,
        "has_region_lfp": has_region_lfp,
        "n_bands": int(animal_bp["analysis_label"].nunique()),
        "has_epoch_lfp": has_epoch_lfp,
        "figures": figs,
    }


def run_standard_recipe(
    derivatives: str | Path,
    recipe: str,
    *,
    output_dir: str | Path | None = None,
    event_name: str | None = None,
    pre_s: float = 5.0,
    post_s: float = 5.0,
    baseline_start_s: float = -5.0,
    baseline_stop_s: float = 0.0,
    response_start_s: float = 0.0,
    response_stop_s: float = 5.0,
    bin_s: float = 0.25,
    overlap_policy: str = "exclude",
    baseline_phase: str | None = None,
    treatment_phase: str | None = None,
    vehicle_arm: str | None = None,
    treatment_arm: str | None = None,
    minimum_n_for_test: int = 6,
    seed: int = 1729,
    primary_test: str = "auto",
    min_bin_valid_fraction: float = 0.20,
    min_bin_valid_s: float = 0.005,
    epoch_min_valid_fraction: float = 0.25,
    use_mua_fallback: bool = False,
    inference_level: str = "animal",
) -> dict[str, Any]:
    """Execute a built-in downstream recipe strictly from locked `CanonicalEphysBundle`."""
    rec_name = str(recipe).strip().lower()
    if rec_name not in AVAILABLE_RECIPES:
        raise ValueError(f"Unknown recipe {recipe!r}; expected one of {AVAILABLE_RECIPES}")
    inf_lvl = str(inference_level or "animal").strip().lower()
    if inf_lvl in {"entity", "unit", "channel"}:
        inf_lvl = "sub_animal"
    if inf_lvl not in {"animal", "sub_animal", "both"}:
        raise ValueError(f"Unknown inference_level={inference_level!r}; expected 'animal', 'sub_animal', or 'both'.")

    bundle = load_canonical_bundle(derivatives, verify_hashes=True)
    final_out = Path(output_dir).expanduser().resolve() if output_dir else (bundle.derivatives / "recipes" / safe_slug(rec_name))

    avail_ev = (
        sorted(set(bundle.events["event_name"].fillna("").astype(str).str.strip()) - {""})
        if (not bundle.events.empty and "event_name" in bundle.events.columns)
        else []
    )
    resolved_ev: str | None = None
    if event_name is not None:
        req_ev = str(event_name).strip()
        if not req_ev or req_ev not in avail_ev:
            raise ValueError(
                f"Requested event_name={event_name!r} not found in locked bundle.events (available: {avail_ev})."
            )
        resolved_ev = req_ev
    elif rec_name in {"evoked-psth", "repeated-stim"}:
        if not avail_ev:
            raise ValueError(f"Recipe {rec_name!r} requires non-empty events in locked bundle.events.")
        if len(avail_ev) > 1:
            raise ValueError(
                f"Locked bundle.events contains multiple event names {avail_ev}; pass explicit --event-name for {rec_name!r}."
            )
        resolved_ev = avail_ev[0]

    if bool(vehicle_arm) != bool(treatment_arm):
        raise ValueError("Pass both --vehicle-arm and --treatment-arm together (or omit both).")
    norm_v_arm = str(vehicle_arm).strip() if vehicle_arm else None
    norm_t_arm = str(treatment_arm).strip() if treatment_arm else None
    if norm_v_arm and norm_t_arm:
        known_groups = sorted(set(bundle.recordings["group"].fillna("").astype(str).str.strip()) - {""})
        for arm_flag, arm_val in (("--vehicle-arm", norm_v_arm), ("--treatment-arm", norm_t_arm)):
            if arm_val not in known_groups:
                raise ValueError(
                    f"Requested {arm_flag}={arm_val!r} not found in locked bundle.recordings['group'] (available: {known_groups})."
                )
        if norm_v_arm == norm_t_arm:
            raise ValueError(f"--vehicle-arm and --treatment-arm must be distinct; both were {norm_v_arm!r}.")

    with staged_output_transaction(
        final_out,
        manifest_name=run_manifest_path(final_out).name,
        legacy_owned_files=_RECIPE_LEGACY_OWNED_FILES.get(rec_name, ()),
    ) as stage_out:
        if rec_name == "evoked-psth":
            if not resolved_ev:
                raise ValueError("Recipe 'evoked-psth' requires events and --event-name.")
            summary = _run_evoked_psth(
                bundle, stage_out, event_name=resolved_ev, pre_s=pre_s, post_s=post_s,
                baseline_start_s=baseline_start_s, baseline_stop_s=baseline_stop_s,
                response_start_s=response_start_s, response_stop_s=response_stop_s,
                bin_s=bin_s, min_bin_valid_fraction=min_bin_valid_fraction, min_bin_valid_s=min_bin_valid_s,
                overlap_policy=overlap_policy, minimum_n_for_test=minimum_n_for_test,
                seed=seed, primary_test=primary_test,
                use_mua_fallback=use_mua_fallback, inference_level=inf_lvl,
            )
        elif rec_name == "repeated-stim":
            if not resolved_ev:
                raise ValueError("Recipe 'repeated-stim' requires events and --event-name.")
            summary = _run_repeated_stim(
                bundle, stage_out, event_name=resolved_ev, pre_s=pre_s, post_s=post_s,
                baseline_start_s=baseline_start_s, baseline_stop_s=baseline_stop_s,
                response_start_s=response_start_s, response_stop_s=response_stop_s,
                bin_s=bin_s, min_bin_valid_fraction=min_bin_valid_fraction, min_bin_valid_s=min_bin_valid_s,
                overlap_policy=overlap_policy, minimum_n_for_test=minimum_n_for_test,
                seed=seed, primary_test=primary_test,
                use_mua_fallback=use_mua_fallback, inference_level=inf_lvl,
            )
        elif rec_name == "phase-pharmacology":
            summary = _run_phase_pharmacology(
                bundle,
                stage_out,
                baseline_phase=baseline_phase,
                treatment_phase=treatment_phase,
                vehicle_arm=norm_v_arm,
                treatment_arm=norm_t_arm,
                minimum_n_for_test=minimum_n_for_test,
                seed=seed,
                primary_test=primary_test,
                epoch_min_valid_fraction=epoch_min_valid_fraction,
                use_mua_fallback=use_mua_fallback,
                inference_level=inf_lvl,
            )
        elif rec_name == "phenotype-compare":
            summary = _run_phenotype_compare(
                bundle,
                stage_out,
                minimum_n_for_test=minimum_n_for_test,
                seed=seed,
                primary_test=primary_test,
                event_name=resolved_ev,
                pre_s=pre_s,
                post_s=post_s,
                baseline_start_s=baseline_start_s,
                baseline_stop_s=baseline_stop_s,
                response_start_s=response_start_s,
                response_stop_s=response_stop_s,
                bin_s=bin_s,
                overlap_policy=overlap_policy,
                inference_level=inf_lvl,
            )
        else:
            summary = _run_lfp_spectral(
                bundle,
                stage_out,
                minimum_n_for_test=minimum_n_for_test,
                seed=seed,
                primary_test=primary_test,
                inference_level=inf_lvl,
            )

        # Rewrite figure paths in summary to point to final_out before saving recipe_summary.json
        if isinstance(summary.get("figures"), list):
            summary["figures"] = [
                str(final_out / Path(fp).resolve().relative_to(stage_out.resolve()).as_posix())
                for fp in summary["figures"]
            ]
        (stage_out / "recipe_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        prod_files, out_hashes = _collect_recipe_inventory(stage_out)
        write_run_manifest(
            run_manifest_path(stage_out),
            command=f"analyze:{rec_name}",
            inputs=[bundle.lock_path],
            config={
                "recipe": rec_name,
                "event_name": resolved_ev,
                "pre_s": pre_s,
                "post_s": post_s,
                "baseline_start_s": baseline_start_s,
                "baseline_stop_s": baseline_stop_s,
                "response_start_s": response_start_s,
                "response_stop_s": response_stop_s,
                "bin_s": bin_s,
                "overlap_policy": overlap_policy,
                "baseline_phase": baseline_phase,
                "treatment_phase": treatment_phase,
                "vehicle_arm": norm_v_arm,
                "treatment_arm": norm_t_arm,
                "minimum_n_for_test": minimum_n_for_test,
                "seed": seed,
                "primary_test": primary_test,
                "min_bin_valid_fraction": min_bin_valid_fraction,
                "min_bin_valid_s": min_bin_valid_s,
                "epoch_min_valid_fraction": epoch_min_valid_fraction,
                "use_mua_fallback": use_mua_fallback,
                "inference_level": inf_lvl,
            },
            extra={
                **summary,
                "produced_files": prod_files,
                "output_fingerprints": out_hashes,
            },
            pinned_input_fingerprints=bundle.pinned_input_fingerprints,
        )
    return summary
