"""Publication figures made only from locked units and the matching downstream tables.

Each preset connects its animal-level estimates to a second view of the observations.
Layout uses physical millimetres. Missing measurements never become silence.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import shorten

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from ..contracts import write_table_pair
from .exposure import ExposureClock

INK = "#20232b"
MUTED = "#545d69"
FAINT = "#b7bec4"
COLORS = ("#126aa0", "#be4e24", "#008879", "#7557a0", "#9b6931", "#bc5486")
COOL, WARM = COLORS[:2]
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "axes.titleweight": "medium",
    "axes.titlepad": 5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.55,
    "axes.edgecolor": INK,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.frameon": False,
    "legend.fontsize": 6.3,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.45,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "text.parse_math": False,
    "lines.linewidth": 1.0,
    "savefig.bbox": None,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}
KEY = ["recording_id", "unit_key"]
INDIVIDUAL_LIMIT = 4


class Plate:
    def __init__(self, height):
        self.height = height
        self.row_key = None
        self.fig = Figure(figsize=(183 / 25.4, height / 25.4))
        FigureCanvasAgg(self.fig)

    def ax(self, x, y, width, height, letter="", title=""):
        ax = self.fig.add_axes([x / 183, 1 - (y + height) / self.height, width / 183, height / self.height])
        if letter:
            self.fig.text(
                (x - 12) / 183, 1 - (y - 2) / self.height, letter, fontsize=9, weight="bold", va="baseline"
            )
        if title:
            ax.set_title(shorten(str(title), width=max(15, int(width / 1.42))), loc="left")
        return ax

    def map_rows(self, rows):
        # Physical top-to-bottom order, independent of lexical identifiers or PDF rasterization.
        cols = ["group", "animal_id", *KEY]
        if "entity_type" in rows:
            cols.append("entity_type")
        self.row_key = rows[cols].reset_index(drop=True)
        self.row_key.insert(0, "display_row", np.arange(1, len(rows) + 1))

    def note(self, text):
        self.fig.text(0.027, 2.2 / self.height, shorten(text, width=137), fontsize=6.25, color=MUTED)


def save(out, stem, draw, *args, sources, **kwargs):
    """Publish through a staged recipe directory or CustomAnalysisWriter, with a caption and source index."""
    with mpl.rc_context(STYLE):
        result = draw(*args, **kwargs)
        if result is None:
            return []
        plate, caption = result
        custom = not isinstance(out, Path)
        target = out.stage_dir if custom else out
        folder = target / "figures"
        folder.mkdir(parents=True, exist_ok=True)
        name = "publication_" + stem
        if plate.row_key is not None:
            table = name + "_rows"
            if custom:
                out.write_table(table, plate.row_key)
            else:
                write_table_pair(target, table, plate.row_key)
            sources = [*sources, table]
        paths = []
        for ext in ("png", "svg", "pdf"):
            f = folder / f"{name}.{ext}"
            plate.fig.savefig(f, dpi=350 if ext == "png" else 600)
            if custom:
                out.register_file(f, is_figure=True)
            paths.append(str((out.output_dir / "figures" / f.name) if custom else f))
        meta = target / f"{name}.json"
        meta.write_text(
            json.dumps(
                dict(
                    preset=stem,
                    width_mm=183,
                    height_mm=plate.height,
                    caption=caption,
                    source_tables=[s + ".csv" for s in sources],
                ),
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf8",
        )
        if custom:
            out.register_file(meta)
        plate.fig.clear()
        return paths


def _clean_label(label, n=15):
    label = str(label).replace("_", " ")
    return label if len(label) <= n else label[: n - 1] + "…"


def _unit_label(unit_id, parents=None):
    """A compact, readable alias for a reviewed merge. Source tables retain the exact keys."""
    if isinstance(parents, str) and parents:
        keys = json.loads(parents)
        if len(keys) == 2:
            ids = [k.rsplit("__", 1)[-1] for k in keys]
            if all(len(k) <= 5 for k in ids):
                return "+".join(ids)
    uid = str(unit_id)
    if uid.startswith("merge_"):
        return "M-" + uid[6:14]
    return _clean_label(uid, 12) if len(uid) > 12 else uid


def _subject(frame, recordings):
    meta = recordings[["recording_id", "group", "animal_id"]].astype(str)
    frame = frame.copy()
    frame["recording_id"] = frame.recording_id.astype(str)
    result = frame.merge(meta, on="recording_id", how="left", validate="many_to_one")
    if result["animal_id"].isna().any():
        raise ValueError("Missing recording metadata for publication figure.")
    return result


def _trajectory(ax, frame, labels, metric, *, x=None):
    """Present subjects separately and never connect different animals or treatment arms."""
    x = np.arange(len(labels)) if x is None else np.asarray(x)
    g_list = list(frame.groupby(["group", "inference_unit_id"], observed=True, sort=True))
    verbose = len(g_list) <= INDIVIDUAL_LIMIT
    groups = sorted(frame.group.astype(str).unique())
    for i, ((group, sub), rows) in enumerate(g_list):
        y = rows.set_index("analysis_label")[metric].reindex(labels)
        c = COLORS[(i if verbose else groups.index(str(group))) % len(COLORS)]
        label = str(sub) if len(groups) == 1 else f"{group} · {sub}"
        ax.plot(
            x,
            y,
            color=c,
            lw=0.95 if verbose else 0.45,
            alpha=1 if verbose else 0.35,
            marker=("o", "s", "D", "^")[i % 4] if len(labels) <= 12 else None,
            markersize=2.6,
            ls="--" if verbose and i % 2 else "-",
            label=_clean_label(label, 18) if verbose else None,
        )
    if not verbose:
        for i, (group, g) in enumerate(frame.groupby("group", observed=True, sort=True)):
            y = g.groupby("analysis_label", observed=True)[metric].mean().reindex(labels)
            ax.plot(x, y, color=COLORS[i % len(COLORS)], lw=1.5, label=_clean_label(group))
    return len(g_list)


def _zero(ax, vertical=False):
    (ax.axvline if vertical else ax.axhline)(0, lw=0.56, ls=(0, (3, 2)), color="#8b939d", zorder=0)


def _cdf(ax, values, label, color, ls="-"):
    v = np.asarray(values, float)
    v = np.sort(v[np.isfinite(v)])
    if len(v):
        ax.step(
            np.r_[v[0], v],
            np.arange(len(v) + 1) / len(v),
            where="post",
            label=label,
            color=color,
            lw=1.05,
            ls=ls,
        )
    ax.set(ylim=(-0.01, 1.02), yticks=[0, 0.5, 1], ylabel="Cumulative fraction")


def _cap(values):
    v = np.abs(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    return float(max(1, np.ceil(np.percentile(v, 99)))) if len(v) else 1.0


def _heat(ax, mat, edges, cap):
    cmap = LinearSegmentedColormap.from_list(
        "activity", ["#153771", "#4085b6", "#a9d6e5", "#fcfbf7", "#ffd493", "#e16437", "#8e1743"], N=511
    )
    cmap.set_bad("#b4b5b9")
    n = len(mat)
    mesh = ax.pcolormesh(
        edges,
        np.arange(n + 1),
        mat.to_numpy(dtype=float),
        vmin=-cap,
        vmax=cap,
        cmap=cmap,
        shading="flat",
        rasterized=True,
    )
    ax.set(ylim=(n, 0), xlim=(edges[0], edges[-1]))
    ax.spines[["left", "bottom"]].set_visible(False)
    pos = np.unique(np.linspace(1, n, min(4, n), dtype=int))
    ax.set_yticks(pos - 0.5, pos)
    ax.tick_params(axis="y", length=0)
    if isinstance(mat.index, pd.MultiIndex):
        rec = mat.index.get_level_values("recording_id")
        changes = np.flatnonzero(rec[:-1] != rec[1:]) + 1
        if len(changes) <= 20:
            for k in changes:
                ax.axhline(k, lw=0.5, color=INK)
    return mesh


def _bar(plate, mesh, cap, x, y, h, label="Δ rate (Hz)"):
    cb = plate.fig.colorbar(mesh, cax=plate.ax(x, y, 2, h), extend="both", ticks=[-cap, 0, cap])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.5, labelsize=6)
    cb.set_label(label, fontsize=6.5, labelpad=1)


def _descriptive(groups):
    n = groups.inference_unit_id.nunique()
    return f"{n} animal" + ("s" if n != 1 else "")


def _points(ax, frame, metric, labels, scale=1.0, connect=False, *, display_names=None):
    groups = list(frame.groupby(["group", "inference_unit_id"], observed=True, sort=True))
    arms = list(dict.fromkeys(str(k[0]) for k, _ in groups))
    for i, ((g, s), d) in enumerate(groups):
        y = d.set_index("analysis_label")[metric].reindex(labels).to_numpy(float) * scale
        if len(groups) <= INDIVIDUAL_LIMIT:
            color = COLORS[i % len(COLORS)]
            label = str(s) if len(arms) == 1 else str(g) + " · " + str(s)
        else:
            color = COLORS[arms.index(str(g)) % len(COLORS)]
            label = str(g) if i == 0 or groups[i - 1][0][0] != g else None
        offset = 0 if connect or len(groups) == 1 else 0.38 * (i / (len(groups) - 1) - 0.5)
        ax.plot(
            np.arange(len(labels)) + offset,
            y,
            lw=0.7 if connect else 0,
            marker=("o", "s", "^", "D", "v")[i % 5] if len(groups) <= INDIVIDUAL_LIMIT else "o",
            ms=4 if len(groups) <= INDIVIDUAL_LIMIT else 2.5,
            color=color,
            mec="white",
            mew=0.35,
            alpha=1 if len(groups) <= INDIVIDUAL_LIMIT else 0.7,
            label=_clean_label(label, 17) if label else None,
        )
    ax.set_xlim(-0.51, len(labels) - 0.49)
    ax.set_xticks(
        np.arange(len(labels)),
        [_clean_label((display_names or {}).get(x, x), 12) for x in labels],
        rotation=30 if len(labels) > 4 else 0,
        ha="right" if len(labels) > 4 else "center",
    )


def _animal_legend(ax, ncol=2):
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        ax.legend(unique.values(), unique.keys(), loc="best", ncol=ncol, columnspacing=0.8, fontsize=5.9)


def _entity_name(t):
    return "Units / MUA" if "entity_type" in t and t.entity_type.eq("channel_mua").any() else "Units"


def _times(ax, lo, hi):
    ax.axvspan(lo, hi, color="#edeff0", zorder=-4, lw=0)
    ax.axvline(0, ls="--", lw=0.55, color=MUTED)
    ax.xaxis.set_major_locator(MaxNLocator(5))


def _edges(frame):
    b = frame[["bin_start_s", "bin_stop_s"]].drop_duplicates().sort_values("bin_start_s")
    edges = np.r_[b.bin_start_s, b.bin_stop_s.iloc[-1]] * 1000
    if not np.allclose(edges[1:], b.bin_stop_s * 1000):
        raise ValueError("Non-contiguous PSTH bins")
    return edges


def _population_means(frame):
    key = ["group", "animal_id", "recording_id", "time_bin_center_s"]
    means = frame.groupby(key, observed=True).baseline_centered_rate_hz.mean().reset_index()
    return (
        means.groupby(["group", "animal_id", "time_bin_center_s"], observed=True)
        .baseline_centered_rate_hz.mean()
        .unstack()
    )


def _check_events(events):
    if not 1 <= len(events) <= 2 or len(set(events)) != len(events):
        raise ValueError(
            "Select one or two distinct events per plate. Split longer comparisons across plates."
        )


def population(psth, summary, animals, recordings, events, window):
    """A shared sort order and a common colour scale allow aligned condition comparisons."""
    _check_events(events)
    if psth.empty or summary.empty or animals.empty:
        return None
    frame = _subject(psth, recordings)
    ref = _subject(summary, recordings)
    ref = ref[ref.event_name.isin(events)].copy()
    # An event may be absent from one recording. Include each available unit once.
    ref["delta_rate_hz"] = ref.delta_rate_hz.where(ref.event_name == events[0])
    ref = ref.sort_values(
        ["group", "animal_id", "recording_id", "delta_rate_hz", "unit_key"],
        ascending=[True, True, True, False, True],
    )
    ref = ref.drop_duplicates(KEY)
    if ref.empty:
        return None
    idx = pd.MultiIndex.from_frame(ref[KEY])
    edges = _edges(frame)
    views = []
    for event in events:
        d = frame[frame.event_name == event]
        if d.empty:
            raise ValueError(f"No PSTH for {event}")
        m = d.pivot(index=KEY, columns="time_bin_center_s", values="baseline_centered_rate_hz")
        if not m.index.difference(idx).empty:
            raise ValueError("Missing unit summary for PSTH rows.")
        views.append(m.reindex(idx))
    cap = _cap(np.concatenate([m.to_numpy().ravel() for m in views]))
    pair = len(events) == 2
    p = Plate(122)
    p.map_rows(ref)
    kind = _entity_name(psth)
    left = 78 if pair else 102
    width = left / len(events) - (3 if pair else 0)
    side = left + 41
    top_axes = []
    for j, (event, m) in enumerate(zip(events, views)):
        x = 16 + j * (width + 3)
        sub = frame[frame.event_name == event]
        ax = p.ax(x, 10, width, 55, "a" if not j else "", _clean_label(event, 19))
        if "n_trials_valid" in summary:
            counts = summary.loc[summary.event_name == event, "n_trials_valid"].dropna()
            if len(counts):
                span = (
                    str(int(counts.min()))
                    if counts.min() == counts.max()
                    else f"{int(counts.min())}–{int(counts.max())}"
                )
                ax.text(
                    0,
                    1.115,
                    span + " valid trials / " + ("unit" if kind == "Units" else "entity"),
                    fontsize=5.75,
                    color=MUTED,
                    transform=ax.transAxes,
                )
        mesh = _heat(ax, m, edges, cap)
        ax.axvline(0, lw=0.45, color=INK, ls="--")
        ax.tick_params(labelbottom=False, bottom=False)
        if not j:
            ax.set_ylabel(f"{kind} (n = {len(idx)})")
        else:
            ax.tick_params(labelleft=False)
        if j == len(events) - 1:
            _bar(p, mesh, cap, x + width + 2, 21, 33)
        trace = p.ax(x, 72, width, 32, "b" if not j else "")
        _times(trace, 1000 * window[2], 1000 * window[3])
        _zero(trace)
        means = _population_means(sub)
        centres = means.columns.values.astype(float) * 1000
        for i, (identity, y) in enumerate(means.iterrows()):
            trace.plot(
                centres,
                y,
                lw=0.65,
                color=COLORS[i % 6] if len(means) <= 5 else "#737b8a",
                alpha=0.7 if len(means) <= 5 else 0.25,
                ls=":" if i % 2 else "--",
                marker="." if len(centres) == 1 else None,
            )
        for i, (grp, curves) in enumerate(means.groupby(level=0, observed=True)):
            trace.plot(
                centres,
                curves.mean(),
                lw=1.25,
                color=INK if means.index.get_level_values(0).nunique() == 1 else COLORS[i % 6],
                label=_clean_label(grp),
                marker="." if len(centres) == 1 else None,
            )
        trace.set(xlim=(edges[0], edges[-1]), xlabel="Time (ms)")
        if not j:
            trace.set_ylabel("Δ rate (Hz)")
        else:
            trace.tick_params(labelleft=False)
        if not j and means.index.get_level_values(0).nunique() > 1:
            _animal_legend(trace, 1)
        if width < 45:
            trace.xaxis.set_major_locator(MaxNLocator(3))
        top_axes.append(trace)
    lim = (min(a.get_ylim()[0] for a in top_axes), max(a.get_ylim()[1] for a in top_axes))
    for a in top_axes:
        a.set_ylim(lim)
    a = p.ax(side, 10, 176 - side, 38, "c", "Response distribution")
    _zero(a, True)
    for i, event in enumerate(events):
        _cdf(
            a,
            summary.loc[summary.event_name == event, "delta_rate_hz"],
            _clean_label(event),
            COLORS[i],
            ["-", "--"][i],
        )
    a.set_xlabel("Δ rate (Hz)")
    _animal_legend(a, 1)
    a = p.ax(side, 68, 176 - side, 36, "d", "Animal means")
    _zero(a)
    _points(a, animals, "delta_rate_hz", events, connect=pair)
    a.set_ylabel("Δ rate (Hz)")
    _animal_legend(a, 1)
    b0, b1, r0, r1 = np.array(window) * 1000
    p.note(
        f"{_descriptive(animals)}   ·   Baseline {b0:g} to {b1:g} ms   ·   Response {r0:g} to {r1:g} ms   ·   Colour limits ±{cap:g} Hz   ·   Grey bins unavailable"
    )
    caption = (
        f"{kind} ordered within recording by {events[0]} response, with the same order across panels. Heatmaps show paired, baseline-centred rates. "
        f"The common colour range saturates at ±{cap:g} Hz. Thin curves show animals, bold curves their equal-weight means by group. "
        "Cumulative distributions pool available entities for description. Animal points use within-recording means and equal weighting of recordings. Links join the same animal within group. Sorting uses plotted data."
    )
    return p, caption


def choose_examples(units, requested=()):
    """One highest-SNR example per animal first, with deterministic ties and no response conditioning."""
    if units.empty:
        return units
    if requested:
        if len(requested) > 2 or len(set(requested)) != len(requested):
            raise ValueError("Choose one or two distinct locked unit keys.")
        if not set(requested) <= set(units.unit_key):
            raise ValueError("Example must be a locked, eligible unit.")
        return units.set_index("unit_key", drop=False).loc[list(requested)].reset_index(drop=True)
    rank = units.assign(rank_snr=pd.to_numeric(units.get("snr", np.nan), errors="coerce"))
    rank = rank.sort_values(["rank_snr", "unit_key"], ascending=[False, True], na_position="last")
    rank["rank_in_animal"] = rank.groupby("animal_id", sort=False).cumcount()
    return (
        rank.sort_values(
            ["rank_in_animal", "rank_snr", "unit_key"], ascending=[True, False, True], kind="stable"
        )
        .head(2)
        .sort_values("animal_id", kind="stable")
    )


def example_tables(bundle, trials, events, pre_s, post_s, requested=()):
    parts = [bundle.curated_units(rid) for rid in bundle.recording_ids]
    parts = [x for x in parts if not x.empty]
    if not parts:
        return None
    units = _subject(pd.concat(parts, ignore_index=True), bundle.recordings)
    coverage = trials.groupby(KEY, observed=True).event_name.nunique()
    idx = coverage[coverage == len(events)].reset_index()[KEY]
    eligible = units.merge(idx, on=KEY, validate="one_to_one")
    if units.unit_key.duplicated().any():
        raise ValueError("Example keys must be globally unique across recordings.")
    examples = choose_examples(eligible, requested)
    if examples.empty:
        if requested:
            raise ValueError("No eligible raster examples.")
        return None
    selection = units[[*KEY, "animal_id", "unit_id"]].copy()
    selection["snr"] = units.get("snr", np.nan)
    selection["eligible"] = selection.unit_key.isin(eligible.unit_key)
    order = {key: i + 1 for i, key in enumerate(examples.unit_key)}
    selection["example_id"] = selection.unit_key.map(order).astype("Int64")
    raster = []
    waveforms = []
    for u in examples.itertuples():
        rid = u.recording_id
        train = bundle.unit_spike_trains(rid)[u.unit_key]
        clock = ExposureClock.from_bundle(bundle, rid, domain="WBC")
        wf = bundle.waveform_templates(rid)
        if wf is not None and not wf.empty:
            wf = wf[wf.unit_key == u.unit_key]
            if "channel_id" in wf:
                wf = wf[wf.channel_id.astype(str) == str(u.peak_channel_id)]
            if len(wf):
                waveforms.append(wf)
        selected = trials[(trials.recording_id == rid) & (trials.unit_key == u.unit_key)]
        for row in selected.itertuples():
            t = row.event_time_s
            spans = (
                clock.clean_spans(t - pre_s, t + post_s, mask_key=u.mask_key)
                if row.included_for_paired_response
                else []
            )
            fields = (
                rid,
                u.unit_key,
                str(u.unit_id),
                u.animal_id,
                row.event_name,
                row.event_id,
                int(row.trial_index) + 1,
                bool(row.included_for_paired_response),
            )
            if not spans:
                raster.append((*fields, np.nan, np.nan, np.nan))
            for lo, hi in spans:
                start, stop = np.searchsorted(train, [lo, hi])
                rel = (train[start:stop] - t) * 1000
                raster.extend(
                    (*fields, (lo - t) * 1000, (hi - t) * 1000, s) for s in (rel if len(rel) else [np.nan])
                )
    cols = [
        "recording_id",
        "unit_key",
        "unit_id",
        "animal_id",
        "event_name",
        "event_id",
        "presentation",
        "paired",
        "start_ms",
        "stop_ms",
        "spike_ms",
    ]
    observations = pd.DataFrame(raster, columns=cols)
    if "merge_parents" in examples:
        observations["merge_parents"] = observations.unit_key.map(
            examples.set_index("unit_key").merge_parents
        )
    templates = pd.concat(waveforms, ignore_index=True) if waveforms else pd.DataFrame()
    for frame in (observations, templates):
        if not frame.empty:
            frame["example_id"] = frame.unit_key.map(order)
    return observations, templates, selection


def examples(raster, waves, psth, events, window, explicit=False):
    _check_events(events)
    keys = raster.unit_key.unique()
    if not 1 <= len(keys) <= 2:
        raise ValueError("Select one or two units per example plate.")
    many = len(events) > 1
    p = Plate(86 if not many else 114)
    for i, key in enumerate(keys):
        d = raster[raster.unit_key == key]
        x = 16 + 89 * i
        w = 67 if len(keys) > 1 else 135
        e = _edges(psth)
        for j, event in enumerate(events):
            t = d[d.event_name == event]
            n = int(t.presentation.max())
            ax = p.ax(
                x,
                12 + j * 30,
                w,
                22 if many else 26,
                chr(97 + i) if j == 0 else "",
            )
            ax.set_facecolor("#ced2d7")
            left = t[["presentation", "start_ms", "stop_ms"]].dropna().drop_duplicates()
            from matplotlib.collections import PolyCollection

            verts = [
                [(a, k - 0.5), (b, k - 0.5), (b, k + 0.5), (a, k + 0.5)]
                for k, a, b in left.itertuples(index=False, name=None)
            ]
            ax.add_collection(PolyCollection(verts, facecolor="white", linewidth=0, antialiaseds=False))
            ax.axvline(0, lw=0.55, color=INK, ls="--")
            ax.scatter(
                t.spike_ms,
                t.presentation,
                marker="|",
                s=max(2, min(22, 480 / n)),
                lw=0.47,
                color=COLORS[j],
                rasterized=len(t) > 20000,
            )
            if not t.spike_ms.notna().any():
                label = "0 observed spikes" if len(left) else "No eligible trials"
                ax.text(0.96, 0.5, label, color=MUTED, ha="right", transform=ax.transAxes, fontsize=6)
            ax.set(xlim=(e[0], e[-1]), ylim=(n + 0.5, 0.5), yticks=np.unique([1, n]), ylabel="Trial")
            ax.tick_params(bottom=False, labelbottom=False)
            ax.text(
                0,
                1.04,
                _clean_label(event, 18) + f"    {t.loc[t.paired, 'presentation'].nunique()}/{n}",
                fontsize=6,
                color=COLORS[j],
                transform=ax.transAxes,
            )
            if j == 0:
                unit = _unit_label(d.unit_id.iloc[0], d.iloc[0].get("merge_parents"))
                subject = _clean_label(d.animal_id.iloc[0], 12)
                title = ax.set_title(f"{subject}   /   Unit {unit}", loc="left", pad=11)
                # Reserve the final 18 mm for the waveform and its time scale.
                room = (w - 20) / 25.4 * p.fig.dpi
                width = title.get_window_extent(p.fig.canvas.get_renderer()).width
                if width > room:
                    title.set_fontsize(title.get_fontsize() * room / width)
        lower = 72 if many else 44
        ax = p.ax(x, lower, w, 24)
        _times(ax, window[2] * 1000, window[3] * 1000)
        for j, event in enumerate(events):
            q = psth[(psth.event_name == event) & (psth.unit_key == key)].sort_values("bin_start_s")
            ax.stairs(
                q.mean_rate_hz.to_numpy(dtype=float),
                e,
                color=COLORS[j],
                baseline=None,
                lw=1.05,
                ls="-" if j == 0 else "--",
            )
        ax.set(xlim=(e[0], e[-1]), xlabel="Time from onset (ms)", ylabel="Rate (Hz)")
        ax.set_ylim(bottom=0, top=max(1, ax.get_ylim()[1]))
        if not waves.empty:
            wf = waves[waves.unit_key == key].sort_values("time_ms")
            if len(wf):
                wi = p.ax(x + w - 18, 1.2, 18, 8.8)
                wi.fill_between(wf.time_ms, wf.p10_uV, wf.p90_uV, color="#d4dce2", lw=0)
                wi.plot(wf.time_ms, wf.mean_uV, color=INK, lw=0.7)
                wi.axis("off")
                wi.text(0, -0.12, f"{np.ptp(wf.mean_uV):.0f} µV pp", fontsize=5.3, transform=wi.transAxes)
                span = np.ptp(wf.time_ms)
                if span > 0:
                    scale = min(0.5, span / 2)
                    x0 = wi.get_xlim()[0]
                    wi.plot(
                        [x0, x0 + scale], [0.25, 0.25], color=INK, lw=0.8, transform=wi.get_xaxis_transform()
                    )
                    wi.text(0, 0.34, f"{scale:.2g} ms", fontsize=5, transform=wi.transAxes)
    rule = "Specified locked keys" if explicit else "SNR rank, distinct animals first"
    waveform_caption = (
        " Small traces show mean peak-channel waveforms with a 10–90% envelope, independently scaled."
        if not waves.empty
        else ""
    )
    p.note(rule + "   ·   Trial order preserved   ·   Grey indicates unavailable time   ·   Unsmoothed rates")
    return (
        p,
        rule
        + ". Each tick is one observed spike."
        + waveform_caption
        + " Each row label gives paired over total trials. Rates use valid exposure per bin. Grey shading behind the PSTH marks the response window. Event colours match the rasters.",
    )


def adaptation(trials, animal, slopes, recordings, name):
    if trials.empty or animal.empty:
        return None
    data = _subject(trials, recordings)
    order = data.sort_values(["group", "animal_id", *KEY]).drop_duplicates(KEY)
    ids = pd.MultiIndex.from_frame(order[KEY])
    matrix = data.pivot(index=KEY, columns="trial_index", values="delta_rate_hz").reindex(ids)
    n = int(matrix.columns.max()) + 1
    mat = matrix.reindex(columns=range(n))
    p = Plate(110)
    p.map_rows(order)
    a = p.ax(16, 10, 103, 43, "a", f"{name}    /    response minus baseline")
    cap = _cap(mat.to_numpy())
    mesh = _heat(a, mat, np.arange(n + 1) + 0.5, cap)
    _bar(p, mesh, cap, 122, 16, 30)
    a.tick_params(labelbottom=False, bottom=False)
    a.set_ylabel(f"{_entity_name(trials)} (n = {len(mat)})")
    b = p.ax(16, 62, 103, 28, "b")
    _zero(b)
    labels = [f"trial_{k:02d}" for k in range(1, n + 1)]
    n_subjects = _trajectory(b, animal, labels, "delta_rate_hz", x=np.arange(1, n + 1))
    if n_subjects > INDIVIDUAL_LIMIT or animal.group.nunique() > 1:
        _animal_legend(b)
    b.set(xlim=(0.5, n + 0.5), ylabel="Δ rate (Hz)", xlabel="Presentation")
    b.xaxis.set_major_locator(MaxNLocator(7, integer=True))
    if n < 7:
        b.set_xticks(range(1, n + 1))
    right = p.ax(148, 10, 29, 43, "c", "Trial coverage")
    for i, ((group, subject), d) in enumerate(
        animal.groupby(["group", "inference_unit_id"], observed=True, sort=True)
    ):
        v = d.delta_rate_hz.notna().sum()
        right.plot([0, v], [i, i], color=FAINT, lw=0.8)
        color = COLORS[i % 6] if n_subjects <= INDIVIDUAL_LIMIT else MUTED
        right.scatter(v, i, s=12, color=color, zorder=3)
        if n_subjects <= 6:
            right.annotate(
                str(v),
                (v, i),
                xytext=(0, 4),
                textcoords="offset points",
                fontsize=6,
                ha="center",
                color=color,
            )
    right.set_ylim(-0.4, n_subjects - 0.6)
    labs = [
        _clean_label(s, 10)
        for g, s in animal.groupby(["group", "inference_unit_id"], observed=True, sort=True).groups
    ]
    right.set(
        yticks=range(len(labs)) if len(labs) <= 8 else [],
        yticklabels=labs if len(labs) <= 8 else [],
        xlabel="Valid trials",
        xlim=(0, n * 1.12),
    )
    right.invert_yaxis()
    right.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    c = p.ax(148, 72, 29, 18, "d", "Adaptation slope")
    metric = "adaptation_slope_hz_per_trial"
    if not slopes.empty and metric in slopes and slopes[metric].notna().any():
        _zero(c, True)
        _cdf(c, slopes[metric], "", INK)
        c.set_xlabel("Hz per trial")
        c.xaxis.set_major_locator(MaxNLocator(3))
    else:
        c.axis("off")
        c.text(0.5, 0.5, "Not estimable", ha="center", transform=c.transAxes, fontsize=6)
    p.note(
        f"{_descriptive(animal)}   ·   Rows in recording and identifier order   ·   Grey cells unavailable   ·   Initial trial numbers preserved"
    )
    return (
        p,
        "Single-entity paired rate changes, animal trajectories and usable trial counts. No smoothing or renumbering. The empirical cumulative distribution shows available entity slopes and does not treat them as independent replicates. Colour limits use the rounded absolute 99th percentile.",
    )


def phases(units, animal, labels, sliding=None):
    if animal.empty or len(labels) < 2 or units.empty:
        return None
    labels = list(dict.fromkeys(labels))
    first, last = labels[:2]
    vals = (
        units.pivot_table(index=KEY, columns="phase", values="firing_rate_hz", aggfunc="mean", observed=True)
        .reindex(columns=[first, last])
        .dropna()
    )
    extra = sliding is not None and not sliding.empty
    offset = 48 if extra else 0
    p = Plate(76 + offset)
    if extra:
        a = p.ax(16, 10, 161, 27, "a", "Firing rate across sliding windows")
        windows = sliding.analysis_label.drop_duplicates().tolist()
        bounds = [
            i
            for i in range(1, len(windows))
            if windows[i].rsplit("_b", 1)[0] != windows[i - 1].rsplit("_b", 1)[0]
        ]
        # Never draw a line through the gap between independent epoch segments.
        for lo, hi in zip([0, *bounds], [*bounds, len(windows)]):
            _trajectory(a, sliding, windows[lo:hi], "firing_rate_hz", x=np.arange(lo, hi))
        for k in bounds:
            a.axvline(k - 0.5, color=MUTED, lw=0.55, ls="--")
        a.set_ylabel("Rate (Hz)")
        a.set_xticks(
            [0, *bounds], [_clean_label(windows[i].rsplit("_b", 1)[0], 18) for i in [0, *bounds]], ha="left"
        )
        a.set_xlim(-0.5, len(windows) - 0.5)
        _animal_legend(a)
    letters = "bcd" if extra else "abc"
    noun = "units" if _entity_name(units) == "Units" else "entities"
    a = p.ax(16, 10 + offset, 43, 42, letters[0], "Matched " + noun)
    if len(vals):
        hi = max(0.01, np.nanmax(vals.to_numpy()) * 1.06)
        a.plot([0, hi], [0, hi], color=MUTED, lw=0.65, ls="--")
        a.scatter(vals[first], vals[last], color="#536778", s=9, alpha=0.65, lw=0)
        a.set(xlim=(-hi * 0.03, hi), ylim=(-hi * 0.03, hi))
    else:
        a.text(0.5, 0.5, "No matches", ha="center", transform=a.transAxes)
    a.set(xlabel=_clean_label(first) + " (Hz)", ylabel=_clean_label(last) + " (Hz)")
    b = p.ax(76, 10 + offset, 42, 42, letters[1], "Rate change")
    _zero(b, True)
    _cdf(b, vals[last] - vals[first], "", INK)
    b.set_xlabel("Second − first (Hz)")
    c = p.ax(135, 10 + offset, 42, 42, letters[2], "Animal means")
    _points(c, animal, "firing_rate_hz", [first, last], connect=True)
    c.set_ylabel("Rate (Hz)")
    _animal_legend(c, 1)
    p.note(
        f"{_descriptive(animal)}   ·   {len(vals)} matched {noun}   ·   Each connector follows one animal   ·   Dashed line marks equal rates"
    )
    return (
        p,
        f"First two phases, {first} and {last}. Dots represent within-recording entities with both phase rates, averaged over epochs within phase. Animal means use the locked aggregation and show available observations. Only complete animal pairs are connected."
        + (
            " Top panel shows the ordinal sequence of overlapping windows, with phase boundaries dashed."
            if extra
            else ""
        ),
    )


def _bands(ax, labels, display, *, numeric):
    ax.set_xticks(
        range(len(labels)),
        [display[x] for x in labels],
        rotation=35 if len(labels) > 4 else 0,
        ha="right" if len(labels) > 4 else "center",
    )
    ax.set_xlabel("Frequency band (Hz)" if numeric else "Frequency band")


def spectral(power, animal_ppc=None, unit_ppc=None):
    """Frequency ranges come from the analysis rather than a hard-coded set of bands."""
    if power.empty:
        return None
    with_phase = (
        animal_ppc is not None and not animal_ppc.empty and unit_ppc is not None and not unit_ppc.empty
    )
    # Legacy tables can identify a band without specifying numeric cutoffs.
    edges = power.reindex(columns=["band_lo_hz", "band_hi_hz"]).apply(pd.to_numeric, errors="coerce")
    numeric = np.isfinite(edges.to_numpy(float)).all() and (edges.band_lo_hz < edges.band_hi_hz).all()
    if numeric:
        power = power.assign(**{name: edges[name] for name in edges})
    order = (power.sort_values("band_lo_hz", kind="stable") if numeric else power).drop_duplicates(
        "analysis_label"
    )
    names = order.analysis_label.tolist()
    regions = {x.split("__", 1)[0] for x in names if "__" in x}
    display = {}
    for row in order.itertuples():
        key = row.analysis_label
        region = key.split("__", 1)[0] + " " if len(regions) > 1 and "__" in key else ""
        band = key.split("__")[-1]
        display[key] = region + (
            f"{row.band_lo_hz:g}–{row.band_hi_hz:g}" if numeric else _clean_label(band, 14)
        )
    # Avoid crowded band labels on multi-region recordings by splitting the panels into rows.
    pages = [names[k : k + 8] for k in range(0, len(names), 8)]
    p = Plate(74 * len(pages) + (76 if with_phase else 0) + 6)
    for line, labels in enumerate(pages):
        region = "  /  " + next(iter(regions)) if len(regions) == 1 else ""
        for i, (metric, scale, title, ylabel) in enumerate(
            [
                ("band_power", 1, "LFP band power" + region, "Power (µV²)"),
                ("band_power_fraction", 100, "Relative power" + region, "Fraction of 1–100 Hz (%)"),
            ]
        ):
            ax = p.ax(17 + i * 88, 10 + line * 74, 70, 40, chr(97 + 2 * line + i), title)
            if power.loc[power.analysis_label.isin(labels), metric].notna().any():
                _points(ax, power, metric, labels, scale)
                ax.set_ylim(bottom=0, top=max(1e-8, ax.get_ylim()[1]) * 1.06)
                _bands(ax, labels, display, numeric=numeric)
                ax.set_ylabel(ylabel)
                if not i:
                    _animal_legend(ax, 1)
            else:
                ax.axis("off")
                ax.text(0.5, 0.5, "No complete coverage", ha="center", transform=ax.transAxes, color=MUTED)
    note = f"{_descriptive(power)}   ·   Each marker represents one animal   ·   Only covered bands shown"
    caption = "Absolute LFP power and fractions of 1–100 Hz power use the existing per-animal estimates. Missing measurements are omitted. The horizontal categories denote bands, not a continuous power spectrum."
    if not numeric:
        caption += " Frequency limits are missing or invalid. Labels use the recorded band names."
    if with_phase:
        y = 10 + len(pages) * 74
        low = {
            n.split("__")[-1]: (display[n].split(" ")[-1] if numeric else _clean_label(n.split("__")[-1]))
            for n in names
        }
        labels = list(
            dict.fromkeys(
                [n for n in low if n in set(animal_ppc.analysis_label)]
                + list(animal_ppc.analysis_label.unique())
            )
        )
        short = {k: low.get(k, _clean_label(k)) for k in labels}
        a = p.ax(17, y, 70, 40, chr(97 + 2 * len(pages)), "Spike–field phase consistency")
        _zero(a, True)
        for i, key in enumerate(labels):
            _cdf(
                a,
                unit_ppc.loc[unit_ppc.band == key, "spike_field_ppc"],
                short[key] + (" Hz" if numeric and key in low else ""),
                COLORS[i % len(COLORS)],
                ("-", "--", ":", "-.")[i % 4],
            )
        a.set_xlabel("Unit PPC")
        a.xaxis.set_major_locator(MaxNLocator(5))
        _animal_legend(a, 1)
        b = p.ax(105, y, 70, 40, chr(98 + 2 * len(pages)), "Animal means")
        _zero(b)
        _points(b, animal_ppc, "spike_field_ppc", labels)
        _bands(b, labels, short, numeric=numeric and all(k in low for k in labels))
        b.set_ylabel("Mean PPC")
        note = f"{_descriptive(power)}   ·   PPC, pairwise phase consistency   ·   Negative estimates retained   ·   Dots represent animals"
        caption += " Spike–field PPC distributions pool available unit estimates by band. Animal means use the locked recording hierarchy. No phase angles are averaged."
    p.note(note)
    return p, caption


def phenotype(units, animal):
    """Show waveform features and the composition of assigned units without cell-type claims."""
    if units.empty:
        return None
    x = "trough_to_peak_ms_upsampled"
    y = "negative_half_width_ms_upsampled"
    if not {x, y, "waveform_cluster"} <= set(units.columns):
        return None
    d = (
        units[units.waveform_metric_valid.astype(str).str.lower().isin(["true", "1", "1.0", "yes"])].dropna(
            subset=[x, y]
        )
        if "waveform_metric_valid" in units
        else units.dropna(subset=[x, y])
    )
    p = Plate(71)
    a = p.ax(16, 10, 46, 41, "a", "Waveform shape")
    b = p.ax(79, 10, 40, 41, "b", "Width distribution")
    c = p.ax(136, 10, 41, 41, "c", "Animal composition")
    names = [] if animal.empty else sorted(animal.analysis_label.unique())
    pretty = {
        "single_waveform_continuum": "Continuum",
        "waveform_ambiguous": "Ambiguous",
        "waveform_invalid": "Invalid",
    }
    for i, (key, s) in enumerate(d.groupby("waveform_cluster", observed=True, sort=True)):
        color = COLORS[names.index(key) % len(COLORS)] if key in names else "#818b97"
        a.scatter(
            s[x], s[y], color=color, s=11, lw=0, alpha=0.7, label=pretty.get(key, key) + f"  ({len(s)})"
        )
        _cdf(b, s[y], "", color, ["-", "--", ":", "-."][i % 4])
    a.set(xlabel="Trough to peak (ms)", ylabel="Negative half-width (ms)")
    b.set_xlabel("Negative half-width (ms)")
    for axis in (a, b):
        axis.xaxis.set_major_locator(MaxNLocator(4))
    _animal_legend(a, 1)
    if names:
        _points(c, animal, "cluster_fraction", names, 100, display_names=pretty)
        c.set(ylim=(-4, 104), ylabel="Assigned units (%)", yticks=[0, 25, 50, 75, 100])
        _animal_legend(c, 1)
    else:
        c.axis("off")
        c.text(0.5, 0.5, "No assignments", ha="center", transform=c.transAxes)
    p.note(
        f"{len(d)}/{len(units)} units with valid features   ·   Groups describe waveform shape only   ·   Ambiguous assignments excluded from fractions"
    )
    return (
        p,
        "Waveform duration and half-width from the upsampled templates. Scatter and empirical distributions show units with valid features. Composition is the fraction among assigned units per animal, preserving zeros. Waveform labels do not identify biological cell classes.",
    )
