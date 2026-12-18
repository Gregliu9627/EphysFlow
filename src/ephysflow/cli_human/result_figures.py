"""Descriptive figures from verified recipe tables, without recomputing spikes.

Show how event timing varies across animals and entities. Animal traces provide
context for the individual rows. Trial trajectories preserve missing trials.
Use 183 mm panels with a shared scale, editable vectors and source rows.
"""

from __future__ import annotations

import base64
import json
from html import escape
from pathlib import Path
from textwrap import shorten

import numpy as np
import pandas as pd

from ..provenance import (
    full_sha256,
    input_fingerprint,
    read_run_manifest,
    staged_output_transaction,
    write_run_manifest,
)

INK = "#142e42"
GRAY = "#506478"
COLORS = ["#006e73", "#b74519", "#4654ab", "#85508e", "#826217", "#526373"]
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#a9b6bb",
    "axes.linewidth": 0.55,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "text.parse_math": False,
}
WIDTH = 183 / 25.4


def _header(fig, title, detail):
    fig.text(0.085, 0.942, shorten(title, width=64), fontsize=13, weight="bold")
    fig.text(0.085, 0.896, shorten(detail, width=104), fontsize=7.6, color=GRAY)


def _panel(ax, title):
    ax.set_title(title, loc="left", fontsize=8.6, fontweight="bold", pad=7, color=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e3eaee", linewidth=0.45)


def _prepare_event(psth, summary, recordings):
    """Keep chronological, nonuniform bins and sort rows by the paired effect within animal."""
    ids = ["recording_id", "unit_key"]
    effect = summary[ids + ["delta_rate_hz", "n_trials_valid"]].rename(
        columns={"n_trials_valid": "n_paired_trials"}
    )
    data = psth.merge(effect, on=ids, validate="many_to_one")
    meta = recordings[["recording_id", "animal_id", "group"]].copy()
    meta["recording_id"] = meta.recording_id.astype(str)
    data = data.merge(meta, on="recording_id", validate="many_to_one")
    if len(data) != len(psth):
        raise ValueError("PSTH rows have no matching event summary or recording.")
    keys = ["group", "animal_id", "delta_rate_hz", *ids]
    data = data.sort_values(keys + ["bin_start_s"], ascending=[True, True, False, True, True, True])
    data["display_row"] = data.groupby(ids, sort=False).ngroup() + 1
    return data.reset_index(drop=True)


def _animal_curves(data):
    key = ["group", "animal_id", "bin_start_s"]
    rec = data.groupby([*key, "recording_id"], observed=True)["baseline_centered_rate_hz"].mean()
    return rec.groupby(level=key, observed=True).mean().unstack("bin_start_s")


def event_figure(data, cfg, scope):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    bins = data[["bin_start_s", "bin_stop_s"]].drop_duplicates().sort_values("bin_start_s")
    if not np.allclose(bins.bin_stop_s.values[:-1], bins.bin_start_s.values[1:]):
        raise ValueError("Expected contiguous common PSTH bins.")
    edges = np.r_[bins.bin_start_s, bins.bin_stop_s.iloc[-1]] * 1000
    mat = data.pivot(index="display_row", columns="bin_start_s", values="baseline_centered_rate_hz")
    curves = _animal_curves(data)
    rows = data.drop_duplicates("display_row")
    n = len(mat)
    count = rows.animal_id.nunique()
    entity = (
        "units"
        if "entity_type" not in data or data.entity_type.eq("sua").all()
        else "entities (includes MUA)"
    )
    fig = Figure(figsize=(WIDTH, 5.65), facecolor="white")
    _header(
        fig,
        f"Event-aligned firing   /   {cfg['event_name']}",
        f"{scope}    ·    {count} animals    ·    {n} {entity}    ·    "
        f"baseline {cfg['baseline_start_s'] * 1000:g} to {cfg['baseline_stop_s'] * 1000:g} ms",
    )
    top = fig.add_axes([0.117, 0.615, 0.762, 0.19])
    ax = fig.add_axes([0.117, 0.174, 0.762, 0.325], sharex=top)
    _panel(top, "a    Change from baseline by animal")
    top.axhline(0, color=GRAY, lw=0.55)
    top.axvspan(cfg["response_start_s"] * 1000, cfg["response_stop_s"] * 1000, color="#fdf1d5", zorder=-3)
    top.axvline(0, color=INK, ls="--", lw=0.6)
    centers = (edges[:-1] + edges[1:]) / 2
    few = (
        len(curves) <= 3
        and curves.index.get_level_values("group").nunique() == 1
        and all(len(str(a)) <= 10 for _, a in curves.index)
    )
    palette = {g: COLORS[i % len(COLORS)] for i, g in enumerate(curves.index.get_level_values(0).unique())}
    for i, ((group, animal), curve) in enumerate(curves.iterrows()):
        color = COLORS[i % len(COLORS)] if few else palette[group]
        top.plot(
            centers,
            curve.values,
            color=color,
            lw=1.25 if few else 0.5,
            alpha=1 if few else 0.4,
            ls="-" if i % 2 == 0 or not few else "--",
            marker="o" if len(centers) < 3 else None,
            label=str(animal) if few else None,
        )
    if not few:
        for group, curve in curves.groupby(level=0, observed=True).mean().iterrows():
            top.plot(
                centers,
                curve,
                color=palette[group],
                lw=1.6,
                label=str(group),
                marker="." if len(centers) < 3 else None,
            )
    if few or palette:
        top.legend(
            loc="lower right",
            bbox_to_anchor=(1, 1.02),
            borderaxespad=0,
            fontsize=6.7,
            ncol=min(3, len(curves) if few else len(palette)),
            columnspacing=0.9,
        )
    top.set_ylabel("Δ rate (Hz)")
    top.tick_params(labelbottom=False)
    _panel(ax, "b    Single-unit responses" if entity == "units" else "b    Individual responses")
    ax.grid(False)
    cmap = LinearSegmentedColormap.from_list(
        "change", ["#24447c", "#639ac7", "#faf9f5", "#f3ac68", "#9f321d"]
    )
    cmap.set_bad("#a5acb3")
    values = mat.to_numpy(float)
    finite = np.abs(values[np.isfinite(values)])
    cap = max(1, int(np.ceil(np.percentile(finite, 99)))) if finite.size else 1
    heat = ax.pcolormesh(
        edges, np.arange(n + 1), values, cmap=cmap, vmin=-cap, vmax=cap, shading="flat", rasterized=True
    )
    ax.axvline(0, color=INK, ls="--", lw=0.65)
    ax.set(xlim=(edges[0], edges[-1]), ylim=(n, 0), xlabel="Time from event onset (ms)")
    ax.set_yticks([])
    bounds = rows.groupby(["group", "animal_id"], sort=False, observed=True).size()
    end = 0
    for i, ((group, animal), size) in enumerate(bounds.items()):
        if end and len(bounds) <= 20:
            ax.axhline(end, color=INK, lw=0.6)
        if few and size / n > 0.105:
            ax.text(
                -0.022,
                (end + size / 2),
                f"{animal}\n{size} " + ("units" if entity == "units" else "rows"),
                ha="right",
                va="center",
                fontsize=6.5,
                transform=ax.get_yaxis_transform(),
                color=COLORS[i % len(COLORS)],
            )
        end += size
    ax.set_ylabel("Row (see CSV)" if not few else "")
    if not few:
        ticks = np.unique(np.linspace(1, n, min(n, 5), dtype=int))
        ax.set_yticks(ticks - 0.5, ticks)
    cax = fig.add_axes([0.902, 0.185, 0.014, 0.30])
    fig.colorbar(heat, cax=cax, extend="both" if (finite > cap).any() else "neither", ticks=[-cap, 0, cap])
    cax.set_title("Hz", fontsize=7.2)
    fig.text(
        0.085,
        0.06,
        "Shading marks the response window in a. Each trace averages available recordings equally within animal and group.",
        fontsize=6.6,
        color=GRAY,
    )
    fig.text(
        0.085,
        0.034,
        f"Rows sorted by response within group and animal. Grey marks missing bins. Colour saturates at ±{cap} Hz.",
        fontsize=6.6,
        color=GRAY,
    )
    return fig


def _prepare_trials(frame):
    """Each animal contributes its own ordinal positions. Never renumber lost trials."""
    data = frame.copy()
    data["presentation"] = data.analysis_label.str.extract(r"^trial_(\d+)$", expand=False).astype(int)
    data = data.sort_values(["group", "inference_unit_id", "presentation"])
    data["block"] = (data.presentation - 1) // 10 + 1
    return data


def trial_figure(data, cfg, scope):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    groups = list(data.groupby(["group", "inference_unit_id"], observed=True, sort=False))
    n = len(groups)
    facets = n <= 4 and data.group.nunique() == 1
    fig = Figure(figsize=(WIDTH, max(4.48, n * 1.85) if facets else 4.48), facecolor="white")
    _header(
        fig,
        f"Responses across presentations   /   {cfg['event_name']}",
        f"{scope}    ·    {data.inference_unit_id.nunique()} animals    ·    "
        f"response {cfg['response_start_s'] * 1000:g} to {cfg['response_stop_s'] * 1000:g} ms minus baseline",
    )
    last = int(data.presentation.max())
    palette = {g: COLORS[i % len(COLORS)] for i, g in enumerate(data.group.unique())}
    height = 0.60 / (n if facets else 1)
    axes = []
    for i, ((group, animal), g) in enumerate(groups):
        if facets or i == 0:
            ax = fig.add_axes([0.117, 0.805 - (i + 1) * height, 0.829, height - 0.055 if facets else height])
            axes.append(ax)
            ax.axhline(0, color="#889aa2", lw=0.6, ls="--")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e1e8ed", lw=0.45)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True, min_n_ticks=1))
            ax.set_xlim(0.4, last + 0.6)
        c = COLORS[i % len(COLORS)] if facets else palette[group]
        v = g.delta_rate_hz.to_numpy(float)
        ok = np.isfinite(v)
        if facets:
            label = shorten(f"{group}   /   {animal}", width=49)
            _panel(ax, f"{label}     ·     {ok.sum()} valid presentations")
            ax.set_ylabel("Δ rate (Hz)")
            ax.tick_params(labelbottom=i == n - 1)
        ax.scatter(
            g.presentation, v, s=6 if facets else 2, color=c, alpha=0.42 if facets else 0.12, linewidths=0
        )
        if last >= 20:
            for _, part in g.groupby("block", sort=False):
                value = part.delta_rate_hz.mean()
                if np.isfinite(value):
                    ax.hlines(
                        value,
                        part.presentation.min() - 0.35,
                        part.presentation.max() + 0.35,
                        color=c,
                        lw=1.45 if facets else 0.6,
                        alpha=1 if facets else 0.55,
                    )
        if facets and not ok.all():
            ax.plot(
                g.presentation[~ok],
                np.full((~ok).sum(), 0.025),
                marker="|",
                ms=4,
                ls="none",
                color=INK,
                transform=ax.get_xaxis_transform(),
            )
    if not facets:
        _panel(ax, "Responses by presentation")
        for group, rows in data.groupby("group", observed=True):
            means = (
                rows.groupby("presentation", observed=True).delta_rate_hz.mean().reindex(range(1, last + 1))
            )
            ax.plot(
                means.index, means.values, lw=1.2, marker=".", ms=2.5, color=palette[group], label=str(group)
            )
        ax.legend(loc="best", fontsize=6.5, ncol=min(3, len(palette)))
        ax.set_ylabel("Δ rate (Hz)")
    low = min(a.get_ylim()[0] for a in axes)
    high = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(low, high)
    ax.set_xlabel("Presentation number")
    fig.text(
        0.085,
        0.045,
        "Each dot is an animal mean at one presentation. "
        + (
            "Segments show means within fixed blocks of 10, including the last partial block."
            if last >= 20
            else ""
        ),
        fontsize=6.5,
        color=GRAY,
    )
    fig.text(
        0.085,
        0.016,
        ("Bottom ticks mark unavailable responses. " if facets and data.delta_rate_hz.isna().any() else "")
        + "Presentation numbers follow each recording’s event order.",
        fontsize=6.5,
        color=GRAY,
    )
    return fig


def _card(dir_name, stem, title, image, formats):
    links = " &nbsp; ".join(
        f'<a href="{escape(dir_name)}/{escape(stem)}.{ext}" download>{ext.upper()}</a>' for ext in formats
    )
    src = base64.b64encode(image).decode("ascii")
    return (
        f'<figure class="card" style="margin:12px 0"><figcaption><b>{escape(title)}</b> &nbsp; {links}</figcaption>'
        f'<img style="display:block;width:100%;max-width:940px;margin:auto" loading="lazy" '
        f'alt="{escape(title)}" src="data:image/png;base64,{src}"/></figure>'
    )


def render_results(root: Path, recipes: list[str], lock: dict) -> str:
    """Report only figures and source tables belonging to the current verified recipe manifests."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    root = Path(root).expanduser().resolve()
    dest = root / "report_figures"
    if not recipes and not (dest / "run_manifest.json").exists():
        return ""
    scopes = {r.get("unit_scope", "legacy") for r in lock.get("recordings", {}).values()}
    scope = {"primary": "Primary   /   A", "extended": "Extended   /   A+B"}.get(
        next(iter(scopes)) if len(scopes) == 1 else "", "Reviewed cohort"
    )
    cards = []
    original = []
    lock_path = root / "bundle_lock.json"
    pins = {str(lock_path): input_fingerprint(lock_path)} if recipes and lock_path.is_file() else {}
    with staged_output_transaction(dest) as out, rc_context(STYLE):
        for name in recipes:
            folder = root / "recipes" / name
            manifest = folder / "run_manifest.json"
            pins[str(manifest)] = input_fingerprint(manifest)
            mf = read_run_manifest(manifest)
            lock_fp = (mf.get("input_fingerprints") or {}).get(str(lock_path))
            if not lock_fp or lock_fp.get("sha256") != pins[str(lock_path)].get("sha256"):
                raise RuntimeError("Analysis lock changed while generating the report.")
            hashes = (mf.get("extra") or {}).get("output_fingerprints") or {}
            cfg = mf.get("config") or {}
            has_publication = False
            for rel in sorted(hashes):
                if Path(rel).parent != Path("figures") or not rel.endswith(".png"):
                    continue
                stem = Path(rel).stem
                exts = [e for e in ["png", "svg", "pdf"] if f"figures/{stem}.{e}" in hashes]
                if stem.startswith("publication_") and len(exts) != 3:
                    raise RuntimeError(f"Incomplete publication assets for {stem}")
                for ext in exts:
                    asset = f"figures/{stem}.{ext}"
                    path = folder / asset
                    if not path.resolve().is_relative_to(folder) or not path.is_file():
                        raise RuntimeError(f"Unverified figure asset {asset}")
                    pins[str(path)] = input_fingerprint(path)
                    if pins[str(path)].get("sha256") != hashes[asset]:
                        raise RuntimeError(f"Figure changed while generating the report: {name}/{asset}")
                if not stem.startswith("publication_"):
                    original.append(
                        _card(f"recipes/{name}/figures", stem, name, (folder / rel).read_bytes(), exts)
                    )
                    continue
                meta = stem + ".json"
                pins[str(folder / meta)] = input_fingerprint(folder / meta)
                if meta not in hashes or pins[str(folder / meta)].get("sha256") != hashes[meta]:
                    raise RuntimeError(f"Unverified figure caption {meta}")
                info = json.loads((folder / meta).read_text(encoding="utf8"))
                caption = (
                    "Includes channel MUA"
                    if (mf.get("extra") or {}).get("mua_fallback_recordings")
                    else scope
                )
                title = name + "  /  " + caption
                links = []
                for key in info["source_tables"]:
                    if (
                        Path(key).name != key
                        or key not in hashes
                        or not (folder / key).resolve().is_relative_to(folder)
                    ):
                        raise RuntimeError(f"Unverified figure input {key}")
                    pins[str(folder / key)] = input_fingerprint(folder / key)
                    if pins[str(folder / key)].get("sha256") != hashes[key]:
                        raise RuntimeError(f"Unverified figure input {key}")
                    links.append(f'<a href="recipes/{escape(name)}/{escape(key)}">{escape(key)}</a>')
                cards.append(
                    _card(f"recipes/{name}/figures", stem, title, (folder / rel).read_bytes(), exts)
                    + f"<p>{escape(info['caption'])}</p><div>{' · '.join(links)}</div>"
                )
                has_publication = True

            def source(key):
                path = folder / key
                pins[str(path)] = input_fingerprint(path)
                if key not in hashes or pins[str(path)].get("sha256") != hashes[key]:
                    raise RuntimeError(f"Unverified figure input {key}")
                return pd.read_parquet(path)

            if (
                name == "evoked-psth"
                and {"unit_psth_curves.parquet", "unit_event_summary.parquet"} <= hashes.keys()
            ):
                psth = source("unit_psth_curves.parquet")
                if psth.empty or "baseline_centered_rate_hz" not in psth:
                    continue
                meta = lock["metadata"]["recordings"]
                path = root / meta["relpath"]
                pins[str(path)] = input_fingerprint(path)
                if full_sha256(path) != meta["sha256"]:
                    raise RuntimeError("Recording metadata changed while creating figures.")
                recordings = pd.read_csv(path, dtype=str, keep_default_na=False)
                frame = _prepare_event(psth, source("unit_event_summary.parquet"), recordings)
                stem, title, draw = "event_responses", "Animal responses and unit heatmap", event_figure
            elif name == "repeated-stim" and "animal_trial_trajectory.parquet" in hashes:
                trajectory = source("animal_trial_trajectory.parquet")
                if trajectory.empty:
                    continue
                frame = _prepare_trials(trajectory)
                stem, title, draw = "presentations", "Responses by presentation", trial_figure
            else:
                continue
            caption = (
                "Includes channel MUA" if (mf.get("extra") or {}).get("mua_fallback_recordings") else scope
            )
            fig = draw(frame, cfg, caption)
            FigureCanvasAgg(fig)
            frame.to_csv(out / (stem + ".csv"), index=False)
            for ext in ("png", "svg", "pdf"):
                fig.savefig(out / (stem + "." + ext), dpi=300)
            # Keep input CSVs and the former report URLs usable in existing notebooks.
            (original if has_publication else cards).append(
                _card(
                    dest.name, stem, title, (out / (stem + ".png")).read_bytes(), ["png", "svg", "pdf", "csv"]
                )
            )
            fig.clear()
        outputs = {f.name: full_sha256(f) for f in out.iterdir() if f.is_file()}
        write_run_manifest(
            out / "run_manifest.json",
            "report:figures",
            list(pins),
            {"recipes": recipes, "scope": scope},
            pinned_input_fingerprints=pins,
            extra={"produced_files": sorted(outputs), "output_fingerprints": outputs},
        )
    if not cards and not original:
        return ""
    return (
        '<h2>Result figures</h2><div class="sub">Descriptive views. Units from one animal are not independent replicates. '
        "Download links use the adjacent study folders.</div>"
        + "".join(cards)
        + (
            f"<details><summary>Original recipe figures ({len(original)})</summary>"
            + "".join(original)
            + "</details>"
            if original
            else ""
        )
    )
