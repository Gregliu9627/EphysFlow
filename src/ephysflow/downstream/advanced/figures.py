"""Publication plates, generated from the same tables as the machine-readable exports."""

from __future__ import annotations
import matplotlib as mpl
import numpy as np
from matplotlib.ticker import MaxNLocator
from ..publication import Plate, save, COLORS, INK, MUTED, _zero, _cdf, _clean_label, _unit_label
from .profiles import WIDTH, HALF


def header(p, title, detail):
    p.fig.text(0.024, 1 - 5 / p.height, title, weight="bold", fontsize=8.2)
    p.fig.text(0.975, 1 - 5 / p.height, detail, ha="right", color=MUTED, fontsize=6.4)


def annotate(ax, label):
    ax.text(0.5, 0.5, label, ha="center", va="center", color=MUTED, transform=ax.transAxes, fontsize=6.3)
    ax.axis("off")


def legend(ax):
    if ax.get_legend_handles_labels()[1]:
        ax.legend(loc="best", fontsize=5.7, framealpha=0.9)


def group_style(df, field):
    palette = iter(COLORS * (len(df) + 1))
    for label in sorted(df[field].dropna().unique()):
        rows = df[df[field] == label]
        text = str(label).replace("single_waveform_continuum", "Continuum").replace("waveform_", "")
        if "insufficient_data" in label:
            size = df.region.value_counts().get(rows.region.iloc[0], len(df)) if "region" in df else len(df)
            # A whole region may fail the cohort gate even with >=20 total
            # units (too few usable split halves or only one animal).
            state = "Unclustered" if len(rows) == size else "Ineligible"
            text = text.replace("insufficient_data", "Unclustered (n<20)" if size < 20 else state)
            color = "#979fa7"
        elif "no_stable_split" in label:
            text = text.replace("no_stable_split", "No stable split")
            color = "#495763"
        elif any(v in label for v in ("invalid", "ambiguous", "continuum")):
            color = "#78838e"
        else:
            color = next(palette)
        yield rows, text, color


def pc_label(index, fraction):
    return f"PC {index} ({100 * fraction:.1f}%)" if np.isfinite(fraction) else f"PC {index}"


def cohort_label(df):
    n = df.animal_id.nunique()
    return f"{len(df)} unit{'s' if len(df) != 1 else ''}   /   {n} animal{'s' if n != 1 else ''}"


def profiles(data, cfg):
    df = data["unit_profiles"]
    detail = f"{cohort_label(df)}   /   {cfg['scope']}"
    if len(df) <= 16:
        p = Plate(60 + len(df) * 5.4)
        header(p, "Single-unit profiles", detail)
        labels = [
            _clean_label(r.animal_id, 7)
            + "  "
            + _clean_label(r.group, 8)
            + "  "
            + str(r.peak_channel_id)
            + " · "
            + _unit_label(r.unit_id, getattr(r, "merge_parents", None))
            for r in df.itertuples()
        ]
        y = np.arange(len(df))
        parts = [
            (44, 22, "Width", "ms", [WIDTH]),
            (73, 21, "Rate", "Hz", ["early_rate_hz", "late_rate_hz"]),
            (101, 19, "Irregularity", "CV2", ["early_cv2", "late_cv2"]),
            (127, 20, "ISI ≤15 ms", "% of ISIs", ["early_short_isi", "late_short_isi"]),
            (154, 23, "Response", "Δ rate (Hz)", ["train_change_hz", "test_change_hz"]),
        ]
        for i, (x, title, c) in enumerate(
            [(5, "First half", 0), (44, "Second half", 1), (100, "Odd trials", 2), (140, "Even trials", 3)]
        ):
            p.fig.text(
                x / 183,
                1 - 12 / p.height,
                ("●  " if not i % 2 else "■  ") + title,
                fontsize=6.5,
                color=COLORS[c],
            )
        for i, (x, w, title, unit, cols) in enumerate(parts):
            a = p.ax(x, 22, w, p.height - 46, title=title)
            a.set(yticks=y, ylim=(len(y) - 0.5, -0.5), xlabel=unit)
            a.set_yticklabels(labels if not i else [], fontsize=6)
            a.tick_params(axis="y", length=0)
            a.spines["left"].set_visible(False)
            for j in y:
                a.axhline(j, color="#e5e9eb", lw=0.5, zorder=0)
                if j and df.recording_id.iat[j] != df.recording_id.iat[j - 1]:
                    a.axhline(j - 0.5, color="#b3bcc1", lw=0.6)
            v = df.reindex(columns=cols).to_numpy(float) * (100 if i == 3 else 1)
            if not i:
                a.scatter(v[:, 0], y, s=10, color=INK)
            else:
                k = 2 if i == 4 else 0
                a.plot(v.T, np.stack([y - 0.1, y + 0.1]), color="#8996a0", lw=0.7)
                a.scatter(v[:, 0], y - 0.1, s=10, lw=0, color=COLORS[k], zorder=3)
                a.scatter(v[:, 1], y + 0.1, s=10, lw=0, color=COLORS[k + 1], marker="s", zorder=3)
                if i == 4:
                    _zero(a, True)
            a.margins(x=0.12)
            a.xaxis.set_major_locator(MaxNLocator(3))
        p.note(
            f"Width, trough to peak   ·   Activity halves within recording   ·   Reference event {_clean_label(cfg['events'][0], 18) if cfg['events'] else 'unavailable'}   ·   Missing observations left blank"
        )
        return (
            p,
            "Each row is a separate reviewed unit in one recording. The two activity estimates use halves of the selected time interval. Changes use original odd and even trials. No cross-session unit matching.",
        )
    p = Plate(135)
    header(p, "Waveforms and spike timing", detail)
    axes = [
        p.ax(17 + i % 3 * 56, 18 + i // 3 * 59, 43, 35, chr(97 + i), title)
        for i, title in enumerate(
            [
                "Peak-channel templates",
                "Waveform shape",
                "Template PCA",
                "Autocorrelograms",
                "Firing pattern",
                "Joint features",
            ]
        )
    ]
    emb = "umap" if "umap1" in df and df.umap1.notna().any() else "joint_pc"
    focus = df.region.value_counts().index[0]
    info = {}
    if "cluster_selection" in data:
        selection = data["cluster_selection"]
        match = selection[(selection.region == focus) & (selection.family == "waveform")]
        if len(match):
            info = match.iloc[0].to_dict()

    def pc_pair(name):
        return tuple(pc_label(j, info.get(f"{name}_pc{j}_variance_fraction", np.nan)) for j in (1, 2))

    if df.region.nunique() > 1:
        # Coordinates from separate regional PCA/UMAP fits have no common basis.
        for pos in (2, 5):
            axes[pos].text(
                0.98,
                0.98,
                _clean_label(focus, 14),
                fontsize=6,
                ha="right",
                va="top",
                transform=axes[pos].transAxes,
            )
        df = df.assign(waveform_group=df.region + " " + df.waveform_group)
    for rows, label, color in group_style(df, "waveform_group"):
        for pos, table, feature, axis in [
            (0, "profile_templates", "normalized", "time_from_trough_ms"),
            (3, "profile_acg", "conditional_hz", "lag_ms"),
        ]:
            if table in data:
                d = data[table]
                trace = d[d.profile_id.isin(rows.profile_id)].groupby(axis)[feature].median()
                axes[pos].plot(
                    trace.index,
                    trace.values,
                    color=color,
                    lw=1,
                    label=_clean_label(label, 16) + f" ({len(rows)})",
                )
        for pos, x, y in [
            (1, WIDTH, HALF),
            (2, "wave_pc1", "wave_pc2"),
            (4, "full_rate_hz", "full_cv2"),
            (5, emb + "1", emb + "2"),
        ]:
            points = rows[rows.region == focus] if pos in (2, 5) else rows
            if x in points and points[x].notna().any():
                axes[pos].scatter(points[x], points[y], s=8, color=color, alpha=0.65, lw=0)
    for i, (a, (x, y)) in enumerate(
        zip(
            axes,
            [
                ("Time from trough (ms)", "Normalized amplitude"),
                ("Trough to peak (ms)", "Negative half-width (ms)"),
                pc_pair("wave"),
                ("Lag (ms)", "Conditional rate (Hz)"),
                ("Rate (Hz)", "CV2"),
                ("UMAP 1", "UMAP 2") if emb == "umap" else pc_pair("joint"),
            ],
        )
    ):
        if not a.has_data():
            annotate(a, "Unavailable")
        else:
            a.set(xlabel=x, ylabel=y)
            a.xaxis.set_major_locator(MaxNLocator(4))
    legend(axes[0] if axes[0].has_data() else axes[3])
    p.note(
        "Colours show morphology only   ·   Curves are unit medians   ·   Spike intervals exclude masked gaps   ·   Exploratory"
    )
    return (
        p,
        "Aligned negative-trough templates are peak normalized. Conditional autocorrelograms use available reference exposure at each positive lag. Embeddings show the largest region only. Fits are separate by region. Waveform labels cannot identify cell types.",
    )


def activity(data, cfg):
    d = data["unit_profiles"]
    if not d.full_rate_hz.notna().any():
        return None
    p = Plate(138)
    header(
        p,
        "Firing pattern stability",
        f"{cohort_label(d)}   /   {_clean_label(cfg['activity_phase'] or 'full recording', 20)}",
    )
    titles = [
        "Interval distribution",
        "Timing variability",
        "Count variability",
        "Rate (Hz)",
        "CV2",
        "ISI ≤15 ms (%)",
    ]
    a, b, c, *bottom = [
        p.ax(17 + i % 3 * 56, 18 + i // 3 * 60, 42, 35, chr(97 + i), title) for i, title in enumerate(titles)
    ]
    hist = (
        data["profile_isi"]
        .dropna(subset=["upper_ms"])
        .pivot(index="profile_id", columns="upper_ms", values="intervals")
    )
    totals = data["profile_isi"].groupby("profile_id").intervals.sum()
    fractions = hist.cumsum(axis=1).div(totals.replace(0, np.nan), axis=0)
    if d.region.nunique() > 1:
        d = d.assign(activity_group=d.region + " " + d.activity_group)
    for group, label, color in group_style(d, "activity_group"):
        dist = fractions.loc[group.profile_id].dropna(how="all")
        if len(dist):
            q = dist.quantile([0.25, 0.5, 0.75])
            a.fill_between(dist.columns, q.loc[0.25], q.loc[0.75], color=color, alpha=0.16, lw=0)
            a.plot(dist.columns, q.loc[0.5], color=color, label=f"{_clean_label(label, 26)} · {len(dist)}")
        for axis, x, y in [(b, "full_cv2", "full_short_isi"), (c, "full_rate_hz", "fano_1s")]:
            if y in group:
                v = group[[x, y]].dropna()
                if len(v):
                    axis.scatter(v[x], v[y] * (100 if axis is b else 1), color=color, s=10, alpha=0.7, lw=0)
        for axis, metric, scale in zip(bottom, ["rate_hz", "cv2", "short_isi"], [1, 1, 100]):
            vals = group[["early_" + metric, "late_" + metric]].dropna().values * scale
            if len(vals):
                axis.scatter(*vals.T, color=color, s=10, alpha=0.7, lw=0)
    if a.has_data():
        a.set(xscale="log", xlabel="Interval (ms)", ylabel="Cumulative fraction", ylim=(-0.03, 1.05))
        a.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        legend(a)
    else:
        annotate(a, "No clean intervals")
    if b.has_data():
        b.set(xlabel="CV2", ylabel="ISI ≤15 ms (%)")
    else:
        annotate(b, "Insufficient intervals")
    if c.has_data():
        c.axhline(1, ls="--", c=MUTED, lw=0.65)
        c.set(xlabel="Rate (Hz)", ylabel="Fano factor (1 s)")
    else:
        annotate(c, "Fewer than 10 clean bins")
    for axis in bottom:
        if not axis.has_data():
            annotate(axis, "No paired halves")
            continue
        lo, hi = min(axis.get_xlim()[0], axis.get_ylim()[0]), max(axis.get_xlim()[1], axis.get_ylim()[1])
        axis.plot([lo, hi], [lo, hi], "--", lw=0.65, c=MUTED, zorder=0)
        axis.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="First half", ylabel="Second half")
        axis.xaxis.set_major_locator(MaxNLocator(4))
        axis.yaxis.set_major_locator(MaxNLocator(4))
    p.note(
        "Each dot represents one unit   ·   Shading, interquartile range across units   ·   Diagonal, equal values in both halves"
    )
    return p, (
        "Activity groups are tested separately for each region. Lines show the median unit-level interval CDF, including intervals longer than 2 s in each denominator. Only contiguous clean intervals contribute. The Fano factor uses complete 1 s bins. Colours distinguish supported activity groups and assignment status."
    )


def joint(t, cfg):
    d = t["unit_profiles"].sort_values(["region", "waveform_group", WIDTH, "unit_key"])
    if len(d) < 3:
        return None
    fields = {
        WIDTH: "Trough–peak",
        HALF: "Half-width",
        "full_log_rate": "Log rate",
        "full_cv2": "CV2",
        "local_variation": "Local var.",
        "full_short_isi": "ISI ≤15 ms",
        "fano_1s": "Fano",
        "pause_fraction_500ms": "Long ISIs",
        "train_change_hz": "Odd Δ rate",
        "test_change_hz": "Even Δ rate",
    }
    cols = [k for k in fields if k in d and d[k].notna().any()]
    if not cols:
        return None
    m = d[cols]
    std = m.std(ddof=0).replace(0, 1)
    z = (m - m.mean()) / std
    p = Plate(122)
    header(p, "Joint unit profiles", cohort_label(d))
    a = p.ax(16, 16, 86, 72, "a", "Within-feature standard scores")
    cmap = mpl.colormaps["RdBu_r"].copy()
    cmap.set_bad("#aeb2b8")
    im = a.imshow(
        z.to_numpy(float),
        interpolation="nearest",
        aspect="auto",
        cmap=cmap,
        vmin=-2.5,
        vmax=2.5,
        extent=[-0.5, len(cols) - 0.5, len(d) + 0.5, 0.5],
    )
    a.set_xticks(np.arange(len(cols)), [fields[k] for k in cols], rotation=48, ha="right")
    a.set_ylabel("Unit by waveform group and width")
    a.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    for j in np.flatnonzero(
        (d.region + " " + d.waveform_group).to_numpy()[1:]
        != (d.region + " " + d.waveform_group).to_numpy()[:-1]
    ):
        a.axhline(j + 1.5, c=INK, lw=0.6)
    p.fig.colorbar(im, cax=p.ax(105, 27, 2, 48), extend="both", ticks=[-2.5, 0, 2.5])
    b = p.ax(131, 16, 45, 28, "b", "Timing and waveform")
    has_event = bool(cfg.get("events", True))
    measure = "test_change_hz" if has_event else "full_rate_hz"
    c = p.ax(131, 66, 45, 26, "c", "Response by morphology" if has_event else "Rate by morphology")
    if d.region.nunique() > 1:
        d = d.assign(waveform_group=d.region + " " + d.waveform_group)
    for g, label, color in group_style(d, "waveform_group"):
        b.scatter(g[WIDTH], g.full_cv2, s=10, c=color, lw=0, alpha=0.7, label=_clean_label(label, 14))
        _cdf(c, g[measure], "", color)
    b.set(xlabel="Trough to peak (ms)", ylabel="CV2")
    if d.full_cv2.notna().any():
        legend(b)
    else:
        annotate(b, "No activity interval")
    if d[measure].notna().any():
        if has_event:
            _zero(c, True)
        c.set_xlabel("Even trial Δ rate (Hz)" if has_event else "Rate (Hz)")
    else:
        annotate(c, "No even trials" if has_event else "No activity interval")
    p.note(
        "Columns centred and scaled within the displayed cohort   ·   Colour range ±2.5 SD   ·   Grey indicates missing data"
    )
    p.map_rows(d)
    return (
        p,
        "Rows follow morphology within region. Features use pooled unit standard deviations for visualization only. "
        + ("Odd and even trial averages remain separate. " if has_event else "Rate uses the full selected activity interval. ")
        + "The animal table includes unassigned categories and uses equal recording weights.",
    )


def response(data, cfg):
    d = data["unit_profiles"]
    if d.all_n_trials.sum() == 0:
        return None
    rows = d.sort_values(
        ["region", "response_group", "train_change_hz", "unit_key"], ascending=[True, True, False, True]
    )
    c = data["profile_curves"]
    m = [
        c.pivot(index="profile_id", columns="time_s", values=k + "_hz").reindex(rows.profile_id)
        for k in ["train", "test"]
    ]
    vmax = max(1.0, float(np.ceil(np.nanpercentile(np.abs(np.stack([x.values for x in m])), 99))))
    p = Plate(121)
    header(
        p,
        "Response reproducibility",
        _clean_label(cfg["events"][0], 20) + f"   /   {cohort_label(d)}",
    )
    for i, mat in enumerate(m):
        a = p.ax(16 + 40 * i, 18, 37, 64, "a" if not i else "", ["Odd trials", "Even trials"][i])
        cmap = mpl.colormaps["RdBu_r"].copy()
        cmap.set_bad("#acb3bc")
        im = a.imshow(
            mat.to_numpy(),
            cmap=cmap,
            interpolation="nearest",
            aspect="auto",
            extent=[0, cfg["post_s"] * 1000, len(mat) + 0.5, 0.5],
            vmin=-vmax,
            vmax=vmax,
        )
        a.set_xlabel("Time (ms)")
        a.xaxis.set_major_locator(MaxNLocator(3))
        if not i:
            a.set_ylabel("Unit in discovery order")
            if len(mat) <= 8:
                a.set_yticks(np.arange(1, len(mat) + 1))
            else:
                a.yaxis.set_major_locator(MaxNLocator(6, integer=True))
        else:
            a.set_yticks([])
        for j in np.flatnonzero(
            (rows.region + " " + rows.response_group).to_numpy()[1:]
            != (rows.region + " " + rows.response_group).to_numpy()[:-1]
        ):
            a.axhline(j + 1.5, color=INK, lw=0.5)
    cb = p.fig.colorbar(im, cax=p.ax(96, 28, 2, 43), extend="both", ticks=[-vmax, 0, vmax])
    cb.ax.set_ylabel("Δ rate (Hz)", labelpad=1)
    cb.ax.tick_params(labelsize=5.6, pad=1)
    a = p.ax(128, 18, 48, 27, "b", "Split agreement")
    finite = d.dropna(subset=["train_change_hz", "test_change_hz"])
    if len(finite):
        a.scatter(finite.train_change_hz, finite.test_change_hz, s=9, color=COLORS[0], lw=0, alpha=0.6)
        lo = min(a.get_xlim()[0], a.get_ylim()[0])
        hi = max(a.get_xlim()[1], a.get_ylim()[1])
        a.plot([lo, hi], [lo, hi], ls="--", lw=0.6, c=MUTED)
        a.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Odd Δ rate (Hz)", ylabel="Even Δ rate (Hz)")
    else:
        annotate(a, "No split pairs")
    b = p.ax(128, 63, 48, 27, "c", "Even trial curves")
    line_groups = (
        rows
        if rows.region.nunique() == 1
        else rows.assign(response_group=rows.region + " " + rows.response_group)
    )
    for group, label, color in group_style(line_groups, "response_group"):
        y = m[1].loc[group.profile_id].mean(axis=0)
        if y.notna().any():
            b.plot(y.index * 1000, y.values, color=color, label=_clean_label(label, 19))
    if b.has_data():
        _zero(b)
        b.set(xlabel="Time (ms)", ylabel="Δ rate (Hz)")
        b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2, fontsize=5.3, columnspacing=0.9)
    else:
        annotate(b, "Insufficient trials")
    p.note(
        f"Original presentation numbers   ·   Same row order in both panels   ·   Colour limits ±{vmax:.2g} Hz   ·   Grey rows unavailable"
    )
    p.map_rows(rows)
    return (
        p,
        "Heatmaps use independent trial subsets, ordered within region and response group by odd-trial change. Even trials enter the stability screen. Displayed even curves are descriptive unit means, not an independent significance test.",
    )


def session_axes(records, labels, title, detail="Within recording   /   descriptive"):
    p = Plate(19 + 58 * len(records))
    header(p, title, detail)
    axes = []
    for i, r in enumerate(records):
        p.fig.text(0.024, 1 - (11 + 58 * i) / p.height, _clean_label(r, 66), color=MUTED, fontsize=6.4)
        axes.append(
            [
                p.ax(16 + 56 * j, 19 + 58 * i, 43, 33, chr(97 + i * 3 + j), label)
                for j, label in enumerate(labels)
            ]
        )
    return p, axes


def row_meta(t, ids):
    meta = t["session_coverage"].set_index("session_index")
    return [
        f"{meta.loc[j, 'recording_id']}    /    {meta.loc[j, 'units']} units    /    {meta.loc[j, 'trials_common']} shared trials"
        for j in ids
    ]


def population(t, cfg, ids):
    p, axes = session_axes(
        row_meta(t, ids),
        ["State trajectory", "Population spectrum", "Demixed condition"],
        "Population dynamics",
    )
    for idx, (a, b, c) in zip(ids, axes):
        d = t["population_path"].query("session_index==@idx")
        for j, (name, g) in enumerate(d.groupby("condition", sort=False)):
            color = COLORS[j % 6]
            a.plot(g.pc1, g.pc2, lw=0.85, c=color, label=_clean_label(name, 13))
            a.scatter(g.pc1.iloc[0], g.pc2.iloc[0], s=13, color=color, zorder=3)
            a.scatter(g.pc1.iloc[-1], g.pc2.iloc[-1], s=18, color=color, marker=">", zorder=3)
            if "dpc_condition" in d and d.dpc_condition.notna().any():
                c.plot(g.center_s * 1000, g.dpc_condition, c=color)
        v = t["population_spectrum"].query("session_index==@idx")
        a.set(xlabel=pc_label(1, v.variance_fraction.iat[0]), ylabel=pc_label(2, v.variance_fraction.iat[1]))
        legend(a)
        if c.has_data():
            c.set(xlabel="Time (ms)", ylabel="Condition axis")
        else:
            c.set_title("Distance from onset", loc="left")
            state = t["state_distances"].query("session_index==@idx")
            for j, (name, g) in enumerate(state.groupby("condition_a")):
                same = g[g.condition_b == name]
                pts = same[same.time_a_s == same.time_a_s.min()]
                c.plot(
                    np.r_[same.time_a_s.min(), pts.time_b_s] * 1000,
                    np.r_[0, pts.rms_rate_distance_hz],
                    color=COLORS[j % 6],
                )
            c.set(xlabel="Time (ms)", ylabel="RMS Δ rate (Hz)")
        b.plot(v.component, v.variance_fraction.cumsum(), color=INK, marker="." if len(v) < 12 else None)
        b.set(ylim=(-0.03, 1.06), xlabel="Components", ylabel="Cumulative variance")
        b.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        b.text(
            0.95,
            0.08,
            f"PR = {v.participation_ratio.iat[0]:.2f}",
            ha="right",
            transform=b.transAxes,
            fontsize=6.3,
        )
    p.note(
        "Circle, first bin   ·   Triangle, last bin   ·   PR, participation ratio   ·   Each recording has independent axes"
    )
    return (
        p,
        "PCA uses the mean rate for each condition and post-onset bin. Condition weights are equal. The first dPC for stimulus combines condition and time interaction. Fits use trial-mean noise covariance and ridge regularization. Centered means have rank at most conditions × bins minus one. Projections are in-sample. For single-condition recordings the right panel instead shows the root mean squared distance from the first bin. Axes are recording-specific.",
    )


def synchrony(t, cfg, ids):
    p, axes = session_axes(
        row_meta(t, ids),
        ["Corrected CCG", "Noise correlations", "Residual ensemble"],
        "Pairwise and population activity",
    )
    excluded = 0
    for idx, (a, b, c) in zip(ids, axes):
        if "ensemble_spectrum" in t:
            spectrum = t["ensemble_spectrum"].query("session_index==@idx").head(20)
            if len(spectrum):
                c.plot(spectrum.component, spectrum.eigenvalue, "o-", ms=2.6, color=INK)
                c.axhline(spectrum.null_max_q95.iat[0], ls="--", color=COLORS[1], lw=0.8)
                c.xaxis.set_major_locator(MaxNLocator(4, integer=True))
                c.set(xlabel="Component", ylabel="Eigenvalue")
        if "pair_synchrony" not in t or idx not in t["pair_synchrony"].session_index.values:
            annotate(a, "Pair export unavailable")
            annotate(b, "Pair export unavailable")
            if not c.has_data():
                annotate(c, "No eligible ensemble")
            continue
        pairs = t["pair_synchrony"].query("session_index==@idx")
        cc = t["pair_ccg"].query("session_index==@idx")
        if "overlap_alert" in pairs:
            excluded += int(pairs.overlap_alert.sum())
            pairs = pairs.loc[~pairs.overlap_alert]
            cc = cc.loc[~cc.overlap_alert]
            if pairs.empty:
                for ax in [a, b]:
                    annotate(ax, "All pairs flagged for overlap")
                if not c.has_data():
                    annotate(c, "No eligible ensemble")
                continue
        by = cc.groupby("lag_ms").excess_pairs_per_bin
        _zero(a)
        a.fill_between(
            by.mean().index, by.quantile(0.25) * 1000, by.quantile(0.75) * 1000, color="#bed4df", lw=0
        )
        a.plot(by.mean().index, by.median() * 1000, c=COLORS[0])
        a.set(xlabel="Lag (ms)", ylabel="Excess / 1,000 bins")
        for same, rows in pairs.groupby("same_contact"):
            _cdf(b, rows.residual_correlation, "Same contact" if same else "Other contact", COLORS[int(same)])
        if pairs.residual_correlation.notna().any():
            b.set_xlabel("Residual r")
            legend(b)
        else:
            b.set_title("Individual pairs", loc="left")
            b.set_ylim(auto=True)
            b.set_yticks([], minor=False)
            b.yaxis.set_major_locator(MaxNLocator(4))
            _zero(b)
            subset = pairs.sample(48, random_state=cfg.get("seed", 1729)) if len(pairs) > 48 else pairs
            if len(pairs) > 48:
                b.set_title(f"48 of {len(pairs):,} pairs", loc="left")
            sampled = cc.merge(
                subset[["profile_a", "profile_b", "same_contact"]], on=["profile_a", "profile_b"]
            )
            for _, g in sampled.groupby(["profile_a", "profile_b"]):
                b.plot(
                    g.lag_ms,
                    1000 * g.excess_pairs_per_bin,
                    color=COLORS[int(g.same_contact.iloc[0])],
                    lw=0.75,
                    alpha=0.5,
                )
            b.relim()
            b.autoscale_view()
            b.set(xlabel="Lag (ms)", ylabel="Excess / 1,000 bins")
        if not c.has_data():
            c.set_title("Zero-lag synchrony", loc="left")
            _zero(c)
            for same, g in pairs.groupby("same_contact"):
                c.scatter(
                    np.arange(len(g)) + 1,
                    g.excess_zero_lag * 1000,
                    s=11,
                    c=COLORS[int(same)],
                    rasterized=len(g) > 500,
                    label="Same contact" if same else "Other contact",
                )
            c.set(xlabel="Pair within category", ylabel="Excess / 1,000 bins")
            n_pairs = int(pairs.groupby("same_contact").size().max())
            if n_pairs <= 4:
                c.set_xticks(np.arange(1, n_pairs + 1))
            else:
                c.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            legend(c)
    p.note(
        "CCG, median and middle 50% of pairs   ·   "
        + (
            "Dashed line, 95th percentile of shuffled maxima   ·   "
            if "ensemble_spectrum" in t
            else "Dashed line, zero excess   ·   "
        )
        + (f"Overlap exclusions {excluded}" if excluded else "Association only")
    )
    return (
        p,
        "Post-event 5 ms bins. Within-condition shifted trial counts are subtracted from the raw pair correlogram. Pair order follows the roster. Noise correlation removes mean event effects. Sparse sessions show up to 48 randomly sampled pairs and all zero-lag estimates. Orange indicates the same contact and blue indicates different contacts. Same-contact pairs may contain sorting artifacts."
        + (f" Excluded {excluded} high-overlap pairs from pair plots only. Ensemble estimates use the full roster."
           if excluded else ""),
    )


def prediction(t, cfg, ids):
    p, axes = session_axes(
        row_meta(t, ids),
        ["Temporal generalization", "Unit count", "Encoding model"],
        "Blocked prediction",
        f"{len(ids)}/{len(t['session_coverage'])} recordings shown   /   descriptive",
    )
    for idx, (a, b, c) in zip(ids, axes):
        q = t["prediction_time"].query("session_index==@idx")
        mat = q.pivot(index="train_s", columns="test_s", values="heldout")
        metric = "Balanced accuracy" if q.metric.iat[0] == "balanced_accuracy" else "R²"
        edges = np.linspace(0, 1000 * cfg["post_s"], len(mat) + 1)
        score = t["prediction_scores"].query("session_index==@idx").iloc[0]
        center = 0.0 if metric == "R²" else score.chance
        span = min(1.0, max(0.05, float(np.nanpercentile(abs(mat.values - center), 95))))
        lo, hi = max(-1 if metric == "R²" else 0, center - span), min(1, center + span)
        norm = mpl.colors.TwoSlopeNorm(vmin=lo, vcenter=center, vmax=hi)
        im = a.pcolormesh(edges, edges, mat.values, cmap="RdBu_r", norm=norm, shading="flat")
        a.plot(edges[[0, -1]], edges[[0, -1]], color="#262d36", lw=0.65, ls="--")
        box = a.get_position()
        a.set_position([box.x0, box.y0, box.width * 0.73, box.height])
        bar = p.fig.colorbar(
            im,
            cax=p.fig.add_axes([box.x0 + box.width * 0.76, box.y0, 0.009, box.height]),
            extend="both",
            ticks=[lo, center, hi],
            format="%.2g",
        )
        bar.ax.tick_params(labelsize=5.3, pad=1)
        bar.ax.set_title("R²" if metric == "R²" else "BA", fontsize=5.8, pad=2)
        b.yaxis.labelpad = 0.5
        a.set(xlabel="Test (ms)", ylabel="Train (ms)")
        curve = t["prediction_by_size"].query("session_index==@idx")
        b.plot(curve.n_units, curve.heldout, "o-", color=COLORS[0], ms=3)
        b.set(xlabel="Units", ylabel=metric)
        b.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        if "q10" in curve:
            b.fill_between(curve.n_units, curve.q10, curve.q90, alpha=0.18, color=COLORS[0], lw=0)
        if np.isfinite(score.chance):
            b.axhline(score.chance, c=MUTED, ls="--", lw=0.7)
            b.set_ylim(0, 1)
        if np.isfinite(score.shift_mean):
            b.scatter(score.n_units, score.shift_mean, c=COLORS[1], marker="x", s=12)
        if np.isfinite(score.shift_q95):
            b.scatter(score.n_units, score.shift_q95, c=COLORS[1], marker="_", s=35, zorder=4)
        v = t["encoding"].query("session_index==@idx").poisson_deviance_explained
        if v.notna().any():
            _cdf(c, v, "", INK)
            _zero(c, True)
            c.set_xlabel("Deviance explained")
        else:
            annotate(c, "No estimable models")
    p.note(
        "Three test blocks   ·   Shading, 10–90% across unit subsets   ·   Orange × and tick, shifted mean and 95th percentile"
    )
    return (
        p,
        "Regularized ridge decoding with chronological purged folds. Scores pool predictions from the three test blocks. BA denotes balanced accuracy. The colour scale is centred on chance or zero R² and clips extreme deviations at the 95th percentile or one. Unit counts use random subsets without replacement per draw. The Poisson model predicts unit counts from the target. Shifts are descriptive controls.",
    )


def depth(t, cfg, ids):
    p = Plate(19 + 58 * len(ids))
    pos = t.get("spatial_positions")
    grouped = pos is not None and "tetrode" in pos and "laminar_csd" not in t
    title = "Tetrode contact coverage" if grouped else "Probe coordinates and field curvature"
    header(p, title, "Within recording   /   descriptive")
    letters = iter("abcdefghi")
    for i, (idx, caption) in enumerate(zip(ids, row_meta(t, ids))):
        top = 19 + 58 * i
        p.fig.text(0.024, 1 - (top - 8) / p.height, _clean_label(caption, 66), color=MUTED, fontsize=6.4)
        a = p.ax(16, top, 40, 33, next(letters), "Peak contacts" if grouped else "Contact positions")
        g = pos[pos.session_index == idx] if pos is not None else None
        if grouped and len(g):
            # Each tetrode can reuse the same local x/y coordinates. A wire is
            # identified by its declared group and ordinal, never by x/y alone.
            count = g.groupby(["tetrode", "wire_index"]).size().reset_index(name="n")
            groups = g.groupby("tetrode").size()
            ticks = np.arange(len(groups))
            stride = max(1, int(np.ceil(len(groups) / 5)))
            labels = [_clean_label(str(k), 7) for k in groups.index[::stride]]
            a.scatter(groups.index.get_indexer(count.tetrode), count.wire_index,
                      s=15 * count.n, alpha=0.8, color=COLORS[0], lw=0)
            a.set(xticks=ticks[::stride], xticklabels=labels, ylabel="Wire in group",
                  xlim=(-0.5, len(groups) - 0.5), ylim=(0.5, max(4, g.wire_index.max()) + 0.5))
            a.yaxis.set_major_locator(MaxNLocator(integer=True))
            a.tick_params(axis="x", labelrotation=35, labelsize=5.6)
        elif g is not None and len(g):
            count = g.groupby(["x_um", "y_um"]).size().reset_index(name="n")
            a.scatter(count.x_um, count.y_um, s=7 + count.n * 5, alpha=0.7, color=COLORS[0], lw=0)
            for size in sorted({int(count.n.min()), int(count.n.max())}):
                a.scatter(
                    [],
                    [],
                    s=7 + 5 * size,
                    alpha=0.7,
                    lw=0,
                    color=COLORS[0],
                    label=f"{size} unit" + ("s" if size > 1 else ""),
                )
            a.legend(loc="best", fontsize=5.3, frameon=True, edgecolor="none", borderpad=0.25)
            a.set(xlabel="Probe x (µm)", ylabel="Probe y (µm)")
        else:
            annotate(a, "No unit positions")
        block = t.get("laminar_csd")
        if block is None or not (block.session_index == idx).any():
            if g is None or g.empty:
                annotate(p.ax(73, top, 88, 33), "No mapped contacts or eligible field estimates")
                continue
            b = p.ax(73, top, 40, 33, next(letters), "Units per tetrode" if grouped else "Units along probe")
            c = p.ax(130, top, 40, 33, next(letters), "Region coverage")
            if grouped:
                b.vlines(ticks, 0, groups.values, lw=0.8, color=MUTED)
                b.scatter(ticks, groups.values, s=14, color=COLORS[0])
                b.set(xticks=ticks[::stride], xticklabels=labels, ylabel="Units",
                      xlim=(-0.5, len(groups) - 0.5), ylim=(0, groups.max() * 1.15))
                b.tick_params(axis="x", labelrotation=35, labelsize=5.6)
                b.yaxis.set_major_locator(MaxNLocator(integer=True))
            else:
                b.hist(g.y_um, bins=min(15, max(3, int(np.sqrt(len(g))))), histtype="step", color=COLORS[0])
                b.set(xlabel="Probe y (µm)", ylabel="Units")
            sizes = g.groupby("region").size()
            c.scatter(sizes.values, np.arange(len(sizes)), c=COLORS[0], s=13)
            c.set(
                yticks=np.arange(len(sizes)),
                yticklabels=[_clean_label(k, 9) for k in sizes.index],
                xlabel="Units",
                xlim=(0, max(sizes) * 1.12),
            )
            continue
        sub = block[block.session_index == idx]
        first = sub.sort_values(["shank", "column_um", "region"]).iloc[0]
        d = sub[
            (sub.shank == first.shank) & (sub.column_um == first.column_um) & (sub.region == first.region)
        ].copy()
        vmax = max(1e-9, abs(d.change_uv_mm2).max() / 1000)
        events = [e for e in cfg["events"] if e in d.condition.values]
        other = "x" if first.axis == "y_um" else "y"
        # Use physical row extents instead of equality on an accumulated floating point grid.
        low = (d.coordinate_um - d.spacing_um / 2).min()
        high = (d.coordinate_um + d.spacing_um / 2).max()
        for j, event in enumerate(events):
            ax = p.ax(73 + j * 48, top, 39 if len(events) > 1 else 87, 33, next(letters))
            ax.set_title(
                f"{_clean_label(event, 12)}  /  {other} = {first.column_um:g} µm", loc="left", fontsize=6.8
            )
            part = d[d.condition == event]
            for (coord, step), row in part.groupby(["coordinate_um", "spacing_um"]):
                values = row.sort_values("center_s").change_uv_mm2.to_numpy()[None, :] / 1000
                im = ax.imshow(
                    values,
                    origin="lower",
                    aspect="auto",
                    extent=[0, cfg["post_s"] * 1000, coord - step / 2, coord + step / 2],
                    cmap="RdBu_r",
                    vmin=-vmax,
                    vmax=vmax,
                    interpolation="nearest",
                )
            ax.set_facecolor("#c8cbd0")
            ax.set(ylim=(low, high), xlabel="Time (ms)")
            if j:
                ax.tick_params(labelleft=False, left=False)
            else:
                ax.set_ylabel(f"{first.axis[0]} (µm)")
        bar = p.fig.colorbar(im, cax=p.ax(163, top + 1, 1.9, 31), ticks=[-vmax, 0, vmax], format="%.2g")
        bar.ax.tick_params(labelsize=5.3, pad=1)
        bar.ax.set_title("mV/mm²", fontsize=5.7, pad=3)
    if grouped:
        p.note("Wire order follows the declared groups   ·   Dot area tracks units per contact   ·   No anatomical depth inferred")
        return p, "Reviewed units by tetrode and peak wire. Wire numbers follow the hardware group list. Only groups with mapped units are shown."
    p.note(
        "Δ relative CSD   ·   Positive, source   /   Negative, sink   ·   First mapped column   ·   No layer assignments"
        if "laminar_csd" in t
        else "Probe coordinates only   ·   Dot size tracks units per contact   ·   No layer assignments"
    )
    return p, (
        "Change from the prestimulus mean of the negative spatial second derivative of native LFP. Positive indicates relative source and negative relative sink. All three equally spaced contacts are observed per trial. All columns are available in the table."
        if "laminar_csd" in t
        else "Positions of reviewed units on mapped probe contacts. Dot area increases with the number of units."
    )


def _directions(t, idx):
    return sorted(
        {
            (r.from_region, r.to_region)
            for key in ("regional_lag", "regional_prediction")
            if key in t
            for r in t[key].itertuples()
            if r.session_index == idx
        }
    )


def _regional_pages(t, sessions):
    # Keep sparse sessions together. Dense sessions need one labelled row per direction.
    pending = []
    for idx in sessions:
        pairs = _directions(t, idx)
        if len(pairs) <= len(COLORS):
            pending.append(idx)
            if len(pending) == 3:
                yield pending, None
                pending = []
            continue
        if pending:
            yield pending, None
            pending = []
        for start in range(0, len(pairs), 36):
            yield [idx], pairs[start : start + 36]
    if pending:
        yield pending, None


def _regional_matrix(t, idx, pairs):
    """Share direction order even when a pair supports lags but no regression."""
    height = max(30, 4.5 * len(pairs))
    p = Plate(48 + height)
    header(p, "Simultaneous regions", "Within recording   /   descriptive")
    p.fig.text(0.024, 1 - 11 / p.height, _clean_label(row_meta(t, [idx])[0], 66), color=MUTED, fontsize=6.4)
    lag = t["regional_lag"].query("session_index == @idx") if "regional_lag" in t else None
    pred = t["regional_prediction"].query("session_index == @idx") if "regional_prediction" in t else None
    fields = [
        (lag, "delay_s", "residual_r", "Residual r", "Lag (ms)", 36, 49),
        (pred, "rank", "heldout_r2", "Held-out R²", "Rank", 97, 34),
        (pred, "rank", "shift_r2", "Shifted R²", "Rank", 143, 34),
    ]

    # Use the same R² scale across both estimates and every page of this recording.
    def limit(df, cols):
        if df is None:
            return 1
        values = df[cols].to_numpy(float)
        finite = values[np.isfinite(values)]
        return np.max(np.abs(finite)) if finite.size and finite.any() else 1

    rlim = limit(lag, ["residual_r"])
    r2lim = limit(pred, ["heldout_r2", "shift_r2"])
    for i, (frame, col, value, title, xlabel, x, w) in enumerate(fields):
        ax = p.ax(x, 20, w, height, chr(97 + i), title)
        if frame is None or frame.empty:
            if i:
                annotate(ax, "Insufficient data")
                continue
            # Keep the shared direction labels visible for regression-only input.
            values = np.full((len(pairs), 1), np.nan)
            ticks = []
        else:
            wide = frame.pivot(index=["from_region", "to_region"], columns=col, values=value)
            values = wide.reindex(pairs).to_numpy(float)
            ticks = [f"{v * (1 if i else 1000):g}" for v in wide.columns]
        bound = r2lim if i else rlim
        im = ax.imshow(values, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-bound, vmax=bound)
        ax.set_facecolor("#e6e9ec")
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set_xlabel(xlabel)
        ax.set_yticks(
            range(len(pairs)),
            [_clean_label(a, 9) + " → " + _clean_label(b, 9) for a, b in pairs] if not i else [],
        )
        ax.tick_params(axis="y", labelsize=5.7, length=0)
        for row in range(1, len(pairs)):
            if pairs[row][0] != pairs[row - 1][0]:
                ax.axhline(row - 0.5, color="white", lw=1)
        for (row, column), val in np.ndenumerate(values):
            if np.isfinite(val):
                ax.text(
                    column,
                    row,
                    f"{val:.2f}".replace("-0.00", "0.00") if abs(val) < 100 else f"{val:.0e}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white" if abs(val) > 0.58 * bound else INK,
                )
        if np.isfinite(values).any():
            bar = p.fig.colorbar(
                im,
                cax=p.ax(x + 2, height + 32, w - 4, 1.6),
                orientation="horizontal",
                ticks=[-bound, 0, bound],
                format="%.2g",
            )
            bar.ax.tick_params(labelsize=5.5, pad=1)
        else:
            ax.text(
                0.5, 0.5, "Insufficient data", transform=ax.transAxes, ha="center", color=MUTED, fontsize=6
            )
    p.note(
        "Predictor → target   ·   Grey cells unavailable   ·   Shifts preserve condition   ·   Associations do not establish causality"
    )
    return p


def regional(t, cfg, ids, pairs=None):
    caption = (
        "Each reduced-rank model predicts held-out target activity beyond a training-only condition mean. "
        "Lag correlations remove event-specific population means. All nonidentity circular shifts within "
        "each test condition contribute to the control. Singleton classes are omitted from shift and matched "
        "R². Full held-out scores use all trials. Prediction directions do not establish anatomical pathways."
    )
    if pairs is None and len(ids) == 1:
        directions = _directions(t, ids[0])
        if len(directions) > len(COLORS):
            pairs = directions
    if pairs is not None:
        return _regional_matrix(t, ids[0], pairs), caption
    p, axes = session_axes(
        row_meta(t, ids),
        ["Residual association", "Regional prediction", "Shift control"],
        "Simultaneous regions",
    )
    for idx, (a, b, c) in zip(ids, axes):
        colors = {uv: COLORS[j % len(COLORS)] for j, uv in enumerate(_directions(t, idx))}
        for ax, key, x, y in [
            (a, "regional_lag", "delay_s", "residual_r"),
            (b, "regional_prediction", "rank", "heldout_r2"),
            (c, "regional_prediction", "rank", "shift_r2"),
        ]:
            if key in t:
                sub = t[key].query("session_index==@idx")
                for (u, v), d in sub.groupby(["from_region", "to_region"]):
                    if not d[y].notna().any():
                        continue
                    ax.plot(
                        d[x] * (1000 if ax == a else 1),
                        d[y],
                        ".-",
                        color=colors[u, v],
                        label=_clean_label(u + " → " + v),
                    )
            if ax.has_data():
                ax.set(
                    xlabel="Lag (ms)" if ax == a else "Rank",
                    ylabel="Residual r" if ax == a else ("Shifted R²" if ax == c else "Held-out R²"),
                )
                if ax != a:
                    ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
                    _zero(ax)
            else:
                annotate(ax, "Insufficient data")
        first = next((ax for ax in (a, b, c) if ax.has_data()), None)
        if first is not None:
            legend(first)
        if b.has_data() and c.has_data():
            limits = (min(b.get_ylim()[0], c.get_ylim()[0]), max(b.get_ylim()[1], c.get_ylim()[1]))
            b.set_ylim(*limits)
            c.set_ylim(*limits)
    p.note(
        "Arrows identify predictor and target   ·   Direction does not establish causality   ·   Shifted predictions preserve condition"
    )
    return p, caption


def render(writer, t, cfg):
    files = []

    def emit(name, draw, inputs, *args):
        files.extend(save(writer, name, draw, t, cfg, *args, sources=[k for k in inputs if k in t]))

    if "unit_profiles" in t:
        emit(
            "profiles",
            profiles,
            [
                "unit_profiles",
                "profile_acg",
                "profile_templates",
                "cluster_selection",
                "animal_profiles",
                "joint_profiles",
            ],
        )
        emit(
            "activity",
            activity,
            [
                "unit_profiles",
                "profile_isi",
                "cluster_selection",
                "animal_group_profiles",
                "cluster_diagnostics",
            ],
        )
        emit(
            "joint", joint, ["unit_profiles", "animal_group_profiles", "joint_profiles", "cluster_selection"]
        )
        emit("response_types", response, ["unit_profiles", "profile_curves", "cluster_selection"])
    for name, draw, keys in [
        (
            "dynamics",
            population,
            ["population_path", "population_spectrum", "state_distances", "population_loadings"],
        ),
        (
            "synchrony",
            synchrony,
            ["pair_ccg", "pair_synchrony", "ensemble_spectrum", "ensemble_weights", "ensemble_expression"],
        ),
        (
            "prediction",
            prediction,
            [
                "prediction_time",
                "prediction_scores",
                "prediction_by_size",
                "prediction_confusion",
                "encoding",
                "prediction_trials",
                "prediction_shifts",
            ],
        ),
        ("depth", depth, ["spatial_positions", "laminar_csd"]),
        ("regional", regional, ["regional_lag", "regional_prediction"]),
    ]:
        sessions = sorted({int(s) for k in keys if k in t for s in t[k].session_index})
        if name == "regional":
            for page, (ids, pairs) in enumerate(_regional_pages(t, sessions), start=1):
                emit(
                    name if page == 1 else f"{name}_{page}",
                    draw,
                    ["session_coverage", "profile_roster", *keys],
                    ids,
                    pairs,
                )
            continue
        for offset in range(0, len(sessions), 3):
            emit(
                name if not offset else f"{name}_{1 + offset // 3}",
                draw,
                ["session_coverage", "profile_roster", *keys],
                sessions[offset : offset + 3],
            )
    return files
