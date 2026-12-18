"""P2. Simultaneous regional prediction and explicitly enabled laminar analysis."""

from __future__ import annotations
from itertools import permutations
import numpy as np
import pandas as pd
from ..exposure import ExposureClock
from .inputs import channels, channel_map, inside


def predict_regions(x, y, labels, seed):
    """Cross-validated source to target residual regression, tested against a condition mean."""
    if len(x) < 18 or x.shape[1] < 2 or y.shape[1] < 2:
        return []
    ranks = range(1, min(4, x.shape[1], y.shape[1]) + 1)
    errors = np.zeros(len(ranks))
    shifted = errors.copy()
    energy = 0.0
    comparable = errors.copy()
    shift_energy = 0.0
    n_shiftable = 0
    # Average over ALL nonidentity cyclic shifts within each test condition.
    # Each prediction is paired once with every other target, never itself.
    for test in np.array_split(np.arange(len(x)), 3):
        train = np.flatnonzero((np.arange(len(x)) < test[0] - 1) | (np.arange(len(x)) > test[-1] + 1))
        a = x.copy().astype(float)
        b = y.copy().astype(float)
        blocks = []
        for g in np.unique(labels):
            ix = train[labels[train] == g]
            if len(ix) < 3:
                return []
            a[labels == g] -= a[ix].mean(axis=0)
            b[labels == g] -= b[ix].mean(axis=0)
            j = np.flatnonzero(labels[test] == g)
            if len(j) > 1:
                blocks.append(j)
                n_shiftable += len(j)
                shift_energy += np.sum(b[test[j]] ** 2)
        sd = a[train].std(axis=0)
        sd[sd < 1e-10] = 1
        a /= sd
        gram = a[train].T @ a[train] + 0.1 * len(train) * np.eye(a.shape[1])
        beta = np.linalg.solve(gram, a[train].T @ b[train])
        _, _, vt = np.linalg.svd(a[train] @ beta, full_matrices=False)
        energy += np.sum(b[test] ** 2)
        for i, r in enumerate(ranks):
            pred = a[test] @ beta @ vt[:r].T @ vt[:r]
            errors[i] += np.sum((pred - b[test]) ** 2)
            for block in blocks:
                rows, actual = pred[block], b[test[block]]
                comparable[i] += np.sum((rows - actual) ** 2)
                cross = np.sum((rows.sum(0) - rows) * actual) / (len(block) - 1)
                shifted[i] += np.sum(rows**2) + np.sum(actual**2) - 2 * cross
    if energy < 1e-10:
        return []
    return [
        dict(
            rank=r,
            heldout_r2=1 - errors[i] / energy,
            shift_r2=1 - shifted[i] / shift_energy if shift_energy > 1e-10 else np.nan,
            matched_r2=1 - comparable[i] / shift_energy if shift_energy > 1e-10 else np.nan,
            n_shiftable=n_shiftable,
        )
        for i, r in enumerate(ranks)
    ]


def regional(s, out, status, seed):
    if s.roster.empty:
        status("regional", "insufficient", "No retained units")
        return
    labels = s.roster.region.to_numpy()
    mapped = sorted(set(labels) - {"unmapped"})
    if len(mapped) < 2:
        status("regional", "insufficient", "Need simultaneous units in two mapped regions")
        return
    ok = s.common
    x = s.rates[ok]
    conditions = s.events.event_name.to_numpy()[ok]
    for u, v in permutations(mapped, 2):
        a = x[:, :, labels == u]
        b = x[:, :, labels == v]
        rows = predict_regions(a.mean(axis=1), b.mean(axis=1), conditions, seed)
        meta = dict(from_region=u, to_region=v, n_source=a.shape[2], n_target=b.shape[2], n_trials=len(x))
        out["regional_prediction"].extend(dict(**meta, **r) for r in rows)
        if len(x) - len(np.unique(conditions)) >= 6:
            a = a.mean(axis=2)
            b = b.mean(axis=2)
            for k in np.unique(conditions):
                a[conditions == k] -= a[conditions == k].mean(axis=0)
                b[conditions == k] -= b[conditions == k].mean(axis=0)
            for lag in range(min(6, a.shape[1] - 1)):
                q = a[:, : a.shape[1] - lag].ravel()
                t = b[:, lag:].ravel()
                val = np.corrcoef(q, t)[0, 1] if min(q.std(), t.std()) > 1e-10 else np.nan
                out["regional_lag"].append(dict(**meta, delay_s=lag * np.diff(s.edges)[0], residual_r=val))
    for kind, field, detail in [
        (
            "regional",
            "regional_prediction",
            "Need 18 trials, 2 units per region, fold-wise condition coverage and varying targets",
        ),
        ("regional_lags", "regional_lag", "Need six residual degrees of freedom"),
    ]:
        status(
            kind,
            "computed" if out[field] else "insufficient",
            "Predictive association only" if out[field] else detail,
        )


def relative_csd(voltage, spacing_um):
    """Negative spatial second derivative, µV/mm². No conductivity or boundary extrapolation."""
    if not np.isfinite(spacing_um) or spacing_um <= 0:
        raise ValueError("Need positive contact spacing")
    return -np.diff(np.asarray(voltage, float), n=2, axis=-1) / (spacing_um * 0.001) ** 2


def columns(geometry, channel_ids, regions, axis):
    """Only immediate equidistant neighbours in the same physical column and region."""
    other = "x_um" if axis == "y_um" else "y_um"
    groups = {}
    for ch, g in geometry.items():
        if not np.isfinite(float(g.get(axis, np.nan))) or not np.isfinite(float(g.get(other, np.nan))):
            continue
        shank = g.get("shank_id")
        key = ("" if pd.isna(shank) else str(shank).strip(), float(g[other]))
        groups.setdefault(key, []).append((float(g[axis]), ch))
    for (shank, x), points in groups.items():
        points.sort()
        delta = np.diff([p[0] for p in points])
        if len(delta) < 2 or np.any(delta <= 0):
            continue
        for i in range(1, len(points) - 1):
            gap = float(delta[i - 1 : i + 1].mean())
            if not np.isclose(delta[i - 1], delta[i], rtol=1e-5, atol=1e-6):
                continue
            trio = [p[1] for p in points[i - 1 : i + 2]]
            if not set(trio) <= set(channel_ids):
                continue
            region = {regions.get(c) for c in trio}
            if len(region) != 1 or None in region:
                continue
            yield shank, x, points[i][0], gap, trio


def native_input(bundle, rid):
    """The acquisition reference belongs to the actual source stream of the LFP."""
    domain = bundle.lfp_source_domain(rid)
    key = {"LFP": "lfp_input_reference", "WBC": "wb_input_reference"}.get(domain)
    frame = bundle.recordings
    if key is None or key not in frame:
        return False
    ref = frame.loc[frame.recording_id.astype(str).str.strip() == str(rid).strip(), key]
    return len(ref) == 1 and str(ref.iat[0]).strip().lower() == "hardware_native"


def spatial(bundle, s, out, status, csd_axis, baseline):
    wires = {
        str(contact).strip(): dict(tetrode=str(name), wire_index=i)
        for name, group in getattr(bundle, "tetrode_groups", {}).items()
        for i, contact in enumerate(group, 1)
    }
    if not s.roster.empty:
        for i, u in enumerate(s.roster.itertuples()):
            if np.isfinite(u.y_um) and np.isfinite(u.x_um):
                out["spatial_positions"].append(
                    dict(
                        profile_id=u.profile_id,
                        region=u.region,
                        x_um=u.x_um,
                        y_um=u.y_um,
                        contact=str(u.peak_channel_id),
                        **wires.get(str(u.peak_channel_id).strip(), {}),
                    )
                )
    status(
        "geometry",
        "computed" if out["spatial_positions"] else "insufficient",
        f"{len(out['spatial_positions'])} units with physical contact coordinates",
    )
    if not csd_axis:
        status("csd", "disabled", "Confirm laminar orientation with --csd-axis x_um or y_um")
        return
    if not native_input(bundle, s.rid):
        status("csd", "insufficient", "CSD requires hardware_native input on the LFP source stream")
        return
    geom = channel_map(bundle.geometry, s.rid, "LFP")
    if bundle.lfp_source_domain(s.rid) == "WBC":
        geom = {**channel_map(bundle.geometry, s.rid, "WBC"), **geom}
    lf = bundle.lfp_traces(s.rid) if geom and len(s.events) else None
    if lf is None or str(lf["rereference_mode"]).lower() not in ("none", "hardware_native"):
        status("csd", "insufficient", "Need native, non-differenced LFP, geometry and events")
        return
    ch = [str(v).strip() for v in lf["channel_ids"]]
    if len(set(ch)) != len(ch):
        raise ValueError("Duplicate channels in locked LFP")
    mapping = channels(bundle, s.rid, "LFP")
    if bundle.lfp_source_domain(s.rid) == "WBC":
        mapping = {**channels(bundle, s.rid, "WBC"), **mapping}
    pairs = list(columns(geom, ch, mapping, csd_axis))
    if not pairs:
        status("csd", "insufficient", "No complete, mapped, evenly spaced within-column contact triplets")
        return
    clock = ExposureClock.from_bundle(bundle, s.rid, domain="LFP")
    t = s.events.event_time_s.to_numpy()
    names = s.events.event_name.to_numpy()
    fs = lf["fs_hz"]
    traces = lf["traces_uV"]
    for name in np.unique(names):
        onsets = t[names == name]
        before, after = onsets, onsets + s.edges[-1]
        base_start = onsets + baseline[0]
        base_stop = onsets + baseline[1]

        # The timestamp at the left edge belongs to the window, the right edge does not.
        def indices(offsets):
            grid = (onsets[:, None] + np.asarray(offsets)[None, :] - lf["start_time_s"]) * fs
            return np.ceil(grid - 8 * np.finfo(float).eps * np.maximum(1, np.abs(grid))).astype(int)

        edges = indices(s.edges)
        base_edges = indices(baseline)
        if np.any(np.diff(edges, axis=1) <= 0):
            continue
        valid = (edges[:, 0] >= 0) & (edges[:, -1] <= len(traces))
        valid &= (base_start >= lf["start_time_s"] - 1e-10) & (
            after <= lf["start_time_s"] + len(traces) / fs + 1e-10
        )
        valid &= (base_edges[:, 0] >= 0) & (base_edges[:, 1] > base_edges[:, 0])
        coverage = {}
        for k in ch:
            spans = clock.clean_spans(clock.active_start_s, clock.active_stop_s, mask_key=k)
            coverage[k] = inside(spans, before, after) & inside(spans, base_start, base_stop)
        for shank, x, depth, spacing, trio in pairs:
            clean = valid & np.logical_and.reduce([coverage[c] for c in trio])
            ids = [ch.index(c) for c in trio]
            estimates = []
            pre_values = []
            for edge, prior in zip(edges[clean], base_edges[clean]):
                pre = traces[prior[0] : prior[1], :][:, ids]
                if not np.isfinite(pre).all():
                    continue
                voltage = traces[edge[0] : edge[-1], :][:, ids]
                if not np.isfinite(voltage).all():
                    continue
                csd = relative_csd(voltage, spacing).ravel()
                pre_values.append(relative_csd(pre, spacing).mean())
                estimates.append(np.add.reduceat(csd, edge[:-1] - edge[0]) / np.diff(edge))
            if len(estimates) < 3:
                continue
            for j, value in enumerate(np.mean(estimates, axis=0)):
                out["laminar_csd"].append(
                    dict(
                        condition=name,
                        region=mapping[trio[1]],
                        shank=shank,
                        column_um=x,
                        coordinate_um=depth,
                        axis=csd_axis,
                        spacing_um=spacing,
                        contact=trio[1],
                        lower=trio[0],
                        upper=trio[2],
                        n_trials=len(estimates),
                        center_s=np.mean(s.edges[j : j + 2]),
                        relative_csd_uv_mm2=value,
                        baseline_uv_mm2=np.mean(pre_values),
                        change_uv_mm2=value - np.mean(pre_values),
                    )
                )
    status(
        "csd",
        "computed" if out["laminar_csd"] else "insufficient",
        "Negative second derivative in µV/mm²"
        if out["laminar_csd"]
        else "Fewer than three clean events or invalid sample grid",
    )
