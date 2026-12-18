"""P0. Single-unit profiles and independent replication checks for exploratory families."""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from ..taxonomy import PhenotypeTaxonomyEngine

WIDTH = "trough_to_peak_ms_upsampled"
HALF = "negative_half_width_ms_upsampled"
ACT = ["log_rate", "cv2", "short_isi"]


def embedding_features(has_event):
    return [WIDTH, HALF, "full_log_rate", "full_cv2", "full_short_isi"] + (
        ["train_change_hz"] if has_event else []
    )


WAVE_TIMES = np.linspace(-0.4, 0.9, 66)
ACG_MS = np.arange(0, 101, 2)
ISI_EDGES_MS = np.r_[0.0, np.geomspace(0.5, 2000.0, 49), np.inf]


def acg(trains):
    """Positive-lag conditional rate in 2 ms bins. Reference exposure ends at each mask boundary."""
    counts = np.zeros(len(ACG_MS) - 1)
    exposure = counts.copy()
    for s, stop in trains:
        if not len(s):
            continue
        for j in range(0, len(s), 8192):
            q = s[j : j + 8192]
            limits = q[:, None] + ACG_MS / 1000
            counts += np.diff(np.searchsorted(s, limits), axis=1).sum(axis=0)
            exposure += np.diff(np.minimum(limits, stop), axis=1).sum(axis=0)
        counts[0] -= len(s)
    return np.divide(counts, exposure, out=np.full_like(counts, np.nan), where=exposure > 0)


def timing(session, u, metrics):
    key = u.unit_key
    tr = session.trains[key]
    segments = []
    bins = []
    spectra = []
    a, b = session.span
    valid = np.isfinite(metrics.loc[(key, "all"), "firing_rate_hz"])
    for lo, hi in session.clock.clean_spans(a, b, mask_key=u.mask_key) if valid else []:
        s = tr[np.searchsorted(tr, lo) : np.searchsorted(tr, hi)]
        segments.append((s, hi))
        edges = lo + np.arange(1 + int(np.floor(hi - lo)))
        bins.extend(np.diff(np.searchsorted(s, edges)))
        # Count-based periodicity screen in non-overlapping clean two-second segments.
        blocks = int((hi - lo) // 2)
        if blocks:
            train = np.diff(np.searchsorted(s, lo + np.arange(400 * blocks + 1) * 0.005)).reshape(blocks, 400)
            centered = (train - train.mean(axis=1, keepdims=True)) * np.hanning(400)
            spectra.append(np.abs(np.fft.rfft(centered, axis=1)[:, 4:81]) ** 2)
    isi = np.concatenate([np.diff(x) for x, _ in segments]) if segments else np.array([])
    v = acg(segments)
    for name, p in zip(["full", "early", "late"], ["all", "first", "last"]):
        m = metrics.loc[(key, p)]
        rate = m.firing_rate_hz
        rec = {
            f"{name}_spikes": m.n_spikes,
            f"{name}_exposure_s": m.valid_duration_s,
            f"{name}_rate_hz": rate,
            f"{name}_log_rate": np.log1p(rate),
            f"{name}_cv2": m.isi_cv2,
            f"{name}_short_isi": m.burst_isi_fraction,
        }
        if name == "full":
            out = dict(
                isi_cv=m.isi_cv,
                local_variation=m.isi_lv,
                median_isi_ms=m.isi_median_s * 1000,
                fano_1s=np.var(bins, ddof=1) / np.mean(bins)
                if len(bins) >= 10 and np.mean(bins) > 0
                else np.nan,
                n_fano_bins=len(bins),
                pause_fraction_500ms=np.mean(isi >= 0.5) if len(isi) >= 4 else np.nan,
                burst_fraction_8ms=np.mean(isi <= 0.008) if len(isi) >= 4 else np.nan,
            )
            # A peak-to-background contrast is a descriptive ACG feature, not a periodicity test.
            if m.n_spikes >= 100 and np.isfinite(v).all() and v[10:].mean() > 0:
                out["acg_peak_20_100_ms"] = ACG_MS[10 + v[10:].argmax()] + 1
                out["acg_peak_to_mean"] = v[10:].max() / v[10:].mean()
        out.update(rec)
    if spectra and sum(map(len, spectra)) >= 5 and out["full_spikes"] >= 100:
        power = np.vstack(spectra).mean(axis=0)
        if power.mean() > 0:
            out["rhythm_peak_hz"] = 2 + 0.5 * int(np.argmax(power))
            out["rhythm_peak_to_mean"] = float(power.max() / power.mean())
    out["activity_estimable"] = bool(valid)
    if not valid:
        out["n_fano_bins"] = np.nan
        return out, v, np.full(len(ISI_EDGES_MS) - 1, np.nan)
    return out, v, np.histogram(isi * 1000, bins=ISI_EDGES_MS)[0]


def template(waveforms, u):
    if waveforms.empty or not {"unit_key", "time_ms", "mean_uV"} <= set(waveforms):
        return None
    w = waveforms[waveforms.unit_key == u.unit_key]
    if "channel_id" in w:
        w = w[w.channel_id.astype(str) == str(u.peak_channel_id)]
    w = w.sort_values("time_ms")
    if len(w) < 5:
        return None
    t = w.time_ms.to_numpy(float)
    y = w.mean_uV.to_numpy(float)
    if not np.isfinite(y).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        return None

    y = y - np.median(y[: max(1, len(y) // 10)])
    i = int(y.argmin())
    t = t - t[i]
    if t[0] > -0.4 or t[-1] < 0.9 or y[i] >= 0:
        return None
    grid = np.interp(WAVE_TIMES, t, y)
    return grid


def response(s, i, event):
    n = len(s.edges) - 1
    mask = (s.events.event_name.to_numpy() == event) & s.valid[:, i]
    idx = s.events.trial_index.to_numpy(int)
    curves = {}
    d = {}
    for label, ok in [("all", mask), ("train", mask & (idx % 2 == 0)), ("test", mask & (idx % 2 == 1))]:
        vals = s.counts[ok, :, i] / np.diff(s.edges) - s.baseline[ok, i, None]
        mean = vals.mean(axis=0) if len(vals) else np.full(n, np.nan)
        curves[label] = mean
        d[label + "_n_trials"] = len(vals)
        d[label + "_change_hz"] = mean.mean()
    c = curves["all"]
    if mask.any():
        peak = int(np.abs(c).argmax())
        d.update(
            peak_change_hz=c[peak],
            peak_time_s=(s.edges[peak] + s.edges[peak + 1]) / 2,
            signed_auc_spikes=float(c @ np.diff(s.edges)),
        )
        if abs(c[peak]) > 0:
            above = c * np.sign(c[peak]) >= abs(c[peak]) / 2
            left = peak
            right = peak + 1
            while left and above[left - 1]:
                left -= 1
            while right < n and above[right]:
                right += 1
            d.update(half_peak_onset_s=s.edges[left], half_peak_duration_s=s.edges[right] - s.edges[left])
    train, test = curves["train"], curves["test"]
    if min(d["train_n_trials"], d["test_n_trials"]) >= 4 and np.std(train) > 1e-10 and np.std(test) > 1e-10:
        d["split_curve_r"] = float(np.corrcoef(train, test)[0, 1])
    return d, curves


def extract(s, waveforms, event):
    if s.roster.empty:
        return []
    metrics = None
    if s.span:
        a, b = s.span
        mid = (a + b) / 2.0
        windows = pd.DataFrame(
            dict(window_id=["all", "first", "last"], start_s=[a, a, mid], stop_s=[b, mid, b])
        )
        metrics = s.clock.measure_spike_trains(
            s.trains,
            windows,
            mask_key_by_entity=dict(zip(s.roster.unit_key, s.roster.mask_key)),
            min_valid_fraction=0.75,
        ).set_index(["unit_key", "window_id"])
    result = []
    for i, u in enumerate(s.roster.itertuples()):
        row = {
            k: getattr(u, k, np.nan)
            for k in [
                "recording_id",
                "unit_key",
                "unit_id",
                "region",
                "animal_id",
                "group",
                "peak_channel_id",
                WIDTH,
                HALF,
                "peak_to_trough_ratio_upsampled",
                "waveform_metric_valid",
                "quality_grade",
                "auto_tier",
                "rp_status",
                "kilosort_label",
                "x_um",
                "y_um",
                "snr",
            ]
        }
        if hasattr(u, "merge_parents"):
            row["merge_parents"] = u.merge_parents
        if not hasattr(u, "waveform_metric_valid"):
            row["waveform_metric_valid"] = True
        if metrics is not None:
            out, v, hist = timing(s, u, metrics)
            row.update(out)
        else:
            row["activity_estimable"] = False
            v = np.full(len(ACG_MS) - 1, np.nan)
            hist = np.full(len(ISI_EDGES_MS) - 1, np.nan)
        wave = template(waveforms, u)
        if wave is not None:
            row["repolarization_uv_per_ms"] = (
                np.interp(0.2, WAVE_TIMES, wave) - np.interp(0, WAVE_TIMES, wave)
            ) / 0.2
            row["template_pp_uv"] = np.ptp(wave)
        effect, curves = response(s, i, event)
        row.update(effect)
        result.append((row, v, wave, curves, hist))
    return result


def independent_features(sub, curves, kind, side, min_spikes, min_trials):
    """Fit and test use disjoint time segments or original odd and even trial numbers."""
    frame = sub[["recording_id", "unit_key", "animal_id"]].copy()
    if kind == "activity":
        half = ["early", "late"][side]
        for key in ACT:
            frame[key] = sub[half + "_" + key].where(sub[half + "_spikes"] >= min_spikes)
        return frame, ACT
    f = ["shape_" + str(i) for i in range(4)]
    part = ["train", "test"][side]
    x = curves[part][sub.index]
    # Four prespecified intervals preserve polarity without fitting a basis on validation trials.
    agg = np.column_stack([y.mean(axis=1) for y in np.array_split(x, 4, axis=1)])
    length = np.linalg.norm(agg, axis=1)
    ok = (sub[part + "_n_trials"].to_numpy() >= min_trials) & (length > 1e-8)
    frame[f] = np.divide(agg, length[:, None], out=np.full_like(agg, np.nan), where=ok[:, None])
    return frame, f


def check_family(engine, sub, curves, kind, recordings, min_spikes, min_trials):
    frames = []
    for side in range(2):
        df, features = independent_features(sub, curves, kind, side, min_spikes, min_trials)
        frames.append(df)
    ok = frames[0][features].notna().all(axis=1) & frames[1][features].notna().all(axis=1)
    # Presence of measurements, never a held-out effect direction, determines the comparison roster.
    roster = frames[0].index[ok]
    eligible = sub.loc[roster]
    out = pd.Series("insufficient_data", index=sub.index, dtype=object)
    details = []
    summary = dict(
        family=kind,
        n_eligible=int(ok.sum()),
        n_animals=eligible.animal_id.nunique(),
        selected_k=1,
        replication_ari=np.nan,
        reason="insufficient_units_or_animals",
    )
    if ok.sum() < 20 or eligible.animal_id.nunique() < 2:
        return out, details, summary
    fits = []
    for j, df in enumerate(frames):
        selected = df.loc[roster].copy()
        if any(selected[f].nunique() < 2 for f in features) or len(selected[features].drop_duplicates()) < 10:
            summary["reason"] = "degenerate_features"
            return out, details, summary
        res, diag, meta = engine.fit_feature_strata(selected, features, family=kind, recordings_df=recordings)
        fits.append((res.set_index("unit_key")[kind + "_cluster"].reindex(eligible.unit_key), meta["best_k"]))
        for row in diag.to_dict("records"):
            details.append(dict(**row, family=kind, split=["discovery", "replication"][j]))
    (y, k), (z, j) = fits
    out.loc[roster] = "no_stable_split"
    summary.update(discovery_k=k, replication_k=j, reason="no_consensus")
    if k > 1 and k == j:
        certain = ~(y.str.endswith("_ambiguous") | z.str.endswith("_ambiguous"))
        ari = adjusted_rand_score(y[certain], z[certain]) if certain.sum() else np.nan
        summary.update(replication_ari=ari, n_compared=int(certain.sum()))
        if (
            ari >= 0.7
            and certain.mean() >= 0.8
            and all(t[certain].nunique() == k and t[certain].value_counts().min() >= 5 for t in [y, z])
        ):
            summary.update(selected_k=k, reason="replicated_exploratory")
            out.loc[roster] = y.values
    return out, details, summary


def profile_tables(records, recordings, edges, seed, min_spikes, min_trials, umap, *, has_event=True):
    entries, acg_values, templates, curves, hists = zip(*records)
    profiles = pd.DataFrame(entries).reset_index(drop=True)
    profiles.insert(0, "profile_id", np.arange(1, len(profiles) + 1))
    if profiles.unit_key.duplicated().any():
        raise ValueError("Expected unique canonical unit keys.")
    for phase in ("early", "late"):
        for suffix in ["spikes", *ACT]:
            if phase + "_" + suffix not in profiles:
                profiles[phase + "_" + suffix] = np.nan
    for col in [
        "full_rate_hz",
        "full_cv2",
        "full_short_isi",
        "full_log_rate",
        "template_pp_uv",
        "split_curve_r",
    ]:
        if col not in profiles:
            profiles[col] = np.nan
    curves = {k: np.vstack([c[k] for c in curves]) for k in ["all", "train", "test"]}
    engine = PhenotypeTaxonomyEngine(random_seed=seed)
    diag = []
    summary = []
    waves = []
    for region, sub in profiles.groupby("region", sort=True):
        positions = sub.index
        assigned, checks, meta = engine.fit_waveform_strata(sub, recordings_df=recordings)
        profiles.loc[positions, "waveform_group"] = assigned.waveform_cluster.values
        profiles.loc[positions, "waveform_confidence"] = assigned.waveform_cluster_posterior.values
        summary.append(
            dict(
                region=region,
                family="waveform",
                n_eligible=meta["n_valid"],
                n_animals=sub.animal_id.nunique(),
                selected_k=meta["best_k"],
                reason=meta["selection_reason"],
            )
        )
        diag.extend(
            dict(region=region, family="waveform", split="morphology", **r) for r in checks.to_dict("records")
        )
        wave_summary = summary[-1]
        good = [i for i in positions if templates[i] is not None]
        if good:
            y = np.stack([templates[i] for i in good])
            x = y / np.abs(y).max(axis=1)[:, None]
            waves.append(
                pd.DataFrame(
                    dict(
                        profile_id=np.repeat(profiles.loc[good, "profile_id"], len(WAVE_TIMES)),
                        time_from_trough_ms=np.tile(WAVE_TIMES, len(good)),
                        template_uv=y.ravel(),
                        normalized=x.ravel(),
                    )
                )
            )
            if len(good) >= 3 and np.var(x, axis=0).sum() > 1e-10:
                pca = PCA(n_components=2, svd_solver="full").fit(x)
                profiles.loc[good, ["wave_pc1", "wave_pc2"]] = pca.transform(x)
                for j, v in enumerate(pca.explained_variance_ratio_):
                    wave_summary["wave_pc" + str(j + 1) + "_variance_fraction"] = v
        for kind in ["activity", "response"]:
            labels, checks, meta = check_family(engine, sub, curves, kind, recordings, min_spikes, min_trials)
            profiles.loc[positions, kind + "_group"] = labels.values
            summary.append(dict(region=region, **meta))
            diag.extend(dict(region=region, **r) for r in checks)
        feat = embedding_features(has_event)
        z = sub[feat].replace([np.inf, -np.inf], np.nan).dropna()
        wave_summary.update(joint_n_complete=len(z), joint_feature_names=",".join(feat))
        if len(z) >= 3 and z.nunique().max() > 1:
            x = StandardScaler().fit_transform(z)
            projection = PCA(2, svd_solver="full").fit(x)
            profiles.loc[z.index, ["joint_pc1", "joint_pc2"]] = projection.transform(x)
            for j, v in enumerate(projection.explained_variance_ratio_):
                wave_summary["joint_pc" + str(j + 1) + "_variance_fraction"] = v
            if umap and len(z) >= 20:
                from .embedding import project

                profiles.loc[z.index, ["umap1", "umap2"]] = project(x, seed)
    n = len(profiles)
    tables = {
        "unit_profiles": profiles,
        "cluster_selection": pd.DataFrame(summary),
        "profile_isi": pd.DataFrame(
            dict(
                profile_id=np.repeat(profiles.profile_id, len(ISI_EDGES_MS) - 1),
                lower_ms=np.tile(ISI_EDGES_MS[:-1], n),
                upper_ms=np.tile(np.r_[ISI_EDGES_MS[1:-1], np.nan], n),
                intervals=np.array(hists).ravel(),
            )
        ),
        "profile_acg": pd.DataFrame(
            dict(
                profile_id=np.repeat(profiles.profile_id, len(ACG_MS) - 1),
                lag_ms=np.tile(ACG_MS[:-1] + 1, n),
                conditional_hz=np.array(acg_values).ravel(),
            )
        ),
        "profile_curves": pd.DataFrame(
            dict(
                profile_id=np.repeat(profiles.profile_id, len(edges) - 1),
                time_s=np.tile((edges[1:] + edges[:-1]) / 2, n),
                **{k + "_hz": v.ravel() for k, v in curves.items()},
            )
        ),
    }
    if waves:
        tables["profile_templates"] = pd.concat(waves, ignore_index=True)
    if diag:
        tables["cluster_diagnostics"] = pd.DataFrame(diag)
    keys = [
        "region",
        "animal_id",
        "group",
        "recording_id",
        "waveform_group",
        "activity_group",
        "response_group",
    ]
    tables["joint_profiles"] = (
        profiles.groupby(keys, observed=True, dropna=False)
        .agg(
            units=("profile_id", "size"),
            even_change_hz=("test_change_hz", "mean"),
            rate_hz=("full_rate_hz", "mean"),
            cv2=("full_cv2", "mean"),
        )
        .reset_index()
    )
    # Profile groups are descriptive. Preserve unit counts and equal recording weighting within animal.
    region_keys = ["region", "group", "animal_id", "recording_id"]
    by = []
    for family in ("waveform", "activity", "response"):
        field = family + "_group"
        for (region, group, animal, rid), d in profiles.groupby(region_keys, observed=True):
            names = sorted(profiles.loc[profiles.region == region, field].unique())
            for label in names:
                selected = d[d[field] == label]
                by.append(
                    dict(
                        region=region,
                        group=group,
                        animal_id=animal,
                        recording_id=rid,
                        family=family,
                        label=label,
                        units=len(selected),
                        total=len(d),
                        fraction_all=len(selected) / len(d),
                        even_change_hz=selected.test_change_hz.mean(),
                        mean_cv2=selected.full_cv2.mean(),
                    )
                )
    tables["animal_group_profiles"] = (
        pd.DataFrame(by)
        .groupby(["region", "group", "animal_id", "family", "label"], observed=True)
        .agg(
            fraction_all=("fraction_all", "mean"),
            units=("units", "sum"),
            total=("total", "sum"),
            even_change_hz=("even_change_hz", "mean"),
            mean_cv2=("mean_cv2", "mean"),
        )
        .reset_index()
    )
    return tables
