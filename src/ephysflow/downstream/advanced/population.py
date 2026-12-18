"""Synchronous population geometry, residual assemblies, and trial-shift corrected correlograms."""

from __future__ import annotations
import numpy as np
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, squareform


def demix(means, trials=None):
    """First dPC per marginalization. The stimulus term includes time interaction.

    The trial residual covariance estimates the noise contribution to the Gram
    matrix of the condition means, allowing different repetition counts.
    """
    x = means - means.mean(axis=(0, 1), keepdims=True)
    t = x.mean(axis=0, keepdims=True)
    flat = x.reshape(-1, x.shape[-1])
    gram = flat.T @ flat
    # The centered design has at most C*T-1 independent observations.
    dimension = min(flat.shape[0] - 1, flat.shape[1])
    ridge = 0.01 * np.trace(gram) / max(1, dimension)
    if ridge <= 0:
        return {}
    if trials is not None:
        for sample in trials:
            n = len(sample)
            if n < 2:
                return {}
            noise = (sample - sample.mean(axis=0)).reshape(-1, flat.shape[1])
            gram += (noise.T @ noise) / (n * (n - 1))
    inverse = np.linalg.solve(gram + ridge * np.eye(len(gram)), flat.T)
    result = {}
    for label, m in [("time", t), ("condition", x - t)]:
        target = np.broadcast_to(m, x.shape).reshape(flat.shape)
        pred = flat @ (inverse @ target)
        if np.linalg.norm(pred) < 1e-10:
            continue
        _, _, vt = np.linalg.svd(pred, full_matrices=False)
        vector = vt[0]
        if vector[np.argmax(abs(vector))] < 0:
            vector = -vector
        result[label] = (pred @ vector).reshape(x.shape[:2])
    return result


def residuals(x, y):
    z = np.zeros_like(x, dtype=float)
    for name in np.unique(y):
        ix = y == name
        z[ix] = x[ix] - x[ix].mean(axis=0)
    return z


def parallel_analysis(x, y, seed, n_shuffles=99):
    """Condition-preserving independent trial permutations. Screen against the maximum null eigenvalue."""
    z = residuals(x, y)
    sd = z.std(axis=0)
    z = np.divide(z, sd, out=np.zeros_like(z), where=sd > 1e-10)
    rng = np.random.default_rng(seed)

    def cov(a):
        return a.T @ a / len(a)

    values, vectors = np.linalg.eigh(cov(z))
    null = []
    for _ in range(n_shuffles):
        shuffled = z.copy()
        for name in np.unique(y):
            ix = y == name
            shuffled[ix] = rng.permuted(z[ix], axis=0)
        null.append(np.linalg.eigvalsh(cov(shuffled))[-1])
    threshold = float(np.quantile(null, 0.95, method="higher"))
    basis = vectors[:, values > threshold + 1e-10][:, ::-1]
    return basis, values[::-1], threshold, z


def correlogram(fine, labels, limit):
    """Same-trial count products minus all different-trial products of the same condition.

    Output is extra count pairs per bin pair. No bins across trials or through gaps.
    Positive lag means the second unit follows the first.
    """
    for lag in range(-limit, limit + 1):
        raw = 0.0
        shift = 0.0
        den = 0
        for name in np.unique(labels):
            a = fine[labels == name]
            n, width, p = a.shape
            if n < 2:
                continue
            earlier = a[:, max(0, -lag) : width - max(0, lag)]
            r = a[:, max(0, lag) : width - max(0, -lag)]
            coinc = earlier.reshape(-1, p).T @ r.reshape(-1, p)
            raw += coinc
            shift += (earlier.sum(axis=0).T @ r.sum(axis=0) - coinc) / (n - 1)
            den += n * (width - abs(lag))
        if den:
            yield lag, raw / den, (raw - shift) / den


def run_population(s, out, status, seed):
    ix = s.common
    n = int(ix.sum())
    p = len(s.roster)
    if n < 4 or p < 2:
        status("population", "insufficient", f"{n} complete trials, {p} simultaneous units")
        return
    events = s.events[ix]
    y = events.event_name.to_numpy(str)
    names = np.unique(y)
    ids = s.roster.profile_id.to_numpy()
    rates = s.rates[ix]
    times = (s.edges[1:] + s.edges[:-1]) / 2
    means = np.stack([rates[y == name].mean(axis=0) for name in names])
    flat = means.reshape(-1, p)
    if np.linalg.norm(flat - flat.mean(axis=0)) < 1e-9:
        status("population", "insufficient", "No variation across time bins")
        return
    model = PCA(n_components=min(flat.shape), svd_solver="full").fit(flat)
    scores = model.transform(flat)
    frac = model.explained_variance_ratio_
    out["population_spectrum"].extend(
        dict(component=i + 1, variance_fraction=f, participation_ratio=1 / np.sum(frac**2))
        for i, f in enumerate(frac)
    )
    for i, key in enumerate(ids):
        out["population_loadings"].append(
            dict(profile_id=key, **{f"pc{j + 1}": v for j, v in enumerate(model.components_[:3, i])})
        )
    states = squareform(pdist(flat, "euclidean")) / np.sqrt(p)
    counts = [(y == k).sum() for k in names]
    demixed = demix(means, [rates[y == v] for v in names]) if len(names) > 1 and min(counts) >= 3 else {}
    status(
        "demixed_pca",
        "computed" if demixed else "insufficient",
        "Two or more conditions with at least three complete trials required"
        if not demixed
        else f"Time and condition including time interaction. {p} units, {len(flat)} condition-time points, 1 axis per nonzero marginal.",
    )
    for i, point in enumerate(scores):
        j, b = divmod(i, len(times))
        out["population_path"].append(
            dict(
                condition=names[j],
                n_trials=counts[j],
                center_s=times[b],
                **{f"pc{k + 1}": v for k, v in enumerate(point[:3])},
                **{"dpc_" + label: values[j, b] for label, values in demixed.items()},
            )
        )
        for k in range(i + 1, len(scores)):
            out["state_distances"].append(
                dict(
                    condition_a=names[j],
                    condition_b=names[k // len(times)],
                    time_a_s=times[b],
                    time_b_s=times[k % len(times)],
                    rms_rate_distance_hz=states[i, k],
                )
            )
    status("population", "computed", f"{n} trials, {p} simultaneous units, {len(names)} conditions")
    trial = rates.mean(axis=1)
    z = residuals(trial, y)
    sd = z.std(axis=0)
    denom = n * np.outer(sd, sd)
    noise = np.divide(z.T @ z, denom, out=np.full_like(denom, np.nan), where=denom > 1e-12)
    if n - len(names) < 6:
        noise[:] = np.nan
    if n >= 20 and p >= 3 and n - len(names) >= 10 and np.sum(sd > 0) >= 2:
        basis, values, thr, z_norm = parallel_analysis(trial, y, seed)
        status(
            "ensemble",
            "computed",
            f"{basis.shape[1]} components above the 95th percentile of 99 shuffled maxima",
        )
        for j, v in enumerate(values):
            out["ensemble_spectrum"].append(
                dict(component=j + 1, eigenvalue=v, null_max_q95=thr, selected=j < basis.shape[1])
            )
        for j, w in enumerate(basis.T):
            out["ensemble_weights"].extend(
                dict(assembly=j + 1, profile_id=key, weight=val) for key, val in zip(ids, w)
            )
            expression = (z_norm @ w) ** 2 - (z_norm**2) @ (w**2)
            out["ensemble_expression"].extend(
                dict(assembly=j + 1, stimulus_id=e, expression=v) for e, v in zip(events.event_id, expression)
            )
    else:
        status(
            "ensemble",
            "insufficient",
            "Need 3 simultaneous units, 20 complete trials, 10 residual degrees of freedom and 2 varying units",
        )
    # Bound output and computation before allocating a dense correlogram array.
    if p > 256 or not any(v >= 2 for v in counts):
        status(
            "ccg",
            "insufficient",
            "Need repeated trials and at most 256 simultaneous units for full pair export",
        )
        return
    step = 0.005
    width = int(np.floor(s.edges[-1] / step + 1e-8))
    if width < 3 or n * width * p > 30000000:
        status("ccg", "insufficient", "Need 3 complete 5 ms bins and at most 30M cells")
        return
    edges = events.event_time_s.to_numpy()[:, None] + np.arange(width + 1) * step
    fine = np.stack(
        [np.diff(np.searchsorted(s.trains[k], edges), axis=1) for k in s.roster.unit_key], axis=-1
    ).astype(float)
    from ..quality import session_overlaps
    alerts = session_overlaps(s)
    left, right = np.triu_indices(p, k=1)
    regions = s.roster.region.to_numpy()
    for lag, raw, excess in correlogram(fine, y, min(5, width - 1)):
        for i, j in zip(left, right):
            out["pair_ccg"].append(
                dict(
                    profile_a=ids[i],
                    profile_b=ids[j],
                    overlap_alert=(ids[i], ids[j]) in alerts,
                    lag_ms=lag * 5,
                    raw_pairs_per_bin=raw[i, j],
                    excess_pairs_per_bin=excess[i, j],
                )
            )
            if not lag:
                out["pair_synchrony"].append(
                    dict(
                        profile_a=ids[i],
                        profile_b=ids[j],
                        overlap_alert=(ids[i], ids[j]) in alerts,
                        region_a=regions[i],
                        region_b=regions[j],
                        same_contact=s.roster.peak_channel_id.iat[i] == s.roster.peak_channel_id.iat[j],
                        residual_correlation=noise[i, j],
                        excess_zero_lag=excess[i, j],
                        n_trials=n,
                    )
                )
    status("ccg", "computed", f"{len(left)} pairs, trial-shift corrected. Same-contact pairs flagged. {len(alerts)} overlap alerts.")
