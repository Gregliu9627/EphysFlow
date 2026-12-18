"""P1. Within-session blocked prediction. All preprocessing and fitting is fold-local."""

from __future__ import annotations
import numpy as np
from scipy.special import xlogy
from sklearn.linear_model import PoissonRegressor


def folds(y, continuous=False):
    """Three contiguous blocks, purging an adjacent trial on either side of the test block."""
    if len(y) < 18:
        return []
    if not continuous and (len(np.unique(y)) < 2 or np.unique(y, return_counts=True)[1].min() < 5):
        return []
    blocks = []
    for test in np.array_split(np.arange(len(y)), 3):
        train = np.flatnonzero((np.arange(len(y)) < test[0] - 1) | (np.arange(len(y)) > test[-1] + 1))
        if continuous:
            if np.std(y[train]) < 1e-10:
                return []
        elif any(np.count_nonzero(y[train] == v) < 3 for v in np.unique(y)):
            return []
        blocks.append((train, test))
    return blocks


def predict(x, y, train, test, continuous):
    """Fixed ridge penalty. Categorical prediction uses inverse class frequency weights."""
    z = x[train]
    mu = z.mean(0)
    sd = z.std(0)
    sd[sd < 1e-10] = 1
    z = (z - mu) / sd
    if continuous:
        response = y[train, None].astype(float)
        w = np.ones(len(z))
    else:
        classes = np.unique(y)
        response = (y[train, None] == classes).astype(float)
        count = response.sum(axis=0)
        if not count.min():
            raise ValueError("No training observations for a test class")
        w = (response @ (1 / count)) * len(z) / len(classes)
    intercept = np.average(response, axis=0, weights=w)
    center = np.average(z, axis=0, weights=w)
    design = z - center
    beta = np.linalg.solve(
        design.T @ (design * w[:, None]) + len(z) * 0.1 * np.eye(x.shape[-1]),
        design.T @ ((response - intercept) * w[:, None]),
    )
    score = ((test - mu) / sd - center) @ beta + intercept
    return (score[..., 0] if continuous else classes[score.argmax(axis=-1)]), beta


def score(y, pred, continuous):
    if continuous:
        return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    return float(np.mean([np.mean(pred[y == v] == v) for v in np.unique(y)]))


def blocked_score(x, y, split, continuous):
    p = np.empty_like(y)
    for train, test in split:
        p[test], _ = predict(x, y, train, x[test], continuous)
    return score(y, p, continuous)


def poisson(train_counts, test_counts, train_y, test_y, continuous):
    if continuous:
        mean = np.mean(train_y)
        sd = np.std(train_y)
        a = (train_y[:, None] - mean) / sd
        b = (test_y[:, None] - mean) / sd
    else:
        vals = np.unique(train_y)
        a = (train_y[:, None] == vals).astype(float)
        b = (test_y[:, None] == vals).astype(float)
    mu = train_counts.mean(axis=0)
    estimates = np.zeros_like(test_counts, dtype=float)
    for i in np.flatnonzero(mu > 0):
        model = PoissonRegressor(alpha=0.1, max_iter=250, tol=1e-6)
        estimates[:, i] = model.fit(a, train_counts[:, i]).predict(b)

    def deviance(est):
        est = np.maximum(est, 1e-9)
        return 2 * (xlogy(test_counts, test_counts / est) - test_counts + est).sum(axis=0)

    return deviance(estimates), deviance(mu), mu > 0


def shift_scores(full, y, split, continuous, seed):
    """Yield signed non-adjacent circular lags with admissible training folds."""
    rng = np.random.default_rng(seed)
    used = 0
    for shift in rng.permutation(np.arange(2, len(y) - 1)):
        yp = np.roll(y, int(shift))
        if folds(yp, continuous):
            lag = int(shift if shift <= len(y) // 2 else shift - len(y))
            yield lag, blocked_score(full, yp, split, continuous)
            used += 1
            if used == 199:
                return


def run_models(s, out, status, seed, targets, continuous):
    keep = s.common.copy()
    if targets is not None:
        sub = targets[targets.recording_id == s.rid].set_index("event_id").target
        y = s.events.event_id.astype(str).str.strip().map(sub)
        keep &= y.notna().to_numpy()
        y = y[keep].to_numpy(float if continuous else str)
    else:
        y = s.events.loc[keep, "event_name"].to_numpy(str)
    split = folds(y, continuous)
    if not split:
        status(
            "prediction",
            "insufficient",
            f"{len(y)} usable rows. Need 18 trials, varying targets and for classification at least 5 per class with 3 per training fold",
        )
        return
    counts = s.counts[keep].sum(axis=1)
    events = s.events[keep].event_id.to_numpy()
    # Re-bin the observed spike times at equal width instead of merging unequal groups.
    n_bins = min(16, s.counts.shape[1])
    edges = np.linspace(0, s.edges[-1], n_bins + 1)
    centers = (edges[:-1] + edges[1:]) * 0.5
    if n_bins == s.counts.shape[1]:
        x = s.rates[keep]
    else:
        bounds = s.events.loc[keep, "event_time_s"].to_numpy()[:, None] + edges
        x = (
            np.stack(
                [np.diff(np.searchsorted(s.trains[key], bounds), axis=1) for key in s.roster.unit_key],
                axis=-1,
            )
            / np.diff(edges)[None, :, None]
        )
    full = counts / s.edges[-1]
    preds = np.empty_like(y)
    temporal = np.empty((n_bins, len(y), n_bins), dtype=y.dtype)
    weights = []
    deviances = []
    for fold, (train, test) in enumerate(split):
        preds[test], beta = predict(full, y, train, full[test], continuous)
        weights.append(np.linalg.norm(beta, axis=1))
        for j in test:
            out["prediction_trials"].append(
                dict(stimulus_id=events[j], fold=fold, observed=str(y[j]), prediction=str(preds[j]))
            )
        for i in range(n_bins):
            temporal[i, test], _ = predict(x[:, i], y, train, x[test], continuous)
        deviances.append(poisson(counts[train], counts[test], y[train], y[test], continuous))
    metric = "R2" if continuous else "balanced_accuracy"
    score_full = score(y, preds, continuous)
    null = []
    for lag, result in shift_scores(full, y, split, continuous, seed):
        null.append(result)
        out["prediction_shifts"].append(dict(lag_trials=lag, score=result))
    out["prediction_scores"].append(
        dict(
            metric=metric,
            heldout=score_full,
            n_trials=len(y),
            n_units=full.shape[1],
            n_shifts=len(null),
            shift_p=(1 + np.count_nonzero(np.asarray(null) >= score_full)) / (1 + len(null))
            if null
            else np.nan,
            shift_mean=np.mean(null) if null else np.nan,
            shift_q95=np.quantile(null, 0.95, method="higher") if len(null) >= 10 else np.nan,
            chance=np.nan if continuous else 1 / len(np.unique(y)),
        )
    )
    # Independent of labels. Reuse each subset across folds and sample without replacement.
    p = full.shape[1]
    rng = np.random.default_rng(seed)
    for k in sorted({1, min(5, p), min(10, p), min(25, p), p}):
        if k == p:
            scores = [score_full]
        else:
            scores = []
            subsets = (
                (np.array([i]) for i in range(p))
                if k == 1 and p <= 32
                else (rng.choice(p, k, replace=False) for _ in range(32))
            )
            for indices in subsets:
                scores.append(blocked_score(full[:, indices], y, split, continuous))
        out["prediction_by_size"].append(
            dict(
                n_units=k,
                heldout=np.mean(scores),
                metric=metric,
                n_draws=len(scores),
                q10=np.quantile(scores, 0.1),
                q90=np.quantile(scores, 0.9),
            )
        )
    if not continuous:
        for truth in np.unique(y):
            for result in np.unique(y):
                out["prediction_confusion"].append(
                    dict(observed=truth, prediction=result, n=int(np.sum((y == truth) & (preds == result))))
                )
    for i, train_t in enumerate(centers):
        for j, test_t in enumerate(centers):
            out["prediction_time"].append(
                dict(
                    train_s=train_t,
                    test_s=test_t,
                    heldout=score(y, temporal[i, :, j], continuous),
                    metric=metric,
                )
            )
    dev, baseline, estimable = map(np.array, zip(*deviances))
    for i, key in enumerate(s.roster.profile_id):
        ok = estimable[:, i].all() and baseline[:, i].sum() > 1e-10
        out["encoding"].append(
            dict(
                profile_id=key,
                mean_decoder_weight=np.mean(weights, axis=0)[i],
                poisson_deviance_explained=1 - dev[:, i].sum() / baseline[:, i].sum() if ok else np.nan,
                valid_folds=int(estimable[:, i].sum()),
            )
        )
    status(
        "prediction",
        "computed",
        f"Within-recording {metric}, 3 purged chronological folds, {len(null)} shifts. Exploratory.",
    )
