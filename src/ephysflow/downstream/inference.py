"""Primitive 3 (`SubjectInferenceEngine`): pseudoreplication-proof, small-N-safe animal-level inference.

Fixes ALL P0 statistical bugs identified in v1:
1. **Strict 2-stage equal-weight hierarchy (`entity -> recording -> animal`)**:
   Units/channels are ALWAYS aggregated within `recording_id` first, then recordings
   within `animal_id` — eliminating recording-yield weighting bias.
2. **Complete Cartesian composition grids (`aggregate_composition`)**:
   Every `(animal_id, cluster_id)` cell is explicitly populated with `0.0` when an
   animal has zero units in a cluster — eliminating the v1 0%-animal drop bug.
3. **Small-N power gate (`minimum_n_for_test=6` default)**:
   When biological N is below threshold, emits effect sizes with `p_value = NaN`
   and `test_status = "descriptive_underpowered"`.
4. **Single prespecified primary test + coherent family-wise BH-FDR** (no dual
   interchangeable primary p-values).
5. **Finite-sample-safe repeated-factor omnibus (`repeated_factor_omnibus`)**:
   Replaces small-N asymptotic GEE (which severely inflated Type I error at N=3..9)
   with exact animal-label permutation F-test for `6 <= N < 10`, bias-reduced GEE
   for `10 <= N < 30`, and robust GEE for `N >= 30`.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations, permutations, product
import math
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .events import trial_label_sort_key

_ENTITY_COLUMN_PRIORITY = (
    "unit_key",
    "unit_id",
    "channel_id",
    "channel_i",
    "channel_j",
    "electrode_id",
    "spike_index",
    "source",
    "target",
)
_FORBIDDEN_ENTITY_COLUMNS = frozenset(_ENTITY_COLUMN_PRIORITY) | frozenset(
    {
        "recording_id",
        "window_index",
        "window_id",
        "trial_index",
        "epoch_id",
        "bin_index",
    }
)
_INFERENTIAL_COLUMNS = frozenset(
    {
        "p_value",
        "pvalue",
        "p_val",
        "fdr_q_value",
        "q_value",
        "qvalue",
        "padj",
        "p_adj",
        "fdr",
        "test_statistic",
        "bayes_factor",
    }
)

SUB_ANIMAL_CAUTION_MESSAGE = (
    "CAUTION (Pseudoreplication Risk): Sub-animal statistical unit "
    "(unit/channel/recording) used; multiple observations from the same animal are "
    "non-independent. Positive p/q values are exploratory — interpret with caution "
    "alongside animal-level summaries."
)


def _detect_sub_animal_mode(table: pd.DataFrame) -> tuple[bool, str]:
    """Detect whether an inference table operates at a sub-animal statistical unit level."""
    cols = set(table.columns)
    leaked_prio = [c for c in _ENTITY_COLUMN_PRIORITY if c in cols]
    leaked_other = sorted((_FORBIDDEN_ENTITY_COLUMNS - set(_ENTITY_COLUMN_PRIORITY)) & cols)
    leaked = leaked_prio + leaked_other

    iut_sub: list[str] = []
    if "inference_unit_type" in cols and not table.empty:
        iut_vals = {
            str(v).strip()
            for v in table["inference_unit_type"].dropna().tolist()
            if str(v).strip()
        }
        iut_sub = sorted(iut_vals - {"animal"})

    has_caution = bool(
        "pseudoreplication_caution" in cols
        and not table.empty
        and table["pseudoreplication_caution"].fillna(False).astype(bool).any()
    )
    if iut_sub:
        tag = iut_sub[0]
        return True, (tag if tag.startswith("sub_animal") else f"sub_animal:{tag}")
    if leaked:
        if {"channel_i", "channel_j"} <= set(leaked_prio) and not ({"unit_key", "unit_id"} & set(leaked_prio)):
            return True, "sub_animal:channel_pair"
        return True, f"sub_animal:{leaked[0]}"
    if has_caution:
        return True, "sub_animal"
    return False, "animal"


def _attach_sub_animal_caution(
    out_df: pd.DataFrame,
    *,
    is_sub_animal: bool,
    unit_level_tag: str,
    extra_note: str = "",
) -> pd.DataFrame:
    """Attach explicit pseudoreplication caution metadata to sub-animal statistical outputs."""
    if not is_sub_animal:
        return out_df
    res = out_df.copy()
    note = SUB_ANIMAL_CAUTION_MESSAGE if not extra_note else f"{SUB_ANIMAL_CAUTION_MESSAGE} [{extra_note}]"
    if "inference_unit_type" in res.columns:
        res["inference_unit_type"] = unit_level_tag
    res["statistical_unit_level"] = unit_level_tag
    res["pseudoreplication_caution"] = True
    res["caution_note"] = note
    return res


def _mean_ci95(arr: np.ndarray) -> tuple[float, float]:
    vals = np.asarray(arr, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = int(vals.size)
    if n < 2:
        return float("nan"), float("nan")
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    if not np.isfinite(sd) or sd <= 0.0:
        return m, m
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return float(m - t_crit * se), float(m + t_crit * se)


def _welch_diff_ci95(a2: np.ndarray, a1: np.ndarray) -> tuple[float, float]:
    v2 = np.asarray(a2, dtype=float)
    v1 = np.asarray(a1, dtype=float)
    v2, v1 = v2[np.isfinite(v2)], v1[np.isfinite(v1)]
    n2, n1 = int(v2.size), int(v1.size)
    if n1 < 2 or n2 < 2:
        return float("nan"), float("nan")
    diff = float(np.mean(v2) - np.mean(v1))
    s2 = float(np.var(v2, ddof=1))
    s1 = float(np.var(v1, ddof=1))
    se2 = s2 / n2 + s1 / n1
    if not np.isfinite(se2) or se2 <= 0.0:
        return diff, diff
    denom = ((s2 / n2) ** 2) / (n2 - 1) + ((s1 / n1) ** 2) / (n1 - 1)
    df = (se2 ** 2) / denom if denom > 0.0 else float(n1 + n2 - 2)
    t_crit = float(stats.t.ppf(0.975, df=max(df, 1.0)))
    half = t_crit * math.sqrt(se2)
    return float(diff - half), float(diff + half)


def _iqr(arr: np.ndarray) -> float:
    vals = np.asarray(arr, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return float("nan")
    q75, q25 = np.percentile(vals, [75.0, 25.0])
    return float(q75 - q25)


def bh_fdr(values: Sequence[float]) -> np.ndarray:
    p = np.asarray(values, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(p))
    if not finite.size:
        return out
    order = finite[np.argsort(p[finite])]
    ranked = p[order]
    adj = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def _safe_wilcoxon_min_p(nz: int) -> float:
    if nz < 1:
        return np.nan
    return float(math.ldexp(1.0, 1 - int(nz))) if nz <= 1075 else 0.0


def _safe_mwu_min_p(n1: int, n2: int) -> float:
    if n1 < 1 or n2 < 1:
        return np.nan
    n_tot = int(n1) + int(n2)
    if n_tot <= 1000:
        return float(2 / math.comb(n_tot, int(n1)))
    log_p = math.log(2.0) - (math.lgamma(n_tot + 1) - math.lgamma(int(n1) + 1) - math.lgamma(int(n2) + 1))
    return 0.0 if log_p < -745.0 else float(math.exp(log_p))


def _friedman_tail(mat: np.ndarray, statistic: float) -> tuple[float, float, str]:
    """Conditional permutation tail and its attainable minimum, allowing within-row ties."""
    n, k = mat.shape
    if k == 3 and n <= 20:
        # Twice the centered ranks are integers. The third sum is determined
        # by the first two. Equal permutations retain their multiplicities.
        ranks = (2 * stats.rankdata(mat, axis=1) - 4).astype(int)
        dist = {(0, 0): 1}
        for row in ranks:
            steps = Counter((int(x), int(y)) for x, y, _ in permutations(row))
            nxt: Counter[tuple[int, int]] = Counter()
            for (a, b), weight in dist.items():
                for (x, y), count in steps.items():
                    nxt[a + x, b + y] += weight * count
            dist = nxt
        mass: Counter[int] = Counter()
        for (a, b), weight in dist.items():
            mass[a*a + b*b + (a+b)**2] += weight
        observed = int(np.sum(ranks.sum(axis=0)**2))
        total = 6**n
        return sum(w for score, w in mass.items() if score >= observed) / total, mass[max(mass)] / total, "exact_permutation"
    # The maximum (with the same ties) aligns the ranks of every subject.
    ordered = np.sort(mat, axis=1)
    maximum = stats.friedmanchisquare(*ordered.T).statistic
    return float(stats.chi2.sf(statistic, k - 1)), float(stats.chi2.sf(maximum, k - 1)), "chi_square"


def _cohort_order(recordings: pd.DataFrame) -> tuple[list[str], str]:
    """Explicit per-group indices take priority over deterministic display defaults."""
    labels = sorted(recordings["group"].unique())
    if "group_index" in recordings:
        raw = recordings["group_index"].astype("string").str.strip().replace("", pd.NA)
        if raw.notna().any():
            values = pd.to_numeric(raw, errors="coerce")
            by_group = values.groupby(recordings["group"])
            if (not np.isfinite(values.to_numpy(float, na_value=np.nan)).all() or (by_group.nunique() != 1).any()
                    or values.nunique() != len(labels)):
                raise ValueError("group_index must be finite, complete, constant per group and distinct across groups")
            return by_group.first().sort_values().index.tolist(), "group_index"
    # Preserve the conventional two-arm presets supported by the recipes.
    for first, second in (("Vehicle", "Drug"), ("Pre", "Post")):
        if labels == sorted([first, second]):
            return [first, second], "preset"
    return labels, "label_sort"


def _safe_kw_min_p(ns_arr: Sequence[int]) -> float:
    ns = [int(n) for n in ns_arr]
    if not ns or any(n < 1 for n in ns):
        return np.nan
    n_tot = sum(ns)
    if n_tot <= 1000:
        mult_c = math.factorial(n_tot) // math.prod(math.factorial(n) for n in ns)
        sym_c = math.factorial(len(ns))
        return float(min(1.0, sym_c / max(1, mult_c)))
    log_mult = math.lgamma(n_tot + 1) - sum(math.lgamma(n + 1) for n in ns)
    log_p = math.lgamma(len(ns) + 1) - log_mult
    if log_p >= 0.0:
        return 1.0
    return 0.0 if log_p < -745.0 else float(math.exp(log_p))


def _exact_or_safe_wilcoxon_p(diffs: np.ndarray, tol: float, *, tie_tol: float | None = None) -> float:
    """Exact two-sided signed-rank p-value (handling zeros and near-tied magnitudes cleanly)."""
    arr = np.asarray(diffs, dtype=float)
    nz_diffs = arr[np.isfinite(arr) & (np.abs(arr) > tol)]
    nz = int(nz_diffs.size)
    if nz == 0:
        return float("nan")
    abs_nz = np.abs(nz_diffs)
    max_abs_nz = float(np.max(abs_nz))
    base_tie = (
        float(tie_tol)
        if (tie_tol is not None and np.isfinite(tie_tol) and tie_tol > 0.0)
        else (float(tol) if (np.isfinite(tol) and tol > 0.0) else 0.0)
    )
    eff_tie_tol = max(base_tie, 1.0e-12 * max_abs_nz if max_abs_nz > 0.0 else 0.0)
    snapped_abs = _snap_near_ties(abs_nz, eff_tie_tol)
    snapped_diffs = np.copysign(snapped_abs, nz_diffs)
    if nz <= 15:
        ranks = stats.rankdata(snapped_abs, method="average").astype(np.float64, copy=False)
        obs_s = abs(float(np.sum(np.where(snapped_diffs > 0.0, ranks, -ranks))))
        bits = (np.arange(1 << nz, dtype=np.uint32)[:, None] >> np.arange(nz, dtype=np.uint32)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_s = np.abs(signs @ ranks)
        return float(np.mean(perm_s >= obs_s - 1.0e-12))
    return float(stats.wilcoxon(snapped_diffs, zero_method="wilcox", method="auto").pvalue)


def _snap_near_ties(vals: np.ndarray, tol: float) -> np.ndarray:
    """Cluster finite values whose consecutive sorted gap is <= `tol` to their cluster mean.

    Prevents sub-1e-12 floating-point representation jitter from breaking mathematical ties
    in rank-based nonparametric tests (Mann-Whitney U, Kruskal-Wallis, Friedman).
    """
    arr = np.asarray(vals, dtype=float).copy()
    if arr.size <= 1 or not (np.isfinite(tol) and tol > 0.0):
        return arr
    fin_idx = np.flatnonzero(np.isfinite(arr))
    if fin_idx.size <= 1:
        return arr
    order = fin_idx[np.argsort(arr[fin_idx], kind="mergesort")]
    svals = arr[order]
    start = 0
    n = int(svals.size)
    for i in range(1, n + 1):
        if i == n or (svals[i] - svals[i - 1]) > tol:
            if i - start > 1:
                arr[order[start:i]] = float(np.mean(svals[start:i]))
            start = i
    return arr


def _exact_or_safe_mannwhitney_p(a2: np.ndarray, a1: np.ndarray) -> float:
    """Exact permutation rank-sum p-value when C(n1+n2, n1) <= 5000 (preventing tie normal-approx leaks)."""
    v1 = np.asarray(a1, dtype=float)
    v2 = np.asarray(a2, dtype=float)
    n1, n2 = int(v1.size), int(v2.size)
    if n1 == 0 or n2 == 0:
        return float("nan")
    pooled_raw = np.concatenate([v1, v2])
    max_abs = float(np.max(np.abs(pooled_raw))) if pooled_raw.size else 0.0
    tol = 1.0e-12 * max_abs if max_abs > 0.0 else 0.0
    if float(np.ptp(pooled_raw)) <= tol:
        return float("nan")
    pooled = _snap_near_ties(pooled_raw, tol)
    if float(np.ptp(pooled)) <= tol:
        return float("nan")
    n_tot = n1 + n2
    n_comb = math.comb(n_tot, n1)
    if n_comb <= 5000:
        ranks = stats.rankdata(pooled, method="average").astype(np.float64, copy=False)
        mean_r = 0.5 * float(n1) * float(n_tot + 1)
        obs_dev = abs(float(np.sum(ranks[:n1])) - mean_r)
        ge = 0
        for comb in combinations(range(n_tot), n1):
            s_r = float(np.sum(ranks[list(comb)]))
            if abs(s_r - mean_r) >= obs_dev - 1.0e-12:
                ge += 1
        return float(ge / n_comb)
    return float(stats.mannwhitneyu(pooled[n1:], pooled[:n1], alternative="two-sided", method="auto").pvalue)


def _iter_multinomial_group_codes(counts: Sequence[int]):
    """Yield every distinct group-assignment vector with exact per-group sizes `counts`."""
    n_tot = int(sum(counts))
    k = len(counts)
    buf = np.empty(n_tot, dtype=int)

    def _rec(rem_indices: tuple[int, ...], grp_idx: int):
        if grp_idx == k - 1:
            buf[list(rem_indices)] = grp_idx
            yield buf.copy()
            return
        c_g = int(counts[grp_idx])
        for chosen in combinations(rem_indices, c_g):
            buf[list(chosen)] = grp_idx
            chosen_set = set(chosen)
            rest = tuple(idx for idx in rem_indices if idx not in chosen_set)
            yield from _rec(rest, grp_idx + 1)

    yield from _rec(tuple(range(n_tot)), 0)


def fit_centered_slope(xs: Sequence[float] | np.ndarray, ys: Sequence[float] | np.ndarray) -> float:
    """Least-squares slope computed on centered data (closed form, no `np.polyfit`).

    Constant response series return an EXACT 0.0 slope, so float round-off can never
    manufacture a non-zero trend (and a spurious group difference) from flat trajectories.
    """
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if int(np.count_nonzero(valid)) < 2:
        return float("nan")
    x, y = x[valid], y[valid]
    xc = x - float(np.mean(x))
    sxx = float(np.dot(xc, xc))
    if not np.isfinite(sxx) or sxx <= 0.0:
        return float("nan")
    if bool(np.all(y == y[0])):
        return 0.0
    yc = y - float(np.mean(y))
    slope = float(np.dot(xc, yc) / sxx)
    x_span = float(np.max(x) - np.min(x))
    y_scale = float(np.max(np.abs(y)))
    if abs(slope) * x_span <= 1.0e-12 * y_scale:
        return 0.0
    return slope


def _as_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "1.0", "yes"})


def compute_unit_adaptation_slopes(trials_df: pd.DataFrame) -> pd.DataFrame:
    """Per-unit adaptation slope / first-to-last change from a unit x trial response table.

    Shared by the repeated-stimulus playbook AND the exit validator so both derive slopes
    identically from the same trial rows (`trial_index`, `delta_rate_hz`, inclusion flag).
    """
    cols = [
        "recording_id",
        "unit_key",
        "analysis_scope",
        "adaptation_slope_hz_per_trial",
        "adaptation_slope_hz_per_min",
        "last_minus_first_delta_hz",
        "own_last_minus_first_delta_hz",
        "own_valid_trial_span",
        "own_delta_hz_per_trial_span",
        "n_valid_trials",
    ]
    if trials_df is None or trials_df.empty:
        return pd.DataFrame(columns=cols)
    req = {"recording_id", "unit_key", "trial_index", "delta_rate_hz", "included_for_paired_response"}
    missing = sorted(req - set(trials_df.columns))
    if missing:
        raise ValueError(f"Trial table lacks columns required for adaptation slopes: {missing}")
    work = trials_df.copy()
    work["recording_id"] = work["recording_id"].astype(str).str.strip()
    work["unit_key"] = work["unit_key"].astype(str).str.strip()
    work["trial_index"] = pd.to_numeric(work["trial_index"], errors="coerce")
    work["delta_rate_hz"] = pd.to_numeric(work["delta_rate_hz"], errors="coerce")
    has_time = "event_time_s" in work.columns
    if has_time:
        work["event_time_s"] = pd.to_numeric(work["event_time_s"], errors="coerce")
    work["_inc"] = _as_bool_series(work["included_for_paired_response"])
    rows: list[dict[str, Any]] = []
    for (rid, uk), grp in work.groupby(["recording_id", "unit_key"], sort=False):
        all_g = grp.sort_values("trial_index", kind="mergesort")
        valid_g = all_g.loc[all_g["_inc"]]
        slope = fit_centered_slope(valid_g["trial_index"].to_numpy(float), valid_g["delta_rate_hz"].to_numpy(float))
        time_slope = (
            fit_centered_slope(valid_g["event_time_s"].to_numpy(float) / 60.0, valid_g["delta_rate_hz"].to_numpy(float))
            if has_time
            else float("nan")
        )
        first_v = float(all_g["delta_rate_hz"].iloc[0]) if (len(all_g) >= 1 and bool(all_g["_inc"].iloc[0])) else np.nan
        last_v = float(all_g["delta_rate_hz"].iloc[-1]) if (len(all_g) >= 2 and bool(all_g["_inc"].iloc[-1])) else np.nan
        lmf = float(last_v - first_v) if (np.isfinite(first_v) and np.isfinite(last_v)) else np.nan
        if np.isfinite(lmf) and abs(lmf) <= 1.0e-12 * (abs(first_v) + abs(last_v)):
            lmf = 0.0
        if len(valid_g) >= 2:
            of_v = float(valid_g["delta_rate_hz"].iloc[0])
            ol_v = float(valid_g["delta_rate_hz"].iloc[-1])
            own_lmf = float(ol_v - of_v) if (np.isfinite(of_v) and np.isfinite(ol_v)) else np.nan
            if np.isfinite(own_lmf) and abs(own_lmf) <= 1.0e-12 * (abs(of_v) + abs(ol_v)):
                own_lmf = 0.0
            own_span = float(valid_g["trial_index"].iloc[-1] - valid_g["trial_index"].iloc[0])
            own_rate_span = float(own_lmf / own_span) if (np.isfinite(own_lmf) and np.isfinite(own_span) and own_span > 0.0) else np.nan
        else:
            own_lmf = np.nan
            own_span = np.nan
            own_rate_span = np.nan
        rows.append(
            {
                "recording_id": str(rid),
                "unit_key": str(uk),
                "analysis_scope": "adaptation_slope",
                "adaptation_slope_hz_per_trial": slope,
                "adaptation_slope_hz_per_min": time_slope,
                "last_minus_first_delta_hz": lmf,
                "own_last_minus_first_delta_hz": own_lmf,
                "own_valid_trial_span": own_span,
                "own_delta_hz_per_trial_span": own_rate_span,
                "n_valid_trials": int(len(valid_g)),
            }
        )
    return pd.DataFrame(rows, columns=cols)


def hedges_g(x_treatment: np.ndarray, x_control: np.ndarray) -> float:
    x2 = np.asarray(x_treatment, dtype=float)
    x1 = np.asarray(x_control, dtype=float)
    x1, x2 = x1[np.isfinite(x1)], x2[np.isfinite(x2)]
    n1, n2 = len(x1), len(x2)
    if n1 < 2 or n2 < 2:
        return float("nan")
    df = n1 + n2 - 2
    scale_12 = max(float(np.max(np.abs(x1))), float(np.max(np.abs(x2))), 0.0)
    var_floor = (1.0e-12 * scale_12) ** 2
    pooled_var = ((n1 - 1) * np.var(x1, ddof=1) + (n2 - 1) * np.var(x2, ddof=1)) / df
    if pooled_var <= var_floor or not np.isfinite(pooled_var):
        return 0.0 if abs(float(np.mean(x2) - np.mean(x1))) <= max(1.0e-12 * scale_12, 0.0) else float("nan")
    d = (np.mean(x2) - np.mean(x1)) / math.sqrt(pooled_var)
    corr = 1.0 - 3.0 / (4.0 * df - 1.0) if df > 1 else 1.0
    return float(d * corr)


def _to_finite_float_series(series: pd.Series) -> pd.Series:
    """Convert to float64 and replace non-finite `+/-inf` with `NaN` so infinities never count as finite N."""
    vals = pd.to_numeric(series, errors="coerce").astype(float)
    return vals.where(np.isfinite(vals), np.nan)


def assert_inference_unit_table(
    table: pd.DataFrame,
    *,
    unit_column: str = "inference_unit_id",
    label_column: str = "analysis_label",
    strict_animal_only: bool = False,
) -> list[str]:
    """Validate an inference table; retain sub-animal tables with caution warnings unless `strict_animal_only=True`."""
    if table is None or table.empty:
        raise ValueError("Inference table is empty")
    leaked = sorted(_FORBIDDEN_ENTITY_COLUMNS & set(table.columns))
    is_sub, _ = _detect_sub_animal_mode(table)
    cautions: list[str] = []
    if leaked or is_sub:
        if strict_animal_only:
            raise ValueError(
                f"Pseudoreplication violation: table contains sub-animal column(s) {leaked}. "
                "Aggregate via SubjectInferenceEngine.aggregate_to_inference_units() first."
            )
        warnings.warn(SUB_ANIMAL_CAUTION_MESSAGE, UserWarning, stacklevel=2)
        cautions.append(SUB_ANIMAL_CAUTION_MESSAGE)
    for req in (unit_column, label_column):
        if req not in table.columns:
            raise ValueError(f"Inference table missing required column {req!r}")
    req_nonblank = [unit_column, label_column] + ([c for c in ("group",) if c in table.columns])
    for kc in req_nonblank:
        raw_col = table[kc]
        if raw_col.isna().any() or raw_col.astype(str).str.strip().eq("").any():
            raise ValueError(
                f"Inference table contains missing or blank value(s) in required biological key column {kc!r}."
            )
    key_cols = [unit_column] + [c for c in leaked if c != unit_column] + [label_column] + (
        [c for c in ("group",) if c in table.columns]
    )
    norm_keys = pd.DataFrame(
        {c: table[c].fillna("").astype(str).str.strip() for c in key_cols},
        index=table.index,
    )
    dups = norm_keys.duplicated(keep=False)
    if dups.any():
        raise ValueError(
            f"Pseudoreplication violation: duplicate rows for biological replicate key {key_cols}."
        )
    return cautions


class SubjectInferenceEngine:
    """Strict animal-level (`entity -> recording -> animal`) statistical engine."""

    def __init__(
        self,
        recordings: pd.DataFrame,
        *,
        experimental_design: str = "independent",
        minimum_n_for_test: int = 6,
        random_seed: int = 1729,
    ) -> None:
        if experimental_design not in {"independent", "paired"}:
            raise ValueError(f"experimental_design must be 'independent' or 'paired'; got {experimental_design!r}")
        if recordings is None or recordings.empty:
            raise ValueError("recordings metadata table is required")
        rec = recordings.copy()
        for req in ("recording_id", "group", "animal_id"):
            if req not in rec.columns:
                raise ValueError(f"recordings table missing required column {req!r}")
            if rec[req].isna().any() or rec[req].astype(str).str.strip().eq("").any():
                raise ValueError(f"recordings table contains missing or blank value(s) in column {req!r}")
            rec[req] = rec[req].astype(str).str.strip()
        self.group_order, self.group_order_source = _cohort_order(rec)
        self.recordings = rec
        self.experimental_design = experimental_design
        self.minimum_n_for_test = int(minimum_n_for_test)
        self.random_seed = int(random_seed)

    def _validate_inference_table_against_cohort(
        self,
        inference_table: pd.DataFrame,
        *,
        check_independent_overlap: bool = True,
    ) -> None:
        """Fail closed if `inference_table` introduces unknown animals or mismatched `(animal_id, group)` pairs."""
        if inference_table is None or inference_table.empty:
            return
        known_animals = {
            str(a).strip()
            for a in self.recordings["animal_id"].dropna().tolist()
            if str(a).strip()
        }
        known_pairs = {
            (str(r.animal_id).strip(), str(r.group).strip())
            for r in self.recordings.itertuples(index=False)
            if str(r.animal_id).strip() and str(r.group).strip()
        }
        if inference_table["inference_unit_id"].isna().any() or inference_table["inference_unit_id"].astype(str).str.strip().eq("").any():
            raise ValueError("inference_table contains missing or blank inference_unit_id value(s).")
        obs_animals = {str(a).strip() for a in inference_table["inference_unit_id"].tolist()}
        unknown_animals = sorted(obs_animals - known_animals)
        if unknown_animals:
            raise ValueError(
                f"inference_table contains unknown inference_unit_id(s) {unknown_animals[:6]} absent from "
                f"authoritative cohort recordings (known animal_ids: {sorted(known_animals)[:10]})."
            )
        if "group" in inference_table.columns:
            if inference_table["group"].isna().any() or inference_table["group"].astype(str).str.strip().eq("").any():
                raise ValueError("inference_table contains missing or blank group value(s).")
            if check_independent_overlap and self.experimental_design == "independent":
                g_per_anim = inference_table.groupby(
                    inference_table["inference_unit_id"].astype(str).str.strip()
                )["group"].apply(lambda s: s.astype(str).str.strip().nunique())
                overlap_anims = sorted(g_per_anim[g_per_anim > 1].index.tolist())
                if overlap_anims:
                    raise ValueError(
                        f"Independent design violation: animal(s) {overlap_anims[:6]} appear in multiple groups; "
                        "cannot double-count the same biological replicates across independent groups."
                    )
            obs_pairs = {
                (str(r.inference_unit_id).strip(), str(r.group).strip())
                for r in inference_table.itertuples(index=False)
            }
            bad_pairs = sorted(obs_pairs - known_pairs)
            if bad_pairs:
                raise ValueError(
                    f"inference_table contains (inference_unit_id, group) assignment(s) {bad_pairs[:6]} "
                    "that conflict with authoritative cohort recordings metadata."
                )

    def _prepare_inference_input(
        self,
        inference_table: pd.DataFrame,
        *,
        check_independent_overlap: bool = True,
    ) -> tuple[pd.DataFrame, bool, str]:
        """Validate animal-level or sub-animal inference input; retain sub-animal units with caution."""
        if inference_table is None or inference_table.empty:
            raise ValueError("Inference table is empty")
        is_sub, level_tag = _detect_sub_animal_mode(inference_table)
        if not is_sub:
            assert_inference_unit_table(inference_table, strict_animal_only=True)
            self._validate_inference_table_against_cohort(
                inference_table, check_independent_overlap=check_independent_overlap
            )
            return inference_table, False, "animal"

        work = inference_table.copy()
        known_groups = set(self.recordings["group"].astype(str).str.strip())
        known_rids = set(self.recordings["recording_id"].astype(str).str.strip())
        known_rec_grp = {
            (str(r.recording_id).strip(), str(r.group).strip())
            for r in self.recordings.itertuples(index=False)
        }
        known_anim_grp = {
            (str(r.animal_id).strip(), str(r.group).strip())
            for r in self.recordings.itertuples(index=False)
        }
        if "recording_id" in work.columns:
            if work["recording_id"].isna().any() or work["recording_id"].astype(str).str.strip().eq("").any():
                raise ValueError("Sub-animal inference table contains missing or blank recording_id value(s).")
            work["recording_id"] = work["recording_id"].astype(str).str.strip()
            unk_rids = sorted(set(work["recording_id"].tolist()) - known_rids)
            if unk_rids:
                raise ValueError(
                    f"Sub-animal inference table contains unknown recording_id(s) {unk_rids[:6]} absent from "
                    f"authoritative cohort recordings."
                )
            rec_lookup = self.recordings[["recording_id", "animal_id", "group"]].drop_duplicates("recording_id")
            if "animal_id" not in work.columns:
                work = work.merge(rec_lookup[["recording_id", "animal_id"]], on="recording_id", how="left")
            if "group" not in work.columns:
                work = work.merge(rec_lookup[["recording_id", "group"]], on="recording_id", how="left")
            else:
                if work["group"].isna().any() or work["group"].astype(str).str.strip().eq("").any():
                    raise ValueError("Sub-animal inference table contains missing or blank group value(s).")
                obs_rg = set(zip(work["recording_id"].astype(str).str.strip(), work["group"].astype(str).str.strip()))
                bad_rg = sorted(obs_rg - known_rec_grp)
                if bad_rg:
                    raise ValueError(
                        f"Sub-animal inference table contains (recording_id, group) mismatch(es) {bad_rg[:6]}."
                    )

        if "inference_unit_id" not in work.columns:
            ent_cols = [c for c in _ENTITY_COLUMN_PRIORITY if c in work.columns]
            if {"channel_i", "channel_j"} <= set(ent_cols) and not ({"unit_key", "unit_id"} & set(ent_cols)):
                ent_id = work["channel_i"].astype(str).str.strip() + "|" + work["channel_j"].astype(str).str.strip()
            elif {"source", "target"} <= set(ent_cols) and not ({"unit_key", "unit_id", "channel_id"} & set(ent_cols)):
                ent_id = work["source"].astype(str).str.strip() + "|" + work["target"].astype(str).str.strip()
            elif ent_cols:
                ent_id = work[ent_cols[0]].astype(str).str.strip()
            elif "recording_id" in work.columns:
                ent_id = work["recording_id"].astype(str).str.strip()
            else:
                sub_cols = sorted(_FORBIDDEN_ENTITY_COLUMNS & set(work.columns))
                if not sub_cols:
                    raise ValueError("Inference table missing required column 'inference_unit_id'")
                ent_id = work[sub_cols[0]].astype(str).str.strip()
            if "recording_id" in work.columns and ent_cols:
                work["inference_unit_id"] = work["recording_id"].astype(str).str.strip() + "::" + ent_id
            else:
                work["inference_unit_id"] = ent_id

        if "analysis_label" not in work.columns:
            work["analysis_label"] = "overall"

        assert_inference_unit_table(work, strict_animal_only=False)

        if "group" in work.columns:
            if work["group"].isna().any() or work["group"].astype(str).str.strip().eq("").any():
                raise ValueError("Sub-animal inference table contains missing or blank group value(s).")
            obs_g = {str(g).strip() for g in work["group"].tolist()}
            unk_g = sorted(obs_g - known_groups)
            if unk_g:
                raise ValueError(
                    f"Sub-animal inference table contains unknown group(s) {unk_g[:6]} absent from cohort recordings."
                )
            if "animal_id" in work.columns:
                obs_ag = {
                    (str(a).strip(), str(g).strip())
                    for a, g in zip(work["animal_id"].tolist(), work["group"].tolist())
                    if str(a).strip() and str(g).strip()
                }
                bad_ag = sorted(obs_ag - known_anim_grp)
                if bad_ag:
                    raise ValueError(
                        f"Sub-animal inference table contains (animal_id, group) mismatch(es) {bad_ag[:6]}."
                    )
        return work, True, level_tag

    def aggregate_to_inference_units(
        self,
        entity_or_recording_table: pd.DataFrame,
        *,
        label_column: str | None = None,
        default_label: str = "overall",
        entity_agg: str = "mean",
        passthrough_recording_cols: Sequence[str] = ("treatment_arm",),
        level: str = "animal",
    ) -> pd.DataFrame:
        """Aggregate to statistical units (`animal` [default primary], `recording`, or `entity`/`sub_animal`).

        - `level='animal'` (default): strict 2-stage equal-weight hierarchy `entity -> recording -> animal_id`.
        - `level='recording'` or `level='entity'` (`'sub_animal'`/`'unit'`/`'channel'`): retains sub-animal
          statistical units with explicit `pseudoreplication_caution=True` metadata and `UserWarning`.
        """
        lvl = str(level or "animal").strip().lower()
        if lvl not in {"animal", "recording", "entity", "sub_animal", "unit", "channel"}:
            raise ValueError(
                f"level must be one of 'animal', 'recording', 'entity', 'sub_animal', 'unit', 'channel'; got {level!r}"
            )
        if entity_or_recording_table is None or entity_or_recording_table.empty:
            raise ValueError("Input table is empty")
        df = entity_or_recording_table.copy()
        if "recording_id" not in df.columns:
            raise ValueError("Input table must carry 'recording_id'")
        df["recording_id"] = df["recording_id"].astype(str).str.strip()
        if label_column is not None:
            if label_column not in df.columns:
                raise ValueError(f"label_column {label_column!r} not in table")
            raw_lbl = df[label_column]
            if raw_lbl.isna().any() or raw_lbl.fillna("").astype(str).str.strip().eq("").any():
                raise ValueError(
                    f"label_column {label_column!r} contains missing (NaN/None) or blank values; "
                    "filter or impute missing labels before aggregating to inference units."
                )
            df["analysis_label"] = raw_lbl.astype(str).str.strip()
        else:
            df["analysis_label"] = str(default_label)

        ent_cols = [c for c in _ENTITY_COLUMN_PRIORITY if c in df.columns]
        meta_skip = (
            {
                "recording_id", "animal_id", "group", "analysis_label", "event_id",
                "window_id", "epoch_id", "phase", "condition", "role", "trial_index",
                "event_name", "event_time_s", "start_s", "stop_s", "center_s",
                "entity_type",
            }
            | set(ent_cols)
            | set(passthrough_recording_cols)
        )
        numeric_cols = [
            c
            for c in df.columns
            if c not in meta_skip and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
        for nc in numeric_cols:
            df[nc] = _to_finite_float_series(df[nc])
        bool_cols = [c for c in df.columns if c not in meta_skip and pd.api.types.is_bool_dtype(df[c])]

        # Mask unobservable 0-duration spike counts to NaN so masked windows do not average 0 into animal spike counts
        if "valid_duration_s" in df.columns and "n_spikes" in numeric_cols:
            unobs_mask = pd.to_numeric(df["valid_duration_s"], errors="coerce").fillna(0.0) <= 0.0
            df.loc[unobs_mask, "n_spikes"] = np.nan

        # Stage A: Equal-weight hierarchy: window/trial -> entity -> recording
        # First collapse multiple rows/windows per (recording_id, entity, analysis_label) so
        # entities with more valid windows NEVER receive heavier weight than entities with fewer windows!
        ent_group_cols: list[str] = []
        entity_level: pd.DataFrame | None = None
        if ent_cols:
            if (
                {"channel_i", "channel_j"} <= set(ent_cols)
                and "unit_key" not in ent_cols
                and "unit_id" not in ent_cols
            ):
                ent_group_cols = ["channel_i", "channel_j"]
            elif (
                {"source", "target"} <= set(ent_cols)
                and not ({"unit_key", "unit_id", "channel_id"} & set(ent_cols))
            ):
                ent_group_cols = ["source", "target"]
            else:
                ent_group_cols = [ent_cols[0]]

            if df.duplicated(["recording_id", *ent_group_cols, "analysis_label"]).any():
                ent_agg_spec: dict[str, Any] = {c: "mean" for c in numeric_cols + bool_cols}
                entity_level = (
                    df.groupby(["recording_id", *ent_group_cols, "analysis_label"], observed=True)
                    .agg(ent_agg_spec)
                    .reset_index()
                )
            else:
                keep_ent = ["recording_id", *ent_group_cols, "analysis_label", *numeric_cols, *bool_cols]
                entity_level = df[keep_ent].copy()

        # Attach authoritative cohort metadata helper
        meta_cols = ["recording_id", "animal_id", "group"] + [
            c for c in passthrough_recording_cols if c in self.recordings.columns and c not in {"recording_id", "animal_id", "group"}
        ]
        rec_meta = self.recordings[meta_cols].drop_duplicates("recording_id")

        # Sub-animal entity-level branch (`unit_key` / `channel_id` / `channel_pair`)
        if lvl in {"entity", "sub_animal", "unit", "channel"} and entity_level is not None and ent_group_cols:
            sub_m = entity_level.merge(rec_meta, on="recording_id", how="left", validate="many_to_one")
            if sub_m["animal_id"].isna().any():
                missing = sorted(sub_m.loc[sub_m["animal_id"].isna(), "recording_id"].unique().tolist())
                raise ValueError(f"Recording(s) absent from authoritative recordings metadata: {missing}")
            if len(ent_group_cols) == 1:
                ent_id_s = sub_m[ent_group_cols[0]].astype(str).str.strip()
                ent_type = ent_group_cols[0]
            else:
                ent_id_s = sub_m[ent_group_cols[0]].astype(str).str.strip() + "|" + sub_m[ent_group_cols[1]].astype(str).str.strip()
                ent_type = "channel_pair" if ent_group_cols == ["channel_i", "channel_j"] else "entity_pair"
            sub_m["inference_unit_id"] = sub_m["recording_id"].astype(str).str.strip() + "::" + ent_id_s
            sub_m["inference_unit_type"] = ent_type
            sub_m["pseudoreplication_caution"] = True
            sub_m["caution_note"] = SUB_ANIMAL_CAUTION_MESSAGE
            front = [
                "inference_unit_id", "inference_unit_type", "recording_id", *ent_group_cols,
                "animal_id", "group", "analysis_label",
            ]
            rest = [c for c in sub_m.columns if c not in set(front)]
            sub_m = sub_m[[*front, *rest]]
            if not sub_m.empty:
                order_idx = sorted(
                    range(len(sub_m)),
                    key=lambda idx: (
                        trial_label_sort_key(sub_m["analysis_label"].iat[idx]),
                        str(sub_m["group"].iat[idx]),
                        str(sub_m["inference_unit_id"].iat[idx]),
                    ),
                )
                sub_m = sub_m.iloc[order_idx].reset_index(drop=True)
            assert_inference_unit_table(sub_m, strict_animal_only=False)
            return sub_m

        if ent_cols and entity_level is not None:
            agg_spec: dict[str, Any] = {c: entity_agg for c in numeric_cols}
            for bc in bool_cols:
                agg_spec[bc] = "mean"
            rec_level = entity_level.groupby(["recording_id", "analysis_label"], observed=True).agg(agg_spec).reset_index()
            if len(ent_group_cols) == 1:
                counts = (
                    entity_level.groupby(["recording_id", "analysis_label"], observed=True)[ent_group_cols[0]]
                    .nunique()
                    .rename("n_entities_aggregated")
                    .reset_index()
                )
            else:
                counts = (
                    entity_level.drop_duplicates(["recording_id", "analysis_label", *ent_group_cols])
                    .groupby(["recording_id", "analysis_label"], observed=True)
                    .size()
                    .rename("n_entities_aggregated")
                    .reset_index()
                )
            rec_level = rec_level.merge(counts, on=["recording_id", "analysis_label"], how="left")
        else:
            if df.duplicated(["recording_id", "analysis_label"]).any():
                agg_spec = {c: "mean" for c in numeric_cols + bool_cols}
                rec_level = df.groupby(["recording_id", "analysis_label"], observed=True).agg(agg_spec).reset_index()
            else:
                keep_cols = ["recording_id", "analysis_label", *numeric_cols, *bool_cols]
                rec_level = df[keep_cols].copy()

        merged = rec_level.merge(rec_meta, on="recording_id", how="left", validate="many_to_one")
        if merged["animal_id"].isna().any():
            missing = sorted(merged.loc[merged["animal_id"].isna(), "recording_id"].unique().tolist())
            raise ValueError(f"Recording(s) absent from authoritative recordings metadata: {missing}")

        if lvl != "animal":
            # Recording-level sub-animal fallback (requested `recording`, or `entity` without entity columns)
            merged["inference_unit_id"] = merged["recording_id"].astype(str).str.strip()
            merged["inference_unit_type"] = "recording"
            merged["pseudoreplication_caution"] = True
            merged["caution_note"] = SUB_ANIMAL_CAUTION_MESSAGE
            front_r = ["inference_unit_id", "inference_unit_type", "recording_id", "animal_id", "group", "analysis_label"]
            rest_r = [c for c in merged.columns if c not in set(front_r)]
            rec_out = merged[[*front_r, *rest_r]]
            if not rec_out.empty:
                order_idx = sorted(
                    range(len(rec_out)),
                    key=lambda idx: (
                        trial_label_sort_key(rec_out["analysis_label"].iat[idx]),
                        str(rec_out["group"].iat[idx]),
                        str(rec_out["inference_unit_id"].iat[idx]),
                    ),
                )
                rec_out = rec_out.iloc[order_idx].reset_index(drop=True)
            assert_inference_unit_table(rec_out, strict_animal_only=False)
            return rec_out

        merged["inference_unit_id"] = merged["animal_id"].astype(str)
        merged["inference_unit_type"] = "animal"

        # Stage B: Equal-weight recordings within (inference_unit_id, group, analysis_label).
        # Group strictly on the canonical biological replicate key (NEVER on optional metadata
        # columns like `treatment_arm` with `dropna=True`, which would drop entire animal groups
        # when optional fields are left blank!).
        base_keys = ["inference_unit_id", "inference_unit_type", "group", "analysis_label"]
        present_passthrough = [
            c
            for c in passthrough_recording_cols
            if c in merged.columns and c not in set(base_keys) | {"recording_id", "animal_id"}
        ]
        val_cols = [
            c
            for c in merged.columns
            if c not in set(base_keys) | set(present_passthrough) | {"recording_id", "animal_id"}
            and pd.api.types.is_numeric_dtype(merged[c])
        ]
        stage_b_agg: dict[str, str] = {
            c: ("sum" if c == "n_entities_aggregated" else "mean")
            for c in val_cols
        }
        animal_df = merged.groupby(base_keys, observed=True, dropna=False).agg(stage_b_agg).reset_index()
        if "n_entities_aggregated" in animal_df.columns:
            animal_df["n_entities_aggregated"] = animal_df["n_entities_aggregated"].fillna(0).astype(int)

        def _collapse_opt_meta(series: pd.Series) -> str:
            vals = list(
                dict.fromkeys(
                    str(v).strip()
                    for v in series.tolist()
                    if v is not None
                    and not (isinstance(v, float) and np.isnan(v))
                    and not pd.isna(v)
                    and str(v).strip() != ""
                    and str(v).strip().lower() != "nan"
                )
            )
            if not vals:
                return ""
            return vals[0] if len(vals) == 1 else ";".join(vals)

        if present_passthrough:
            meta_agg = (
                merged.groupby(["inference_unit_id", "group", "analysis_label"], observed=True, dropna=False)[
                    present_passthrough
                ]
                .agg(_collapse_opt_meta)
                .reset_index()
            )
            animal_df = animal_df.merge(meta_agg, on=["inference_unit_id", "group", "analysis_label"], how="left")
            ordered_cols = [*base_keys, *present_passthrough, *[c for c in animal_df.columns if c not in set(base_keys) | set(present_passthrough)]]
            animal_df = animal_df[ordered_cols]

        n_recs = (
            merged.groupby(["inference_unit_id", "group", "analysis_label"], observed=True, dropna=False)["recording_id"]
            .nunique()
            .rename("n_recordings_in_animal")
            .reset_index()
        )
        animal_df = animal_df.merge(n_recs, on=["inference_unit_id", "group", "analysis_label"], how="left")
        if not animal_df.empty:
            order_idx = sorted(
                range(len(animal_df)),
                key=lambda idx: (
                    trial_label_sort_key(animal_df["analysis_label"].iat[idx]),
                    str(animal_df["group"].iat[idx]),
                    str(animal_df["inference_unit_id"].iat[idx]),
                ),
            )
            animal_df = animal_df.iloc[order_idx].reset_index(drop=True)
        assert_inference_unit_table(animal_df, strict_animal_only=True)
        return animal_df

    def aggregate_composition(
        self,
        unit_assignments: pd.DataFrame,
        *,
        cluster_column: str,
        clusters: Sequence[str] | None = None,
        entity_column: str = "unit_key",
        exclude_labels: Sequence[str] = ("waveform_invalid", "waveform_ambiguous"),
    ) -> pd.DataFrame:
        """FIX (P0): Complete `animal x cluster` composition fractions with `0.0` for absent clusters!

        Computes fractions within each recording first (`n_in_cluster / n_total_in_recording`),
        filling `0.0` for every cluster missing in that recording, then averages recordings
        within `animal_id`. Animals with zero total units receive `NaN` fraction and are kept
        visible in `n_total_units == 0`. Quality-failure sentinels (`waveform_invalid`,
        `waveform_ambiguous`) are excluded from biological composition denominators by default.
        """
        df = unit_assignments.copy()
        if "recording_id" not in df.columns or cluster_column not in df.columns:
            raise ValueError(f"unit_assignments requires 'recording_id' and {cluster_column!r}")
        if df["recording_id"].isna().any() or df["recording_id"].astype(str).str.strip().eq("").any():
            raise ValueError("unit_assignments contains missing or blank recording_id value(s).")
        df["recording_id"] = df["recording_id"].astype(str).str.strip()
        known_rids = set(self.recordings["recording_id"].astype(str).str.strip())
        unknown_rids = sorted(set(df["recording_id"].tolist()) - known_rids)
        if unknown_rids:
            raise ValueError(
                f"unit_assignments references unknown recording_id(s) {unknown_rids[:6]} absent from "
                f"authoritative cohort recordings (known: {sorted(known_rids)[:10]})."
            )
        raw_cl = df[cluster_column]
        valid_cl_mask = raw_cl.notna() & raw_cl.fillna("").astype(str).str.strip().ne("")
        df = df.loc[valid_cl_mask].copy()
        df[cluster_column] = df[cluster_column].astype(str).str.strip()

        excl_set = {str(x).strip() for x in (exclude_labels or ())}
        if clusters is None and excl_set:
            df = df.loc[~df[cluster_column].isin(excl_set)].copy()
        elif clusters is not None and excl_set:
            explicit_set = {str(c).strip() for c in clusters}
            drop_excl = excl_set - explicit_set
            if drop_excl:
                df = df.loc[~df[cluster_column].isin(drop_excl)].copy()

        cluster_list = (
            [str(c) for c in clusters]
            if clusters is not None
            else sorted(df[cluster_column].dropna().unique().tolist())
        )
        if not cluster_list:
            raise ValueError("No clusters available for composition aggregation")

        rec_rows: list[dict[str, Any]] = []
        for rec in self.recordings.itertuples(index=False):
            rid = str(rec.recording_id)
            sub = df.loc[df["recording_id"] == rid]
            if not sub.empty and entity_column in sub.columns:
                # Reject conflicting cluster assignments for the same entity, and deduplicate exact
                # duplicate rows so numerator and denominator both count UNIQUE entities (never >100%!).
                n_cl_per_ent = sub.groupby(entity_column)[cluster_column].nunique()
                conflicting = sorted(n_cl_per_ent[n_cl_per_ent > 1].index.astype(str).tolist())
                if conflicting:
                    raise ValueError(
                        f"Recording {rid!r} assigns {entity_column}(s) {conflicting[:5]} to multiple "
                        f"{cluster_column!r} clusters simultaneously."
                    )
                sub_unique = sub.drop_duplicates(subset=[entity_column]).copy()
                n_tot = int(len(sub_unique))
                counts = sub_unique.groupby(cluster_column).size().to_dict()
            else:
                n_tot = int(len(sub))
                counts = sub.groupby(cluster_column).size().to_dict() if not sub.empty else {}
            for cl in cluster_list:
                cnt = int(counts.get(cl, 0))
                rec_rows.append(
                    {
                        "recording_id": rid,
                        "animal_id": str(rec.animal_id),
                        "group": str(rec.group),
                        "analysis_label": str(cl),
                        "n_units_in_cluster": cnt,
                        "n_units_total": n_tot,
                        "cluster_fraction": float(cnt / n_tot) if n_tot > 0 else np.nan,
                    }
                )
        rec_df = pd.DataFrame(rec_rows)
        animal_df = (
            rec_df.groupby(["animal_id", "group", "analysis_label"], observed=True)
            .agg(
                cluster_fraction=("cluster_fraction", "mean"),
                n_units_in_cluster=("n_units_in_cluster", "sum"),
                n_units_total=("n_units_total", "sum"),
                n_recordings_in_animal=("recording_id", "nunique"),
            )
            .reset_index()
            .rename(columns={"animal_id": "inference_unit_id"})
        )
        animal_df["inference_unit_type"] = "animal"
        assert_inference_unit_table(animal_df, strict_animal_only=True)
        return animal_df

    def compare_groups(
        self,
        inference_table: pd.DataFrame,
        *,
        value_column: str,
        group_order: Sequence[str] | None = None,
        primary_test: str = "auto",
    ) -> pd.DataFrame:
        """Primary animal-level (or explicit sub-animal exploratory) group contrast per `analysis_label` with small-N guard & BH-FDR.

        Emits ONE prespecified primary test (never two interchangeable primary p-values).
        Sub-animal tables are retained and tested with explicit `pseudoreplication_caution=True` metadata.
        """
        prepared, is_sub_animal, unit_level_tag = self._prepare_inference_input(inference_table)
        df = prepared.copy()
        df["inference_unit_id"] = df["inference_unit_id"].astype(str).str.strip()
        df["analysis_label"] = df["analysis_label"].astype(str).str.strip()
        if "group" in df.columns:
            df["group"] = df["group"].astype(str).str.strip()
        known_groups = self.group_order
        known_group_set = set(known_groups)
        if group_order is not None:
            groups = [str(g).strip() for g in group_order]
            if not groups or any(not g for g in groups):
                raise ValueError(f"group_order must contain non-empty group names; got {list(group_order)!r}.")
            if len(groups) != len(set(groups)):
                dups = sorted({g for g in groups if groups.count(g) > 1})
                raise ValueError(
                    f"group_order must not contain duplicate group names (duplicates: {dups}; got {list(group_order)!r})."
                )
            unknown_groups = [g for g in groups if g not in known_group_set]
            if unknown_groups:
                raise ValueError(
                    f"group_order contains unknown group name(s) {unknown_groups} not present in cohort recordings "
                    f"(available: {known_groups})."
                )
        else:
            groups = known_groups
        min_per_group = max(3, self.minimum_n_for_test // 2)
        pt_norm = str(primary_test or "auto").strip().lower()
        allowed_tests = {
            "auto",
            "parametric",
            "nonparametric",
            "wilcoxon",
            "wilcoxon_paired",
            "paired_t",
            "welch_t",
            "mannwhitney_u",
            "one_way_anova",
            "kruskal_wallis",
            "friedman_repeated",
        }
        if pt_norm not in allowed_tests:
            raise ValueError(f"Unsupported primary_test={primary_test!r}; expected one of {sorted(allowed_tests)}.")

        if self.experimental_design == "independent" and not is_sub_animal:
            sub_in_groups = df.loc[df["group"].astype(str).isin(groups)]
            if not sub_in_groups.empty:
                g_per_anim = sub_in_groups.groupby(sub_in_groups["inference_unit_id"].astype(str))["group"].nunique()
                overlap_anims = sorted(g_per_anim[g_per_anim > 1].index.tolist())
                if overlap_anims:
                    raise ValueError(
                        f"Independent design violation: animal(s) {overlap_anims[:6]} appear in multiple groups "
                        f"among {groups}; cannot double-count the same biological replicates across independent groups."
                    )

        effective_design = self.experimental_design
        extra_caution_note = ""
        if is_sub_animal and self.experimental_design == "paired" and len(groups) >= 2:
            # In separate Pre vs Post sessions, sorted unit IDs are session-specific (0 shared IDs across groups).
            # Automatically evaluate unpaired across-session sub-animal contrast instead of failing with 0 shared pairs.
            id_sets_by_g = [
                set(df.loc[df["group"].astype(str) == g, "inference_unit_id"].astype(str))
                for g in groups
            ]
            shared_across_groups = set.intersection(*id_sets_by_g) if id_sets_by_g else set()
            if not shared_across_groups:
                effective_design = "independent"
                extra_caution_note = "sub_animal_unpaired_across_sessions"
                pt_norm = {
                    "paired_t": "welch_t",
                    "wilcoxon": "mannwhitney_u",
                    "wilcoxon_paired": "mannwhitney_u",
                    "friedman_repeated": "kruskal_wallis",
                }.get(pt_norm, pt_norm)

        if is_sub_animal and "animal_id" in df.columns and len(groups) >= 2:
            anim_counts_by_g = [
                int(df.loc[df["group"].astype(str) == g, "animal_id"].dropna().astype(str).str.strip().replace("", np.nan).dropna().nunique())
                for g in groups
            ]
            if sum(1 for c in anim_counts_by_g if c >= 2) < 2:
                tag_low = "low_biological_animal_n"
                extra_caution_note = f"{extra_caution_note};{tag_low}" if extra_caution_note else tag_low

        rows: list[dict[str, Any]] = []
        for label, sub in df.groupby("analysis_label", sort=False):
            row: dict[str, Any] = {
                "analysis_label": str(label),
                "endpoint": str(value_column),
                "experimental_design": effective_design,
                "inference_unit_type": unit_level_tag if is_sub_animal else "animal",
                "minimum_n_for_test": int(self.minimum_n_for_test),
                "n_groups": len(groups),
                "group_order_source": "explicit" if group_order is not None else self.group_order_source,
                "contrast_reference": groups[0] if len(groups) == 2 else "",
                "contrast_comparison": groups[1] if len(groups) == 2 else "",
            }
            arrays: list[np.ndarray] = []
            for g in groups:
                vals = _to_finite_float_series(sub.loc[sub["group"].astype(str) == g, value_column]).dropna().to_numpy(float)
                arrays.append(vals)
                row[f"n_{g}"] = int(vals.size)
                row[f"mean_{g}"] = float(np.mean(vals)) if vals.size else np.nan
                row[f"median_{g}"] = float(np.median(vals)) if vals.size else np.nan
                row[f"sd_{g}"] = float(np.std(vals, ddof=1)) if vals.size >= 2 else np.nan
                row[f"sem_{g}"] = float(np.std(vals, ddof=1) / math.sqrt(vals.size)) if vals.size >= 2 else np.nan
                row[f"iqr_{g}"] = _iqr(vals)

            row["primary_test"] = "not_estimable"
            row["test_status"] = "not_estimable"
            row["p_value"] = np.nan
            row["effect_size_name"] = "not_estimable"
            row["effect_size"] = np.nan
            row["ci95_low"] = np.nan
            row["ci95_high"] = np.nan
            row["min_achievable_p_value"] = np.nan
            row["alpha_0p05_achievable"] = False

            # Never run inferential group tests when 1/f fit ranges could not be verified as comparable
            # across recordings (preserve descriptive means/medians/counts only).
            lab_s = str(label).strip()
            if (
                lab_s in {"aperiodic_range_unknown", "aperiodic_unestimable"}
                or lab_s.endswith("__aperiodic_range_unknown")
                or lab_s.endswith("__aperiodic_unestimable")
            ):
                row["test_status"] = "not_estimable_unverified_fit_range"
                rows.append(row)
                continue

            if len(groups) == 2 and effective_design == "paired":
                if pt_norm not in {"auto", "parametric", "nonparametric", "wilcoxon", "wilcoxon_paired", "paired_t"}:
                    raise ValueError(
                        f"primary_test={primary_test!r} is incompatible with 2-group paired design "
                        "(use 'auto', 'paired_t', 'nonparametric', 'wilcoxon', or 'wilcoxon_paired')."
                    )
                use_wilcoxon = pt_norm in {"nonparametric", "wilcoxon", "wilcoxon_paired"}
                g1, g2 = groups
                piv = (
                    sub.assign(_v=_to_finite_float_series(sub[value_column]))
                    .pivot_table(index="inference_unit_id", columns="group", values="_v", aggfunc="mean")
                    .reindex(columns=[g1, g2])
                    .dropna()
                )
                if not piv.empty:
                    v1_arr = piv[g1].to_numpy(float)
                    v2_arr = piv[g2].to_numpy(float)
                    raw_diffs = v2_arr - v1_arr
                    tol_p = 1.0e-12 * (np.abs(v2_arr) + np.abs(v1_arr))
                    diffs = np.where(np.abs(raw_diffs) <= tol_p, 0.0, raw_diffs)
                    scale_p = float(np.max(np.abs(np.concatenate([v1_arr, v2_arr]))))
                else:
                    v1_arr = np.empty(0, dtype=float)
                    v2_arr = np.empty(0, dtype=float)
                    diffs = np.empty(0, dtype=float)
                    scale_p = 0.0
                n_pairs = len(diffs)
                # Ensure paired group summary statistics reflect the exact shared paired cohort
                # so `mean_<g2> - mean_<g1>` matches `effect_size` (`paired_mean_diff`) identically!
                row[f"n_total_{g1}"] = int(len(arrays[0]))
                row[f"n_total_{g2}"] = int(len(arrays[1]))
                sub_2g_fin = sub.loc[
                    sub["group"].astype(str).isin([g1, g2])
                    & _to_finite_float_series(sub[value_column]).notna()
                ]
                n_unique_present_2g = int(sub_2g_fin["inference_unit_id"].astype(str).nunique())
                row["n_unpaired_dropped"] = int(max(0, n_unique_present_2g - n_pairs))
                for gx, vx in ((g1, v1_arr), (g2, v2_arr)):
                    row[f"n_{gx}"] = int(vx.size)
                    row[f"mean_{gx}"] = float(np.mean(vx)) if vx.size else np.nan
                    row[f"median_{gx}"] = float(np.median(vx)) if vx.size else np.nan
                    row[f"sd_{gx}"] = float(np.std(vx, ddof=1)) if vx.size >= 2 else np.nan
                    row[f"sem_{gx}"] = float(np.std(vx, ddof=1) / math.sqrt(vx.size)) if vx.size >= 2 else np.nan
                    row[f"iqr_{gx}"] = _iqr(vx)
                row["n_pairs"] = int(n_pairs)
                row["effect_size_name"] = f"paired_mean_diff_{g2}_minus_{g1}"
                row["effect_size"] = float(np.mean(diffs)) if n_pairs else np.nan
                ci_lo, ci_hi = _mean_ci95(diffs)
                row["ci95_low"] = ci_lo
                row["ci95_high"] = ci_hi
                sd_d = float(np.std(diffs, ddof=1)) if n_pairs >= 2 else np.nan
                if np.isfinite(sd_d) and sd_d <= 1.0e-12 * scale_p:
                    sd_d = 0.0
                row["cohen_dz"] = float(np.mean(diffs) / sd_d) if (np.isfinite(sd_d) and sd_d > 0) else np.nan
                nz_tol = 1.0e-12 * scale_p if scale_p > 0.0 else 0.0
                nz_all = int(np.count_nonzero(np.abs(diffs) > nz_tol))
                min_rank_p = _safe_wilcoxon_min_p(nz_all)
                if use_wilcoxon:
                    row["min_achievable_p_value"] = min_rank_p
                    row["alpha_0p05_achievable"] = bool(
                        n_pairs >= self.minimum_n_for_test
                        and nz_all >= self.minimum_n_for_test
                        and np.isfinite(min_rank_p)
                        and min_rank_p <= 0.05
                    )
                else:
                    can_t_paired = bool(n_pairs >= self.minimum_n_for_test and n_pairs >= 2)
                    row["min_achievable_p_value"] = 0.0 if can_t_paired else np.nan
                    row["alpha_0p05_achievable"] = can_t_paired
                if n_pairs < self.minimum_n_for_test:
                    row["primary_test"] = "wilcoxon_paired" if use_wilcoxon else "paired_t"
                    row["test_status"] = f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                else:
                    if use_wilcoxon:
                        nz = nz_all
                        row["primary_test"] = "wilcoxon_paired"
                        if nz >= self.minimum_n_for_test:
                            p_v = _exact_or_safe_wilcoxon_p(diffs, nz_tol, tie_tol=nz_tol)
                            if np.isfinite(p_v):
                                row["p_value"] = p_v
                                row["test_status"] = "tested"
                            else:
                                row["p_value"] = np.nan
                                row["test_status"] = "not_estimable_zero_variance"
                        else:
                            row["test_status"] = f"descriptive_underpowered_nonzero<{self.minimum_n_for_test}"
                    else:
                        row["primary_test"] = "paired_t"
                        if not np.isfinite(sd_d) or sd_d == 0.0:
                            row["p_value"] = np.nan
                            row["test_status"] = "not_estimable_zero_variance"
                        else:
                            p_v = float(stats.ttest_1samp(diffs, 0.0).pvalue)
                            if np.isfinite(p_v):
                                row["p_value"] = p_v
                                row["test_status"] = "tested"
                            else:
                                row["p_value"] = np.nan
                                row["test_status"] = "not_estimable_zero_variance"
            elif len(groups) == 2:
                if pt_norm not in {"auto", "parametric", "nonparametric", "welch_t", "mannwhitney_u"}:
                    raise ValueError(
                        f"primary_test={primary_test!r} is incompatible with 2-group independent design "
                        "(use 'auto', 'welch_t', 'nonparametric', or 'mannwhitney_u')."
                    )
                use_mwu = pt_norm in {"nonparametric", "mannwhitney_u"}
                g1, g2 = groups
                a1, a2 = arrays[0], arrays[1]
                scale_12 = max(
                    float(np.max(np.abs(a1))) if len(a1) else 0.0,
                    float(np.max(np.abs(a2))) if len(a2) else 0.0,
                )
                raw_md = float(np.mean(a2) - np.mean(a1)) if (len(a1) and len(a2)) else np.nan
                if np.isfinite(raw_md) and abs(raw_md) <= 1.0e-12 * scale_12:
                    raw_md = 0.0
                row["effect_size_name"] = f"hedges_g_{g2}_vs_{g1}"
                row["effect_size"] = hedges_g(a2, a1)
                row["mean_diff"] = raw_md
                ci_lo, ci_hi = _welch_diff_ci95(a2, a1)
                row["ci95_low"] = ci_lo
                row["ci95_high"] = ci_hi
                rank_min_p = _safe_mwu_min_p(len(a1), len(a2))
                row["rank_test_min_achievable_p_value"] = rank_min_p
                can_test_2g = bool(min(len(a1), len(a2)) >= min_per_group and (len(a1) + len(a2)) >= self.minimum_n_for_test)
                if use_mwu:
                    row["min_achievable_p_value"] = rank_min_p
                    row["alpha_0p05_achievable"] = bool(can_test_2g and np.isfinite(rank_min_p) and rank_min_p <= 0.05)
                else:
                    row["min_achievable_p_value"] = 0.0 if (can_test_2g and min(len(a1), len(a2)) >= 2) else np.nan
                    row["alpha_0p05_achievable"] = bool(can_test_2g and min(len(a1), len(a2)) >= 2)
                if not can_test_2g:
                    row["primary_test"] = "mannwhitney_u" if use_mwu else "welch_t"
                    row["test_status"] = f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                elif use_mwu:
                    row["primary_test"] = "mannwhitney_u"
                    p_v = _exact_or_safe_mannwhitney_p(a2, a1)
                    if np.isfinite(p_v):
                        row["p_value"] = p_v
                        row["test_status"] = "tested"
                    else:
                        row["p_value"] = np.nan
                        row["test_status"] = "not_estimable_zero_variance"
                else:
                    row["primary_test"] = "welch_t"
                    sd1 = float(np.std(a1, ddof=1)) if len(a1) >= 2 else 0.0
                    sd2 = float(np.std(a2, ddof=1)) if len(a2) >= 2 else 0.0
                    if sd1 <= 1.0e-12 * scale_12 and sd2 <= 1.0e-12 * scale_12:
                        row["p_value"] = np.nan
                        row["test_status"] = "not_estimable_zero_variance"
                    else:
                        p_v = float(stats.ttest_ind(a2, a1, equal_var=False).pvalue)
                        if np.isfinite(p_v):
                            row["p_value"] = p_v
                            row["test_status"] = "tested"
                        else:
                            row["p_value"] = np.nan
                            row["test_status"] = "not_estimable_zero_variance"
            elif len(groups) > 2:
                if effective_design == "paired":
                    if pt_norm not in {"auto", "parametric", "nonparametric", "friedman_repeated"}:
                        raise ValueError(
                            f"primary_test={primary_test!r} is incompatible with >2-group paired design "
                            "(use 'auto' or 'friedman_repeated')."
                        )
                    # FIX (P0): Never silently fall back to independent ANOVA on paired >2 groups!
                    piv = (
                        sub.assign(_v=_to_finite_float_series(sub[value_column]))
                        .pivot_table(index="inference_unit_id", columns="group", values="_v", aggfunc="mean")
                        .reindex(columns=groups)
                        .dropna()
                    )
                    n_complete = len(piv)
                    for gx, ax in zip(groups, arrays):
                        row[f"n_total_{gx}"] = int(len(ax))
                    sub_mg_fin = sub.loc[
                        sub["group"].astype(str).isin(groups)
                        & _to_finite_float_series(sub[value_column]).notna()
                    ]
                    n_unique_present_mg = int(sub_mg_fin["inference_unit_id"].astype(str).nunique())
                    row["n_unpaired_dropped"] = int(max(0, n_unique_present_mg - n_complete))
                    for gx in groups:
                        vx = piv[gx].to_numpy(float) if n_complete > 0 else np.empty(0, dtype=float)
                        row[f"n_{gx}"] = int(vx.size)
                        row[f"mean_{gx}"] = float(np.mean(vx)) if vx.size else np.nan
                        row[f"median_{gx}"] = float(np.median(vx)) if vx.size else np.nan
                        row[f"sd_{gx}"] = float(np.std(vx, ddof=1)) if vx.size >= 2 else np.nan
                        row[f"sem_{gx}"] = float(np.std(vx, ddof=1) / math.sqrt(vx.size)) if vx.size >= 2 else np.nan
                        row[f"iqr_{gx}"] = _iqr(vx)
                    row["n_pairs"] = int(n_complete)
                    row["primary_test"] = "friedman_repeated"
                    row["effect_size_name"] = "kendalls_w"
                    row["effect_size"] = np.nan
                    k_grp = len(groups)
                    row["min_achievable_p_value"] = np.nan
                    row["alpha_0p05_achievable"] = False
                    row["friedman_method"] = "not_estimable"
                    chi2_v = np.nan
                    p_v = np.nan
                    if n_complete >= 2:
                        mat_f = piv[groups].to_numpy(float)
                        max_abs_f = float(np.max(np.abs(mat_f))) if mat_f.size else 0.0
                        tol_f = 1.0e-12 * max_abs_f if max_abs_f > 0.0 else 0.0
                        mat_fs = np.empty_like(mat_f)
                        all_rows_const = True
                        for ri in range(n_complete):
                            row_s = _snap_near_ties(mat_f[ri, :], tol_f)
                            mat_fs[ri, :] = row_s
                            if float(np.ptp(row_s)) > tol_f:
                                all_rows_const = False
                        if not all_rows_const:
                            try:
                                f_res = stats.friedmanchisquare(*[mat_fs[:, j] for j in range(k_grp)])
                                chi2_v = float(f_res.statistic)
                                p_v, min_f_p, method = _friedman_tail(mat_fs, chi2_v)
                                row["friedman_method"] = method
                                row["min_achievable_p_value"] = min_f_p
                                row["alpha_0p05_achievable"] = bool(
                                    n_complete >= self.minimum_n_for_test and min_f_p <= 0.05
                                )
                            except ValueError:
                                chi2_v = np.nan
                                p_v = np.nan
                    if np.isfinite(chi2_v) and n_complete >= 1 and k_grp >= 2:
                        row["effect_size"] = float(np.clip(chi2_v / float(n_complete * (k_grp - 1)), 0.0, 1.0))
                    if n_complete < self.minimum_n_for_test:
                        row["test_status"] = f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                    else:
                        if np.isfinite(p_v):
                            row["p_value"] = p_v
                            row["test_status"] = "tested"
                        else:
                            row["p_value"] = np.nan
                            row["test_status"] = "not_estimable_zero_variance"
                else:
                    if pt_norm not in {"auto", "parametric", "nonparametric", "one_way_anova", "kruskal_wallis"}:
                        raise ValueError(
                            f"primary_test={primary_test!r} is incompatible with >2-group independent design "
                            "(use 'auto', 'one_way_anova', 'nonparametric', or 'kruskal_wallis')."
                        )
                    use_kw = pt_norm in {"nonparametric", "kruskal_wallis"}
                    row["primary_test"] = "kruskal_wallis" if use_kw else "one_way_anova"
                    ns_arr = [int(len(a)) for a in arrays]
                    can_test_mg = bool(all(n >= min_per_group for n in ns_arr))
                    if use_kw:
                        if all(n >= 1 for n in ns_arr):
                            kw_min_p = _safe_kw_min_p(ns_arr)
                        else:
                            kw_min_p = np.nan
                        row["min_achievable_p_value"] = kw_min_p
                        row["alpha_0p05_achievable"] = bool(can_test_mg and np.isfinite(kw_min_p) and kw_min_p <= 0.05)
                    else:
                        row["min_achievable_p_value"] = 0.0 if can_test_mg else np.nan
                        row["alpha_0p05_achievable"] = can_test_mg
                    if not can_test_mg:
                        row["test_status"] = f"descriptive_underpowered_per_group<{min_per_group}"
                    elif use_kw:
                        pooled_kw = np.concatenate(arrays) if any(len(a) for a in arrays) else np.empty(0, dtype=float)
                        max_abs_kw = float(np.max(np.abs(pooled_kw))) if pooled_kw.size else 0.0
                        tol_kw = 1.0e-12 * max_abs_kw if max_abs_kw > 0.0 else 0.0
                        if pooled_kw.size == 0 or float(np.ptp(pooled_kw)) <= tol_kw:
                            p_v = np.nan
                        else:
                            pooled_kw_s = _snap_near_ties(pooled_kw, tol_kw)
                            if float(np.ptp(pooled_kw_s)) <= tol_kw:
                                p_v = np.nan
                            else:
                                kw_snapped: list[np.ndarray] = []
                                pos_kw = 0
                                for a_k in arrays:
                                    ln_k = int(len(a_k))
                                    kw_snapped.append(pooled_kw_s[pos_kw : pos_kw + ln_k])
                                    pos_kw += ln_k
                                try:
                                    p_v = float(stats.kruskal(*kw_snapped).pvalue)
                                except ValueError:
                                    p_v = np.nan
                        if np.isfinite(p_v):
                            row["p_value"] = p_v
                            row["test_status"] = "tested"
                        else:
                            row["p_value"] = np.nan
                            row["test_status"] = "not_estimable_zero_variance"
                    else:
                        scale_all = max((float(np.max(np.abs(a))) for a in arrays if len(a)), default=0.0)
                        sds_all = [float(np.std(a, ddof=1)) if len(a) >= 2 else 0.0 for a in arrays]
                        if all(sd <= 1.0e-12 * scale_all for sd in sds_all):
                            row["p_value"] = np.nan
                            row["test_status"] = "not_estimable_zero_variance"
                        else:
                            p_v = float(stats.f_oneway(*arrays).pvalue)
                            if np.isfinite(p_v):
                                row["p_value"] = p_v
                                row["test_status"] = "tested"
                            else:
                                row["p_value"] = np.nan
                                row["test_status"] = "not_estimable_zero_variance"
            rows.append(row)

        out = pd.DataFrame(rows)
        if not out.empty:
            out["fdr_q_value"] = bh_fdr(out["p_value"].to_numpy(float))
        return _attach_sub_animal_caution(
            out,
            is_sub_animal=is_sub_animal,
            unit_level_tag=unit_level_tag,
            extra_note=extra_caution_note,
        )

    def paired_contrasts(
        self,
        inference_table: pd.DataFrame,
        contrasts: Sequence[tuple[str, str]],
        *,
        value_column: str,
        group_filter: str | None = None,
        stratify_by_group: bool | None = None,
        primary_test: str = "wilcoxon_paired",
        fdr_scope: str = "within_group",
    ) -> pd.DataFrame:
        """Within-animal paired contrasts across phases/labels with small-N gating & BH-FDR.

        Stratifies by `group` across BOTH `paired` and `independent` designs by default so
        distinct experimental arms (e.g. Vehicle vs. Drug) are NEVER pooled into one mixed
        test unless `stratify_by_group=False` is explicitly requested on an independent cohort.
        `fdr_scope` controls BH-FDR family scope: `'within_group'` (default, per experimental arm)
        or `'global'` (across all returned rows jointly).
        """
        pt_norm = str(primary_test or "wilcoxon_paired").strip().lower()
        if pt_norm not in {"wilcoxon_paired", "paired_t"}:
            raise ValueError(
                f"Unsupported primary_test={primary_test!r} in paired_contrasts; "
                "expected 'wilcoxon_paired' or 'paired_t'."
            )
        fdr_scope_norm = str(fdr_scope or "within_group").strip().lower()
        if fdr_scope_norm not in {"within_group", "global"}:
            raise ValueError(f"fdr_scope must be 'within_group' or 'global'; got {fdr_scope!r}")
        prepared, is_sub_animal, unit_level_tag = self._prepare_inference_input(inference_table)
        work = prepared.copy()
        work["inference_unit_id"] = work["inference_unit_id"].astype(str).str.strip()
        work["analysis_label"] = work["analysis_label"].astype(str).str.strip()
        if "group" in work.columns:
            work["group"] = work["group"].astype(str).str.strip()
        if group_filter is not None:
            strata_groups: list[str | None] = [str(group_filter)]
        elif self.experimental_design == "paired" and "group" in work.columns and not work.empty:
            strata_groups = list(dict.fromkeys(work["group"].astype(str).tolist()))
        elif stratify_by_group is False:
            strata_groups = [None]
        elif "group" in work.columns and not work.empty:
            strata_groups = list(dict.fromkeys(work["group"].astype(str).tolist()))
        else:
            strata_groups = [None]

        rows: list[dict[str, Any]] = []
        for grp_name in strata_groups:
            sub = work.loc[work["group"].astype(str) == grp_name].copy() if grp_name is not None else work
            for ref_lab, comp_lab in contrasts:
                if str(ref_lab).strip() == str(comp_lab).strip():
                    raise ValueError(
                        f"Self-contrast is not permitted in paired_contrasts: ref_label and comp_label were both {str(ref_lab).strip()!r}."
                    )
                r_df = sub.loc[sub["analysis_label"] == str(ref_lab)].set_index("inference_unit_id")
                c_df = sub.loc[sub["analysis_label"] == str(comp_lab)].set_index("inference_unit_id")
                # Defensive guard against duplicate animal rows inside a stratum
                if r_df.index.duplicated().any() or c_df.index.duplicated().any():
                    raise ValueError(
                        f"Duplicate animal rows in paired_contrasts for group={grp_name!r}; "
                        "stratify by condition/group before computing paired contrasts."
                    )
                shared = sorted(set(r_df.index) & set(c_df.index))
                available = int(sub["inference_unit_id"].nunique())
                if not is_sub_animal:
                    cohort = self.recordings if grp_name is None else self.recordings[self.recordings["group"] == grp_name]
                    available = int(cohort["animal_id"].nunique())
                base_row: dict[str, Any] = {
                    "group": grp_name if grp_name is not None else "all",
                    "contrast": f"{comp_lab}_vs_{ref_lab}",
                    "n_eligible": available,
                    "n_reference": int(_to_finite_float_series(r_df[value_column]).notna().sum()),
                    "n_comparison": int(_to_finite_float_series(c_df[value_column]).notna().sum()),
                    "n_unpaired_dropped": available,
                    "endpoint": value_column,
                    "primary_test": pt_norm,
                    "minimum_n_for_test": int(self.minimum_n_for_test),
                }
                if not shared:
                    rows.append(
                        {
                            **base_row,
                            "n_pairs": 0,
                            "mean_paired_delta": np.nan,
                            "median_paired_delta": np.nan,
                            "sd_paired_delta": np.nan,
                            "sem_paired_delta": np.nan,
                            "iqr_paired_delta": np.nan,
                            "ci95_low": np.nan,
                            "ci95_high": np.nan,
                            "min_achievable_p_value": np.nan,
                            "alpha_0p05_achievable": False,
                            "p_value": np.nan,
                            "test_status": "no_shared_animals",
                        }
                    )
                    continue
                pair = pd.DataFrame(
                    {
                        "ref": _to_finite_float_series(r_df.loc[shared, value_column]),
                        "comp": _to_finite_float_series(c_df.loc[shared, value_column]),
                    }
                ).dropna()
                ref_arr = pair["ref"].to_numpy(float)
                comp_arr = pair["comp"].to_numpy(float)
                raw_deltas = comp_arr - ref_arr
                tol_pc = 1.0e-12 * (np.abs(comp_arr) + np.abs(ref_arr))
                deltas = np.where(np.abs(raw_deltas) <= tol_pc, 0.0, raw_deltas)
                n_pairs = len(deltas)
                nz = int(np.count_nonzero(np.abs(deltas) > 0.0))
                ci_lo, ci_hi = _mean_ci95(deltas)
                scale_pc = float(np.max(np.abs(np.concatenate([ref_arr, comp_arr])))) if n_pairs > 0 else 0.0
                sd_pc = float(np.std(deltas, ddof=1)) if n_pairs >= 2 else np.nan
                sd_pc_tol = 1.0e-12 * scale_pc if scale_pc > 0.0 else 0.0
                if pt_norm == "paired_t":
                    min_rank_p = 0.0 if n_pairs >= self.minimum_n_for_test else np.nan
                    if n_pairs < self.minimum_n_for_test:
                        p_val = np.nan
                        status = f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                    elif n_pairs < 2 or not np.isfinite(sd_pc) or sd_pc <= sd_pc_tol:
                        p_val = np.nan
                        status = "not_estimable_zero_variance"
                    else:
                        p_val = float(stats.ttest_1samp(deltas, popmean=0.0).pvalue)
                        if np.isfinite(p_val):
                            status = "tested_paired_t"
                        else:
                            p_val = np.nan
                            status = "not_estimable_zero_variance"
                else:
                    min_rank_p = _safe_wilcoxon_min_p(nz)
                    if nz < self.minimum_n_for_test:
                        p_val = np.nan
                        status = f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                    else:
                        p_val = _exact_or_safe_wilcoxon_p(deltas, 0.0, tie_tol=sd_pc_tol)
                        if np.isfinite(p_val):
                            status = "tested_wilcoxon_paired"
                        else:
                            p_val = np.nan
                            status = "not_estimable_zero_variance"
                rows.append(
                    {
                        **base_row,
                        "n_pairs": n_pairs,
                        "n_unpaired_dropped": available - n_pairs,
                        "mean_paired_delta": float(np.mean(deltas)) if n_pairs else np.nan,
                        "median_paired_delta": float(np.median(deltas)) if n_pairs else np.nan,
                        "sd_paired_delta": float(np.std(deltas, ddof=1)) if n_pairs >= 2 else np.nan,
                        "sem_paired_delta": float(np.std(deltas, ddof=1) / math.sqrt(n_pairs)) if n_pairs >= 2 else np.nan,
                        "iqr_paired_delta": _iqr(deltas),
                        "ci95_low": ci_lo,
                        "ci95_high": ci_hi,
                        "min_achievable_p_value": min_rank_p,
                        "alpha_0p05_achievable": bool(np.isfinite(min_rank_p) and min_rank_p <= 0.05),
                        "p_value": p_val,
                        "test_status": status,
                    }
                )
        out = pd.DataFrame(rows)
        if not out.empty:
            out["fdr_q_value"] = np.nan
            out["fdr_alpha_0p05_achievable"] = False
            if fdr_scope_norm == "within_group" and "group" in out.columns and out["group"].nunique(dropna=False) > 1:
                for _, grp_idx in out.groupby("group", sort=False).groups.items():
                    idx_list = list(grp_idx)
                    sub_p = pd.to_numeric(out.loc[idx_list, "p_value"], errors="coerce").to_numpy(float)
                    out.loc[idx_list, "fdr_q_value"] = bh_fdr(sub_p)
                    n_tested_g = max(1, int(np.isfinite(sub_p).sum()))
                    min_p_g = pd.to_numeric(out.loc[idx_list, "min_achievable_p_value"], errors="coerce").to_numpy(float)
                    out.loc[idx_list, "fdr_alpha_0p05_achievable"] = [
                        bool(np.isfinite(mp) and (mp * n_tested_g) <= 0.05) for mp in min_p_g
                    ]
            else:
                out["fdr_q_value"] = bh_fdr(out["p_value"].to_numpy(float))
                n_tested_fam = max(1, int(out["p_value"].notna().sum()))
                min_p_arr = pd.to_numeric(out["min_achievable_p_value"], errors="coerce").to_numpy(float)
                out["fdr_alpha_0p05_achievable"] = [
                    bool(np.isfinite(mp) and (mp * n_tested_fam) <= 0.05) for mp in min_p_arr
                ]
        return _attach_sub_animal_caution(
            out,
            is_sub_animal=is_sub_animal,
            unit_level_tag=unit_level_tag,
        )

    def difference_in_differences(
        self,
        inference_table: pd.DataFrame,
        *,
        pre_label: str,
        post_label: str,
        value_column: str,
        arm_column: str = "group",
        vehicle_arm: str = "Vehicle",
        treatment_arm: str = "Drug",
    ) -> pd.DataFrame:
        """Time-matched Vehicle Difference-in-Differences (`Delta_Drug - Delta_Vehicle`) at animal level.

        FIX (P1): Respects `experimental_design`:
        - `paired`: computes within-animal `Delta_Drug_i - Delta_Vehicle_i` across shared animals,
          enforces `n_pairs >= minimum_n_for_test`, and runs a paired t-test (`tested_paired_did`).
        - `independent`: requires disjoint animal sets across arms, enforces per-arm & total N
          gates, and runs Welch's independent t-test (`tested_welch_did`).
        """
        prepared, is_sub_animal, unit_level_tag = self._prepare_inference_input(
            inference_table, check_independent_overlap=False
        )
        inference_table = prepared.copy()
        inference_table["inference_unit_id"] = inference_table["inference_unit_id"].astype(str).str.strip()
        inference_table["analysis_label"] = inference_table["analysis_label"].astype(str).str.strip()
        if arm_column in inference_table.columns:
            inference_table[arm_column] = inference_table[arm_column].astype(str).str.strip()
        if str(pre_label).strip() == str(post_label).strip():
            raise ValueError(
                f"pre_label and post_label must be distinct for difference_in_differences; both were {str(pre_label).strip()!r}."
            )
        v_arm = str(vehicle_arm or "").strip()
        t_arm = str(treatment_arm or "").strip()
        if not v_arm or not t_arm:
            raise ValueError("Both vehicle_arm and treatment_arm must be non-empty for difference_in_differences.")
        if v_arm == t_arm:
            raise ValueError(f"vehicle_arm and treatment_arm must be distinct; both were {v_arm!r}.")
        known_arms = (
            set(self.recordings[arm_column].astype(str).str.strip())
            if arm_column in self.recordings.columns
            else set(inference_table[arm_column].astype(str).str.strip())
        )
        missing_arms = [a for a in (v_arm, t_arm) if a not in known_arms]
        if missing_arms:
            raise ValueError(
                f"Unknown arm(s) {missing_arms} for {arm_column!r} (available: {sorted(known_arms)})."
            )

        def _arm_deltas(arm_name: str) -> pd.Series:
            sub = inference_table.loc[inference_table[arm_column].astype(str) == str(arm_name)]
            pre_s = sub.loc[sub["analysis_label"].astype(str) == str(pre_label)].set_index("inference_unit_id")[value_column]
            post_s = sub.loc[sub["analysis_label"].astype(str) == str(post_label)].set_index("inference_unit_id")[value_column]
            if pre_s.index.duplicated().any() or post_s.index.duplicated().any():
                raise ValueError(
                    f"Duplicate animal rows for arm={arm_name!r} in difference_in_differences; "
                    "aggregate to one value per animal x arm x phase first."
                )
            shared_arm = sorted(set(pre_s.index) & set(post_s.index))
            if not shared_arm:
                return pd.Series(dtype=float), pd.Series(dtype=float)
            v_pre = _to_finite_float_series(pre_s.loc[shared_arm])
            v_post = _to_finite_float_series(post_s.loc[shared_arm])
            valid_idx = v_pre.notna() & v_post.notna()
            v_pre = v_pre.loc[valid_idx]
            v_post = v_post.loc[valid_idx]
            raw_d = v_post - v_pre
            mag_s = v_post.abs() + v_pre.abs()
            d = raw_d.where(raw_d.abs() > 1.0e-12 * mag_s, 0.0)
            return d, mag_s

        d_veh_s, mag_veh_s = _arm_deltas(vehicle_arm)
        d_trt_s, mag_trt_s = _arm_deltas(treatment_arm)
        if d_veh_s.empty and d_trt_s.empty:
            raise ValueError(f"No shared animals between {pre_label!r} and {post_label!r} for arms {vehicle_arm!r}/{treatment_arm!r}")

        eff_did_paired = self.experimental_design == "paired"
        did_extra_note = ""
        if eff_did_paired and is_sub_animal and not (set(d_veh_s.index) & set(d_trt_s.index)):
            eff_did_paired = False
            did_extra_note = "sub_animal_unpaired_across_sessions"

        if eff_did_paired:
            shared_both = sorted(set(d_veh_s.index) & set(d_trt_s.index))
            if shared_both:
                raw_did = (d_trt_s.loc[shared_both] - d_veh_s.loc[shared_both]).to_numpy(float)
                tot_mag = (mag_trt_s.loc[shared_both] + mag_veh_s.loc[shared_both]).to_numpy(float)
                did_vals = np.where(np.abs(raw_did) <= 1.0e-12 * tot_mag, 0.0, raw_did)
                did_scale = float(np.max(tot_mag)) if tot_mag.size else 0.0
            else:
                did_vals = np.empty(0, dtype=float)
                did_scale = 0.0
            n_pairs = int(did_vals.size)
            did_mean = float(np.mean(did_vals)) if n_pairs else np.nan
            sd_d = float(np.std(did_vals, ddof=1)) if n_pairs >= 2 else np.nan
            if np.isfinite(sd_d) and sd_d <= 1.0e-12 * did_scale:
                sd_d = 0.0
            dz = float(did_mean / sd_d) if (np.isfinite(sd_d) and sd_d > 0) else np.nan
            if n_pairs < self.minimum_n_for_test:
                p_val = np.nan
                status = f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                primary_test = "paired_t_did"
            else:
                primary_test = "paired_t_did"
                if not np.isfinite(sd_d) or sd_d == 0.0:
                    p_val = np.nan
                    status = "not_estimable_zero_variance"
                else:
                    p_val = float(stats.ttest_1samp(did_vals, 0.0).pvalue)
                    if np.isfinite(p_val):
                        status = "tested_paired_did"
                    else:
                        p_val = np.nan
                        status = "not_estimable_zero_variance"
            ci_lo, ci_hi = _mean_ci95(did_vals)
            return _attach_sub_animal_caution(
                pd.DataFrame(
                    [
                        {
                            "endpoint": value_column,
                            "experimental_design": "paired",
                            "primary_test": primary_test,
                            "pre_label": pre_label,
                            "post_label": post_label,
                            "vehicle_arm": vehicle_arm,
                            "treatment_arm": treatment_arm,
                            "n_vehicle": int(d_veh_s.size),
                            "n_treatment": int(d_trt_s.size),
                            "n_pairs": n_pairs,
                            "minimum_n_for_test": int(self.minimum_n_for_test),
                            "did_mean": did_mean,
                            "sd_did": sd_d,
                            "ci95_low": ci_lo,
                            "ci95_high": ci_hi,
                            "cohen_dz": dz,
                            "hedges_g": np.nan,
                            "p_value": p_val,
                            "fdr_q_value": p_val,
                            "test_status": status,
                        }
                    ]
                ),
                is_sub_animal=is_sub_animal,
                unit_level_tag=unit_level_tag,
                extra_note=did_extra_note,
            )

        # Independent design: refuse crossover animals appearing in both arms
        overlap_animals = sorted(set(d_veh_s.index) & set(d_trt_s.index))
        if overlap_animals and not is_sub_animal:
            raise ValueError(
                f"Animal(s) {overlap_animals[:6]} appear in both {vehicle_arm!r} and {treatment_arm!r} "
                "under experimental_design='independent'; declare experimental_design='paired' instead."
            )
        d_veh = d_veh_s.to_numpy(float)
        d_trt = d_trt_s.to_numpy(float)
        scale_did = max(
            float(np.max(np.abs(d_veh))) if len(d_veh) else 0.0,
            float(np.max(np.abs(d_trt))) if len(d_trt) else 0.0,
        )
        op_scale_did = max(
            float(mag_veh_s.max()) if len(mag_veh_s) else 0.0,
            float(mag_trt_s.max()) if len(mag_trt_s) else 0.0,
            scale_did,
        )
        raw_did_mean = float(np.mean(d_trt) - np.mean(d_veh)) if (len(d_veh) and len(d_trt)) else np.nan
        did_mean_val = (
            0.0
            if (np.isfinite(raw_did_mean) and abs(raw_did_mean) <= 1.0e-12 * op_scale_did)
            else raw_did_mean
        )
        min_arm = max(3, self.minimum_n_for_test // 2)
        sd_v = float(np.std(d_veh, ddof=1)) if len(d_veh) >= 2 else 0.0
        sd_t = float(np.std(d_trt, ddof=1)) if len(d_trt) >= 2 else 0.0
        is_zero_var_did = bool(
            len(d_veh) >= 2
            and len(d_trt) >= 2
            and sd_v <= 1.0e-12 * op_scale_did
            and sd_t <= 1.0e-12 * op_scale_did
        )
        if min(len(d_veh), len(d_trt)) < min_arm or (len(d_veh) + len(d_trt)) < self.minimum_n_for_test:
            p_val = np.nan
            status = f"descriptive_underpowered_arm_n<{min_arm}"
        else:
            if is_zero_var_did:
                p_val = np.nan
                status = "not_estimable_zero_variance"
            else:
                p_val = float(stats.ttest_ind(d_trt, d_veh, equal_var=False).pvalue)
                if np.isfinite(p_val):
                    status = "tested_welch_did"
                else:
                    p_val = np.nan
                    status = "not_estimable_zero_variance"
                    is_zero_var_did = True
        ci_lo, ci_hi = (
            (did_mean_val, did_mean_val)
            if (is_zero_var_did and np.isfinite(did_mean_val))
            else _welch_diff_ci95(d_trt, d_veh)
        )
        g_did_val = (
            (0.0 if did_mean_val == 0.0 else np.nan)
            if is_zero_var_did
            else hedges_g(d_trt, d_veh)
        )
        return _attach_sub_animal_caution(
            pd.DataFrame(
                [
                    {
                        "endpoint": value_column,
                        "experimental_design": "independent",
                        "primary_test": "welch_t_did",
                        "pre_label": pre_label,
                        "post_label": post_label,
                        "vehicle_arm": vehicle_arm,
                        "treatment_arm": treatment_arm,
                        "n_vehicle": len(d_veh),
                        "n_treatment": len(d_trt),
                        "n_pairs": 0,
                        "minimum_n_for_test": int(self.minimum_n_for_test),
                        "did_mean": did_mean_val,
                        "ci95_low": ci_lo,
                        "ci95_high": ci_hi,
                        "cohen_dz": np.nan,
                        "hedges_g": g_did_val,
                        "p_value": p_val,
                        "fdr_q_value": p_val,
                        "test_status": status,
                    }
                ]
            ),
            is_sub_animal=is_sub_animal,
            unit_level_tag=unit_level_tag,
            extra_note=did_extra_note,
        )

    def repeated_factor_omnibus(
        self,
        inference_table: pd.DataFrame,
        *,
        value_column: str,
        n_permutations: int = 1000,
        exact_max_perms: int = 5000,
    ) -> pd.DataFrame:
        """Finite-sample-safe Group/Condition x Repeated-Factor (`analysis_label`) interaction omnibus.

        FIX (P1): Properly distinguishes within-subject `paired` 2xM designs from
        between-subject `independent` mixed designs, and distinguishes TRUE exact
        permutation enumeration (`exact_*`) from Monte Carlo permutation (`monte_carlo_*`):
        - `n_animals < minimum_n_for_test`: `descriptive_underpowered` (p = NaN)
        - `paired` design (2 within-subject conditions across M levels): computes
          per-animal paired difference profiles `D_i = y_{i,g2} - y_{i,g1}`, centers
          each animal's profile across levels, and tests non-zero level variation via
          within-animal sign-flipping (exact enumeration of all 2^N flips for 2^N <= exact_max_perms,
          else Monte Carlo).
        - Three or more paired conditions: permute whole condition profiles within
          each complete subject over shared levels, assuming exchangeable centered
          profiles under the interaction null. Report exclusions explicitly.
        - `independent` design (`6 <= N < 10`): exact enumeration over all C(N, n1)
          group assignments when C(N, n1) <= exact_max_perms (2 groups), else Monte Carlo.
        - `independent` design (`N >= 10`): animal-clustered GEE (`bias_reduced` for
          10..29, `robust` for >=30), falling back to permutation if statsmodels absent.
        """
        prepared, is_sub_animal, unit_level_tag = self._prepare_inference_input(inference_table)
        work = prepared[["inference_unit_id", "group", "analysis_label", value_column]].dropna().copy()
        work["inference_unit_id"] = work["inference_unit_id"].astype(str).str.strip()
        work["group"] = work["group"].astype(str).str.strip()
        work["analysis_label"] = work["analysis_label"].astype(str).str.strip()
        work[value_column] = _to_finite_float_series(work[value_column])
        work = work.dropna(subset=[value_column])

        n_animals = int(work["inference_unit_id"].nunique())
        groups = [g for g in self.group_order if g in set(work["group"])]
        levels = list(dict.fromkeys(work["analysis_label"].tolist()))
        n_groups = len(groups)
        n_levels = len(levels)

        omni_extra_note = ""
        eff_omni_design = self.experimental_design
        if is_sub_animal and self.experimental_design == "paired" and n_groups == 2:
            id_g1 = set(work.loc[work["group"] == groups[0], "inference_unit_id"])
            id_g2 = set(work.loc[work["group"] == groups[1], "inference_unit_id"])
            if not (id_g1 & id_g2):
                eff_omni_design = "independent"
                omni_extra_note = "sub_animal_unpaired_across_sessions"

        def _ret_omni(r_dict: dict[str, Any]) -> pd.DataFrame:
            return _attach_sub_animal_caution(
                pd.DataFrame([r_dict]),
                is_sub_animal=is_sub_animal,
                unit_level_tag=unit_level_tag,
                extra_note=omni_extra_note,
            )

        row: dict[str, Any] = {
            "endpoint": value_column,
            "experimental_design": eff_omni_design,
            "n_animals": n_animals,
            "minimum_n_for_test": int(self.minimum_n_for_test),
            "n_groups": n_groups,
            "n_levels": n_levels,
            "primary_test": "not_estimable",
            "statistic": np.nan,
            "p_value": np.nan,
            "n_permutations_evaluated": 0,
            "test_status": "not_estimable",
        }
        if n_groups < 2 or n_levels < 2:
            return _ret_omni(row)

        if eff_omni_design == "paired" and n_groups != len(self.group_order):
            row.update(test_status="not_estimable_missing_conditions", n_groups_dropped=len(self.group_order) - n_groups)
            return _ret_omni(row)

        # ---- Paired within-subject condition x level interaction ----
        if eff_omni_design == "paired":
            if n_groups > 2:
                # Establish the common trial grid before dropping incomplete animals.
                shared = sorted(set.intersection(*[
                    set(work.loc[work["group"] == g, "analysis_label"]) for g in groups
                ]))
                row.update(n_levels=len(shared), n_levels_dropped=n_levels - len(shared),
                           primary_test="paired_profile_permutation_interaction")
                if len(shared) < 2:
                    row.update(n_animals=0, n_unpaired_dropped=n_animals,
                               test_status="not_estimable_insufficient_shared_levels")
                    return _ret_omni(row)
                grid = pd.MultiIndex.from_product([groups, shared])
                panel = work.pivot_table(index="inference_unit_id", columns=["group", "analysis_label"],
                                         values=value_column, aggfunc="mean").reindex(columns=grid).dropna()
                n = len(panel)
                row.update(n_animals=n, n_unpaired_dropped=n_animals - n)
                if n < self.minimum_n_for_test:
                    row["test_status"] = f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                    return _ret_omni(row)
                x = panel.to_numpy(dtype=float, copy=True).reshape(n, n_groups, len(shared))
                scale = float(np.max(np.abs(x)))
                if scale:
                    x /= scale
                x -= x.mean(axis=2, keepdims=True)
                x -= x.mean(axis=1, keepdims=True)
                norm = n * float(np.sum(x*x))
                if norm <= 1e-24 * x.size:
                    row.update(test_status="not_estimable_zero_variance")
                    return _ret_omni(row)

                def score(profiles: np.ndarray) -> float:
                    return float(np.sum(profiles.sum(axis=0)**2) / norm)

                observed = score(x)
                # Fix one subject's order: the score is invariant to common relabelling.
                exact = (n-1) * math.lgamma(n_groups+1) <= math.log(max(1, exact_max_perms)) + 1e-12
                if exact:
                    draws = product(permutations(range(n_groups)), repeat=n-1)
                    count = math.factorial(n_groups)**(n-1)
                else:
                    count = int(n_permutations)
                    if count <= 0:
                        raise ValueError("n_permutations must be positive")
                    rng = np.random.default_rng(self.random_seed)
                    draws = (rng.random((n-1, n_groups)).argsort(axis=1) for _ in range(count))
                ge = 0
                subjects = np.arange(1, n)[:, None]
                shuffled = x.copy()
                for draw in draws:
                    shuffled[1:] = x[subjects, np.asarray(draw, dtype=int)]
                    ge += score(shuffled) >= observed - 1e-12
                row.update(statistic=observed, p_value=ge / count if exact else (ge + 1) / (count + 1),
                           primary_test=("exact" if exact else "monte_carlo") + "_paired_profile_permutation_interaction",
                           n_permutations_evaluated=count, test_status="tested")
                return _ret_omni(row)
            g1, g2 = groups[0], groups[1]
            p1 = work.loc[work["group"] == g1].pivot_table(index="inference_unit_id", columns="analysis_label", values=value_column, aggfunc="mean")
            p2 = work.loc[work["group"] == g2].pivot_table(index="inference_unit_id", columns="analysis_label", values=value_column, aggfunc="mean")
            common_levels = [lv for lv in levels if lv in p1.columns and lv in p2.columns]
            row["n_levels"] = int(len(common_levels))
            if len(common_levels) < 2:
                row["test_status"] = "not_estimable_insufficient_shared_levels"
                return _ret_omni(row)
            common_animals = sorted(set(p1.index) & set(p2.index))
            p1_aligned = p1.reindex(index=common_animals, columns=common_levels)
            p2_aligned = p2.reindex(index=common_animals, columns=common_levels)
            op1_mat = (
                p1_aligned.to_numpy(float)
                if not p1_aligned.empty
                else np.empty((0, len(common_levels)), dtype=float)
            )
            op2_mat = (
                p2_aligned.to_numpy(float)
                if not p2_aligned.empty
                else np.empty((0, len(common_levels)), dtype=float)
            )
            raw_p_mat = op2_mat - op1_mat
            fin_p_ops = np.concatenate([op1_mat[np.isfinite(op1_mat)], op2_mat[np.isfinite(op2_mat)]])
            val_scale_p = float(np.max(np.abs(fin_p_ops))) if fin_p_ops.size > 0 else 0.0
            all_pair_cols_p: list[np.ndarray] = []
            pair_cols_p: list[np.ndarray] = []
            for a_i in range(len(common_levels)):
                for b_i in range(a_i + 1, len(common_levels)):
                    raw_dd_ab = raw_p_mat[:, b_i] - raw_p_mat[:, a_i]
                    op_mag_ab = (
                        np.abs(op2_mat[:, b_i])
                        + np.abs(op1_mat[:, b_i])
                        + np.abs(op2_mat[:, a_i])
                        + np.abs(op1_mat[:, a_i])
                    )
                    # Snap floating-point cancellation residue relative to original operand scale to exact 0.0
                    # so unit conversions (e.g. spike counts / 3.0 s -> Hz) NEVER amplify 1e-16 roundoff into R^2 = 1!
                    dd_ab = np.where(
                        np.isfinite(raw_dd_ab) & (np.abs(raw_dd_ab) <= 1.0e-12 * op_mag_ab),
                        0.0,
                        raw_dd_ab,
                    )
                    n_fin_ab = int(np.count_nonzero(np.isfinite(dd_ab)))
                    if n_fin_ab > 0:
                        all_pair_cols_p.append(dd_ab)
                    if n_fin_ab >= self.minimum_n_for_test:
                        pair_cols_p.append(dd_ab)
            n_obs_paired = (
                int(np.count_nonzero(np.any(np.isfinite(np.column_stack(all_pair_cols_p)), axis=1)))
                if all_pair_cols_p
                else 0
            )
            if len(common_animals) < self.minimum_n_for_test or not pair_cols_p:
                row["n_animals"] = n_obs_paired
                row["primary_test"] = "paired_signflip_interaction"
                row["test_status"] = f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                return _ret_omni(row)

            dd_full = np.column_stack(pair_cols_p)
            keep_rows_p = np.any(np.isfinite(dd_full), axis=1)
            dd_mat = dd_full[keep_rows_p]
            n_complete = int(dd_mat.shape[0])
            row["n_animals"] = n_complete
            if n_complete < self.minimum_n_for_test:
                row["primary_test"] = "paired_signflip_interaction"
                row["test_status"] = f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                return _ret_omni(row)

            vp_mask = np.isfinite(dd_mat)
            np_col = np.sum(vp_mask.astype(float), axis=0)
            if np.any(np_col < self.minimum_n_for_test):
                row["primary_test"] = "paired_signflip_interaction"
                row["test_status"] = f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                return _ret_omni(row)
            dd_zero = np.where(vp_mask, dd_mat, 0.0)
            ss_total = float(np.sum(dd_zero ** 2))
            ss_floor_p = float(max(dd_mat.size, 1)) * ((1.0e-11 * val_scale_p) ** 2)

            def _paired_inter_stat(mat_z: np.ndarray) -> float:
                # Pairwise within-animal Condition x Level-Pair contrast R^2 = SS_inter / SS_total in [0, 1]:
                # strictly algebraically identical to row-centered R^2 on complete panels, and exact under partial missingness!
                if ss_total <= ss_floor_p or not np.isfinite(ss_total):
                    return 0.0
                s_col = np.sum(mat_z, axis=0)
                ss_inter = float(np.sum((s_col ** 2) / np_col))
                return float(min(1.0, max(0.0, ss_inter / ss_total)))

            obs = _paired_inter_stat(dd_zero)
            n_exact = 2 ** n_complete
            if n_exact <= exact_max_perms:
                ge = 0
                for signs in product((-1.0, 1.0), repeat=n_complete):
                    s_vec = np.asarray(signs, dtype=float)[:, None]
                    if _paired_inter_stat(dd_zero * s_vec) >= obs - 1e-12:
                        ge += 1
                row.update(
                    primary_test="exact_paired_signflip_permutation_interaction",
                    statistic=obs,
                    p_value=float(ge / n_exact),
                    n_permutations_evaluated=int(n_exact),
                    test_status="tested",
                )
            else:
                rng = np.random.default_rng(self.random_seed)
                ge = 0
                for _ in range(int(n_permutations)):
                    s_vec = rng.choice([-1.0, 1.0], size=(n_complete, 1))
                    if _paired_inter_stat(dd_zero * s_vec) >= obs - 1e-12:
                        ge += 1
                row.update(
                    primary_test="monte_carlo_paired_signflip_permutation_interaction",
                    statistic=obs,
                    p_value=float((1 + ge) / (int(n_permutations) + 1)),
                    n_permutations_evaluated=int(n_permutations),
                    test_status="tested",
                )
            return _ret_omni(row)

        # ---- Independent between-subject Group x Factor mixed interaction ----
        g_per_anim_om = work.groupby(work["inference_unit_id"].astype(str))["group"].nunique()
        overlap_om = sorted(g_per_anim_om[g_per_anim_om > 1].index.tolist())
        if overlap_om:
            raise ValueError(
                f"Independent design violation in repeated_factor_omnibus: animal(s) {overlap_om[:6]} "
                f"appear in multiple groups ({groups})."
            )
        # 1) Require >=2 repeated-factor levels jointly observed across ALL groups; otherwise
        #    between-group differences in within-animal change are unidentifiable!
        min_per_group = max(3, self.minimum_n_for_test // 2)
        shared_levels = [
            lv
            for lv in levels
            if all(
                int(work.loc[(work["group"] == g) & (work["analysis_label"] == lv), "inference_unit_id"].nunique()) >= 1
                for g in groups
            )
        ]
        if len(shared_levels) < 2:
            row["n_levels"] = int(len(shared_levels))
            row["test_status"] = "not_estimable_insufficient_shared_levels"
            return _ret_omni(row)

        work_shared = work.loc[work["analysis_label"].isin(shared_levels)].copy()
        # Exclude 1-level animals (which have 0 df for within-animal change and would create fake 0.0 self-centered rows!)
        levels_per_animal = work_shared.groupby("inference_unit_id")["analysis_label"].nunique()
        multi_level_animals = set(levels_per_animal[levels_per_animal >= 2].index.astype(str))
        work_multi = work_shared.loc[work_shared["inference_unit_id"].astype(str).isin(multi_level_animals)].copy()

        # Retain only levels jointly observed in ALL groups among >=2-level animals
        estimable_levels = [
            lv
            for lv in shared_levels
            if all(
                int(work_multi.loc[(work_multi["group"] == g) & (work_multi["analysis_label"] == lv), "inference_unit_id"].nunique()) >= 1
                for g in groups
            )
        ]
        if len(estimable_levels) < 2:
            row["n_levels"] = int(len(estimable_levels))
            row["n_animals"] = int(work_multi["inference_unit_id"].nunique())
            row["test_status"] = "not_estimable_insufficient_shared_levels"
            return _ret_omni(row)

        # Enforce per-group & total biological replicate power on levels supported across every group
        powered_levels = [
            lv
            for lv in estimable_levels
            if all(
                int(work_multi.loc[(work_multi["group"] == g) & (work_multi["analysis_label"] == lv), "inference_unit_id"].nunique()) >= min_per_group
                for g in groups
            )
        ]
        if len(powered_levels) < 2:
            row["n_levels"] = int(len(estimable_levels))
            row["n_animals"] = int(work_multi["inference_unit_id"].nunique())
            row["primary_test"] = "animal_permutation_interaction"
            row["test_status"] = f"descriptive_underpowered_per_group<{min_per_group}"
            return _ret_omni(row)

        work_valid = work_multi.loc[work_multi["analysis_label"].isin(powered_levels)].copy()
        lv_cnt_valid = work_valid.groupby("inference_unit_id")["analysis_label"].nunique()
        valid_animal_ids = set(lv_cnt_valid[lv_cnt_valid >= 2].index.astype(str))
        work_valid = work_valid.loc[work_valid["inference_unit_id"].astype(str).isin(valid_animal_ids)].copy()

        n_valid_animals = int(work_valid["inference_unit_id"].nunique())
        per_grp_n = {
            g: int(work_valid.loc[work_valid["group"] == g, "inference_unit_id"].nunique())
            for g in groups
        }
        per_cell_ok = all(
            int(work_valid.loc[(work_valid["group"] == g) & (work_valid["analysis_label"] == lv), "inference_unit_id"].nunique()) >= min_per_group
            for g in groups
            for lv in powered_levels
        )
        row["n_animals"] = n_valid_animals
        row["n_levels"] = int(len(powered_levels))
        if n_valid_animals < self.minimum_n_for_test or min(per_grp_n.values(), default=0) < min_per_group or not per_cell_ok:
            row["primary_test"] = "animal_permutation_interaction"
            row["test_status"] = (
                f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                if n_valid_animals < self.minimum_n_for_test
                else f"descriptive_underpowered_per_group<{min_per_group}"
            )
            return _ret_omni(row)

        piv_raw = work_valid.pivot_table(
            index="inference_unit_id", columns="analysis_label", values=value_column, aggfunc="mean"
        ).reindex(columns=powered_levels)
        animal_grp_series_raw = (
            work_valid.drop_duplicates("inference_unit_id")
            .set_index("inference_unit_id")["group"]
            .reindex(piv_raw.index)
        )
        g_codes_raw = np.asarray([groups.index(str(g)) for g in animal_grp_series_raw], dtype=int)
        raw_mat = piv_raw.to_numpy(float)
        is_complete_panel = bool(np.all(np.isfinite(raw_mat)))

        # Build within-animal contrasts D_{i,(a,b)} = y_{i,b} - y_{i,a} on the EXACT SAME pair of levels (a, b)
        # so animal-specific missingness of other levels NEVER shifts per-animal centering means!
        # On complete panels, R^2 over all M*(M-1)/2 pairwise contrasts is algebraically identical to row-centered R^2.
        all_pair_cols: list[np.ndarray] = []
        pair_cols: list[np.ndarray] = []
        for a_idx in range(len(powered_levels)):
            for b_idx in range(a_idx + 1, len(powered_levels)):
                raw_d_ab = raw_mat[:, b_idx] - raw_mat[:, a_idx]
                op_mag_ind = np.abs(raw_mat[:, b_idx]) + np.abs(raw_mat[:, a_idx])
                d_ab = np.where(
                    np.isfinite(raw_d_ab) & (np.abs(raw_d_ab) <= 1.0e-12 * op_mag_ind),
                    0.0,
                    raw_d_ab,
                )
                if np.any(np.isfinite(d_ab)):
                    all_pair_cols.append(d_ab)
                if all(
                    int(np.count_nonzero(np.isfinite(d_ab[g_codes_raw == gi]))) >= min_per_group
                    for gi in range(n_groups)
                ):
                    pair_cols.append(d_ab)
        if not pair_cols:
            row["n_animals"] = (
                int(np.count_nonzero(np.any(np.isfinite(np.column_stack(all_pair_cols)), axis=1)))
                if all_pair_cols
                else 0
            )
            row["primary_test"] = "animal_permutation_interaction"
            row["test_status"] = f"descriptive_underpowered_per_group<{min_per_group}"
            return _ret_omni(row)

        d_full = np.column_stack(pair_cols)
        has_pair_mask = np.any(np.isfinite(d_full), axis=1)
        d_mat = d_full[has_pair_mask]
        g_codes = g_codes_raw[has_pair_mask]
        n_eff_animals = int(len(g_codes))
        row["n_animals"] = n_eff_animals
        if n_eff_animals < self.minimum_n_for_test or any(
            int(np.sum(g_codes == gi)) < min_per_group for gi in range(n_groups)
        ):
            row["primary_test"] = "animal_permutation_interaction"
            row["test_status"] = (
                f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                if n_eff_animals < self.minimum_n_for_test
                else f"descriptive_underpowered_per_group<{min_per_group}"
            )
            return _ret_omni(row)

        v_mask = np.isfinite(d_mat)
        v_float = v_mask.astype(float)
        col_counts = np.sum(v_float, axis=0)
        grand_c = np.sum(np.where(v_mask, d_mat, 0.0), axis=0) / col_counts
        d_tilde = np.where(v_mask, d_mat - grand_c[None, :], 0.0)
        ss_total = float(np.sum(d_tilde ** 2))
        finite_raw = raw_mat[np.isfinite(raw_mat)]
        val_scale = float(np.max(np.abs(finite_raw))) if finite_raw.size > 0 else 0.0
        ss_floor = float(max(d_mat.size, 1)) * ((1.0e-11 * val_scale) ** 2)

        def _interaction_stat(grp_idx: np.ndarray, k_groups: int) -> float:
            # Dimensionless R^2 = SS_inter / SS_total in [0, 1] over exact same-pair within-animal contrasts,
            # weighted per pair by true observed count n_{g,c} so partial missingness never induces fake interaction!
            if ss_total <= ss_floor or not np.isfinite(ss_total):
                return 0.0
            ss_inter = 0.0
            for gi in range(k_groups):
                sel = grp_idx == gi
                if not np.any(sel):
                    continue
                n_gc = np.sum(v_float[sel], axis=0)
                s_gc = np.sum(d_tilde[sel], axis=0)
                pos = n_gc > 0.0
                if np.any(pos):
                    ss_inter += float(np.sum((s_gc[pos] ** 2) / n_gc[pos]))
            return float(min(1.0, max(0.0, ss_inter / ss_total)))

        obs = _interaction_stat(g_codes, n_groups)
        ss_within_contrasts = max(0.0, ss_total * (1.0 - obs))

        # Check full within-group rank across all (M - 1) basis contrasts BEFORE trusting asymptotic GEE Wald tests.
        # If any linear combination of level changes has zero within-group variance, GEE's pseudo-inverse Wald test
        # drops that direction (yielding p ~ 1 even on huge deterministic differences), whereas permutation is exact!
        full_within_contrast_rank = False
        if is_complete_panel and len(powered_levels) >= 2:
            basis_c = raw_mat[:, 1:] - raw_mat[:, [0]]
            basis_resid = basis_c.copy()
            for gi in range(n_groups):
                sel_g = g_codes_raw == gi
                if np.any(sel_g):
                    basis_resid[sel_g] -= np.mean(basis_resid[sel_g], axis=0, keepdims=True)
            sw_mat = basis_resid.T @ basis_resid
            sw_mat = 0.5 * (sw_mat + sw_mat.T)
            sw_eigs = np.linalg.eigvalsh(sw_mat) if sw_mat.size > 0 else np.empty(0, dtype=float)
            basis_floor = float(max(basis_c.size, 1)) * ((1.0e-11 * val_scale) ** 2)
            full_within_contrast_rank = bool(
                sw_eigs.size == (len(powered_levels) - 1)
                and np.all(np.isfinite(sw_eigs))
                and float(np.max(sw_eigs)) > basis_floor
                and float(np.min(sw_eigs)) > max(basis_floor, 1.0e-10 * float(np.max(sw_eigs)))
            )

        # Only use marginal GEE when the animal x level panel is complete AND both the data-space within-group
        # contrast scatter AND the GEE sandwich constraint covariance matrix have full rank `expected_inter_df`.
        if is_complete_panel and n_eff_animals >= 10 and ss_within_contrasts > ss_floor and full_within_contrast_rank:
            try:
                import statsmodels.formula.api as smf
                from statsmodels.genmod.cov_struct import Exchangeable
                from statsmodels.genmod.families import Gaussian

                spec = smf.gee(
                    f"Q('{value_column}') ~ C(group) * C(analysis_label)",
                    groups="inference_unit_id",
                    data=work_valid,
                    family=Gaussian(),
                    cov_struct=Exchangeable(),
                )
                cov_t = "bias_reduced" if n_eff_animals < 30 else "robust"
                fit = spec.fit(cov_type=cov_t)
                if not bool(getattr(fit, "converged", True)):
                    raise RuntimeError("GEE did not converge; falling back to animal permutation.")
                names = list(fit.params.index)
                inter_idx = [i for i, nm in enumerate(names) if ":" in nm]
                expected_inter_df = (n_groups - 1) * (len(powered_levels) - 1)
                if len(inter_idx) == expected_inter_df and expected_inter_df >= 1:
                    r_mat = np.zeros((len(inter_idx), len(names)))
                    for ri, ci in enumerate(inter_idx):
                        r_mat[ri, ci] = 1.0
                    cov_p = np.asarray(fit.cov_params(), dtype=float)
                    c_cov = r_mat @ cov_p @ r_mat.T
                    c_cov = 0.5 * (c_cov + c_cov.T)
                    if np.all(np.isfinite(c_cov)) and c_cov.shape == (expected_inter_df, expected_inter_df):
                        c_eigs = np.linalg.eigvalsh(c_cov)
                        c_max = float(np.max(c_eigs)) if c_eigs.size else 0.0
                        c_tol = max(
                            1.0e-10 * max(c_max, 0.0),
                            ((1.0e-11 * val_scale) ** 2) / max(n_eff_animals, 1),
                        )
                        c_full_rank = bool(
                            c_eigs.size == expected_inter_df
                            and np.all(np.isfinite(c_eigs))
                            and c_max > c_tol
                            and float(np.min(c_eigs)) > c_tol
                            and int(np.linalg.matrix_rank(c_cov, tol=c_tol)) == expected_inter_df
                        )
                        if c_full_rank:
                            with warnings.catch_warnings(record=True) as w_rec:
                                warnings.simplefilter("always")
                                try:
                                    wt = fit.wald_test(r_mat, scalar=True, use_f=False)
                                except TypeError:
                                    wt = fit.wald_test(r_mat, scalar=True)
                            rank_warn = any("rank" in str(w.message).lower() for w in w_rec)
                            df_c = getattr(wt, "df_constraints", expected_inter_df)
                            stat_v = float(np.asarray(wt.statistic).squeeze())
                            # Hotelling finite-cluster F reference distribution across ALL finite cluster counts:
                            # Within-subject covariance dimension is p_within = M - 1 (equals q_df when G == 2),
                            # and Wald chi2 W is rescaled by (df_denom / (df_cluster * q_df)) ~ F(q_df, df_denom).
                            q_df = int(expected_inter_df)
                            p_within = int(len(powered_levels) - 1)
                            df_cluster = int(n_eff_animals - n_groups)
                            df_denom = int(df_cluster - p_within + 1)
                            if df_cluster < 1 or df_denom < 4 or q_df >= df_cluster:
                                raise RuntimeError(
                                    f"Insufficient residual cluster df ({df_denom}) for {q_df}-df multivariate GEE F-test; "
                                    "falling back to animal permutation."
                                )
                            f_stat = max(0.0, stat_v) * float(df_denom) / float(df_cluster * q_df)
                            p_v = float(stats.f.sf(f_stat, q_df, df_denom))
                            stat_out = f_stat
                            test_label = (
                                "animal_clustered_GEE_bias_reduced_F"
                                if cov_t == "bias_reduced"
                                else "animal_clustered_GEE_robust_F"
                            )
                            if (
                                not rank_warn
                                and int(df_c) == expected_inter_df
                                and np.isfinite(stat_out)
                                and stat_out >= 0
                                and np.isfinite(p_v)
                            ):
                                row.update(
                                    primary_test=test_label,
                                    statistic=stat_out,
                                    p_value=p_v,
                                    df_num=q_df,
                                    df_denom=df_denom,
                                    test_status="tested",
                                )
                                return _ret_omni(row)
            except Exception:
                pass

        # True exact enumeration for independent groups whenever total multinomial assignments <= exact_max_perms
        g_counts = [int(np.sum(g_codes == gi)) for gi in range(n_groups)]
        total_c = math.factorial(len(g_codes)) // math.prod(math.factorial(c) for c in g_counts)
        if total_c <= exact_max_perms:
            ge = 0
            if n_groups == 2:
                n_g0 = g_counts[0]
                for comb in combinations(range(len(g_codes)), n_g0):
                    perm_codes = np.ones(len(g_codes), dtype=int)
                    perm_codes[list(comb)] = 0
                    if _interaction_stat(perm_codes, 2) >= obs - 1e-12:
                        ge += 1
            else:
                for perm_codes in _iter_multinomial_group_codes(g_counts):
                    if _interaction_stat(perm_codes, n_groups) >= obs - 1e-12:
                        ge += 1
            row.update(
                primary_test="exact_animal_permutation_interaction",
                statistic=obs,
                p_value=float(ge / total_c),
                n_permutations_evaluated=int(total_c),
                test_status="tested",
            )
        else:
            rng = np.random.default_rng(self.random_seed)
            ge = 0
            for _ in range(int(n_permutations)):
                if _interaction_stat(rng.permutation(g_codes), n_groups) >= obs - 1e-12:
                    ge += 1
            row.update(
                primary_test="monte_carlo_animal_permutation_interaction",
                statistic=obs,
                p_value=float((1 + ge) / (int(n_permutations) + 1)),
                n_permutations_evaluated=int(n_permutations),
                test_status="tested",
            )
        return _ret_omni(row)
