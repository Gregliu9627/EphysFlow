"""Primitive 4 (`PhenotypeTaxonomyEngine`): group-blind waveform phenotyping & exploratory RS/FS proxy.

Hard scientific invariants:
1. Experimental group labels NEVER enter feature scaling, fitting, K selection,
   or assignment confidence.
2. K=1 (`single_waveform_continuum`) is an explicit null; K>1 is accepted ONLY
   when GMM beats K=1 by BIC, passes minimum cluster size, silhouette, subsample
   ARI stability, leave-one-animal-out ARI, and independent Ward agreement.
3. Core labels remain anonymous (`W1`, `W2`, ... ordered by trough-to-peak width).
4. Optional putative RS/FS annotation is strictly separate, carries an explicit
   unclassified gap (default 0.40–0.45 ms), and attaches an indirect-evidence disclaimer.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


class PhenotypeTaxonomyEngine:
    """Group-blind extracellular waveform taxonomy with explicit K=1 null gates."""

    def __init__(
        self,
        *,
        k_max: int = 4,
        min_cluster_size: int = 5,
        min_silhouette: float = 0.25,
        min_bic_improvement: float = 10.0,
        min_subsample_ari: float = 0.75,
        min_loao_ari: float = 0.70,
        min_method_agreement_ari: float = 0.70,
        min_posterior: float = 0.80,
        n_subsamples: int = 40,
        random_seed: int = 1729,
    ) -> None:
        self.k_max = int(k_max)
        self.min_cluster_size = int(min_cluster_size)
        self.min_silhouette = float(min_silhouette)
        self.min_bic_improvement = float(min_bic_improvement)
        self.min_subsample_ari = float(min_subsample_ari)
        self.min_loao_ari = float(min_loao_ari)
        self.min_method_agreement_ari = float(min_method_agreement_ari)
        self.min_posterior = float(min_posterior)
        self.n_subsamples = int(n_subsamples)
        self.random_seed = int(random_seed)

    def fit_waveform_strata(
        self,
        units_df: pd.DataFrame,
        *,
        recordings_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        """Fit group-blind anonymous `W1, W2, ...` strata (or honest `single_waveform_continuum`)."""
        df = units_df.copy()
        feat_cols = [
            c
            for c in (
                "trough_to_peak_ms_upsampled",
                "negative_half_width_ms_upsampled",
                "peak_to_trough_ratio_upsampled",
            )
            if c in df.columns
        ]
        if not feat_cols or "unit_key" not in df.columns:
            raise ValueError("units_df must contain 'unit_key' and upsampled waveform morphology columns")

        valid_mask = pd.Series(True, index=df.index)
        if "waveform_metric_valid" in df.columns:
            valid_mask &= df["waveform_metric_valid"].astype(bool)
        for c in feat_cols:
            valid_mask &= pd.to_numeric(df[c], errors="coerce").notna()

        # Sort valid units deterministically by unit_key so clustering & RNG subsampling are
        # 100% invariant to input DataFrame row order.
        valid_df = df.loc[valid_mask].copy()
        valid_df["unit_key"] = valid_df["unit_key"].astype(str)
        valid_df = valid_df.sort_values("unit_key", kind="mergesort").reset_index(drop=True)
        n_valid = len(valid_df)
        diag_rows: list[dict[str, Any]] = []

        # Resolve per-unit animal_id (strictly group-blind) for Leave-One-Animal-Out ARI stability
        animal_arr: np.ndarray | None = None
        if "animal_id" in valid_df.columns:
            cand_a = valid_df["animal_id"].fillna("").astype(str).str.strip().to_numpy()
            if np.all(cand_a != "") and len(np.unique(cand_a)) >= 3:
                animal_arr = cand_a
        elif (
            recordings_df is not None
            and not recordings_df.empty
            and {"recording_id", "animal_id"} <= set(recordings_df.columns)
            and "recording_id" in valid_df.columns
        ):
            r2a = dict(
                zip(
                    recordings_df["recording_id"].astype(str).str.strip(),
                    recordings_df["animal_id"].astype(str).str.strip(),
                )
            )
            cand_a = valid_df["recording_id"].astype(str).str.strip().map(r2a).fillna("").to_numpy()
            if np.all(cand_a != "") and len(np.unique(cand_a)) >= 3:
                animal_arr = cand_a

        if n_valid < 2 * self.min_cluster_size:
            out = df.copy()
            out["waveform_cluster"] = np.where(valid_mask, "single_waveform_continuum", "waveform_invalid")
            out["waveform_cluster_posterior"] = np.where(valid_mask, 1.0, np.nan)
            meta = {"best_k": 1, "selection_reason": "insufficient_valid_units_for_k>1", "n_valid": n_valid}
            return out, pd.DataFrame(diag_rows), meta

        X = StandardScaler().fit_transform(valid_df[feat_cols].to_numpy(float))
        gmm1 = GaussianMixture(n_components=1, covariance_type="full", random_state=self.random_seed, n_init=3).fit(X)
        bic1 = float(gmm1.bic(X))
        rng = np.random.default_rng(self.random_seed)

        best_k = 1
        best_labels = np.zeros(n_valid, dtype=int)
        best_post = np.ones(n_valid, dtype=float)
        best_score = -np.inf
        best_reason = "k1_null_retained"

        max_k = min(self.k_max, n_valid // self.min_cluster_size)
        for k in range(2, max_k + 1):
            gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=self.random_seed, n_init=5).fit(X)
            labels = gmm.predict(X)
            post = np.max(gmm.predict_proba(X), axis=1)
            bic_imp = bic1 - float(gmm.bic(X))
            counts = np.bincount(labels, minlength=k)
            min_sz = int(counts.min())
            sil = float(silhouette_score(X, labels)) if len(np.unique(labels)) >= 2 else -1.0

            # Cross-method agreement with Ward hierarchical clustering
            ward_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
            method_ari = float(adjusted_rand_score(labels, ward_labels))

            # 80% subsample stability ARI
            sub_aris: list[float] = []
            sub_n = max(k + 1, int(round(0.8 * n_valid)))
            for s_idx in range(self.n_subsamples):
                pick = rng.choice(n_valid, size=sub_n, replace=False)
                g_sub = GaussianMixture(
                    n_components=k, covariance_type="full", random_state=self.random_seed + s_idx + 1, n_init=2
                ).fit(X[pick])
                sub_aris.append(float(adjusted_rand_score(labels[pick], g_sub.predict(X[pick]))))
            stab_ari = float(np.median(sub_aris)) if sub_aris else 0.0

            # Leave-One-Animal-Out ARI stability (prevents a single outlier animal from creating a cohort cluster)
            loao_ari = float("nan")
            loao_pass = True
            if animal_arr is not None:
                loao_aris: list[float] = []
                for a_out in sorted(np.unique(animal_arr).tolist()):
                    keep_m = animal_arr != a_out
                    if int(np.count_nonzero(keep_m)) < max(k + 1, 2 * self.min_cluster_size):
                        continue
                    g_loao = GaussianMixture(
                        n_components=k, covariance_type="full", random_state=self.random_seed, n_init=3
                    ).fit(X[keep_m])
                    loao_aris.append(float(adjusted_rand_score(labels[keep_m], g_loao.predict(X[keep_m]))))
                if loao_aris:
                    loao_ari = float(np.median(loao_aris))
                    loao_pass = bool(loao_ari >= self.min_loao_ari)

            passes = (
                min_sz >= self.min_cluster_size
                and bic_imp >= self.min_bic_improvement
                and sil >= self.min_silhouette
                and stab_ari >= self.min_subsample_ari
                and method_ari >= self.min_method_agreement_ari
                and loao_pass
            )
            diag_rows.append(
                {
                    "k": k,
                    "min_cluster_size": min_sz,
                    "bic_improvement_over_k1": bic_imp,
                    "silhouette": sil,
                    "subsample_ari": stab_ari,
                    "leave_one_animal_out_ari": loao_ari,
                    "ward_agreement_ari": method_ari,
                    "accepted": bool(passes),
                }
            )
            if passes:
                stab_floor = min(stab_ari, method_ari, loao_ari) if math.isfinite(loao_ari) else min(stab_ari, method_ari)
                score = stab_floor + 0.25 * sil
                if score > best_score:
                    best_score = score
                    best_k = k
                    best_labels = labels
                    best_post = post
                    best_reason = f"accepted_k={k}_gmm_ward_loao_consensus"

        # Assign width-ordered anonymous W1, W2, ...
        if best_k == 1:
            valid_df["waveform_cluster"] = "single_waveform_continuum"
            valid_df["waveform_cluster_posterior"] = 1.0
        else:
            width_col = "trough_to_peak_ms_upsampled"
            medians = {
                lab: float(np.nanmedian(valid_df.loc[best_labels == lab, width_col].to_numpy(float)))
                for lab in np.unique(best_labels)
            }
            ordered = [lab for lab, _ in sorted(medians.items(), key=lambda item: item[1])]
            lmap = {lab: f"W{i + 1}" for i, lab in enumerate(ordered)}
            cl_names = [
                lmap[int(lab)] if (math.isfinite(float(p)) and float(p) >= self.min_posterior) else "waveform_ambiguous"
                for lab, p in zip(best_labels, best_post)
            ]
            valid_df["waveform_cluster"] = cl_names
            valid_df["waveform_cluster_posterior"] = best_post

        df["unit_key"] = df["unit_key"].astype(str)
        out = df.merge(
            valid_df[["unit_key", "waveform_cluster", "waveform_cluster_posterior"]],
            on="unit_key",
            how="left",
            validate="one_to_one",
        )
        out["waveform_cluster"] = out["waveform_cluster"].fillna("waveform_invalid")
        meta = {
            "best_k": int(best_k),
            "selection_reason": best_reason,
            "n_valid": n_valid,
            "interpretation": "Anonymous extracellular morphology only; not verified molecular or E/I identity.",
        }
        return out, pd.DataFrame(diag_rows), meta

    @staticmethod
    def annotate_exploratory_rs_fs(
        units_df: pd.DataFrame,
        *,
        narrow_max_ms: float = 0.40,
        broad_min_ms: float = 0.45,
    ) -> pd.DataFrame:
        """Exploratory literature width-proxy RS/FS annotation with unclassified gap & disclaimer."""
        out = units_df.copy()
        w = pd.to_numeric(out.get("trough_to_peak_ms_upsampled"), errors="coerce")
        valid = out.get("waveform_metric_valid", pd.Series(True, index=out.index)).astype(bool) & w.notna()
        out["putative_rs_fs_exploratory"] = np.select(
            [~valid, w <= float(narrow_max_ms), w >= float(broad_min_ms)],
            ["waveform_invalid", "putative_narrow_FS_proxy", "putative_broad_RS_proxy"],
            default="unclassified_gap",
        )
        out["putative_rs_fs_disclaimer"] = (
            f"Indirect exploratory width proxy (<= {narrow_max_ms} ms vs >= {broad_min_ms} ms); "
            "depends on region/filter/temperature and does NOT verify intrinsic firing or E/I identity."
        )
        return out
