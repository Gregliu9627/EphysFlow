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
        feat_groups = (
            ("trough_to_peak_ms_upsampled",),
            ("negative_half_width_ms_upsampled", "half_width_ms_upsampled"),
            ("peak_to_trough_ratio_upsampled", "peak_to_trough_ratio"),
        )
        feat_cols: list[str] = []
        for aliases in feat_groups:
            for cand in aliases:
                if cand in df.columns:
                    feat_cols.append(cand)
                    break
        if not feat_cols or "unit_key" not in df.columns:
            raise ValueError("units_df must contain 'unit_key' and upsampled waveform morphology columns")

        def _safe_bool_mask(series: pd.Series) -> pd.Series:
            def _parse_b(v: Any) -> bool:
                if v is None or pd.isna(v):
                    return False
                if isinstance(v, (bool, np.bool_)):
                    return bool(v)
                if isinstance(v, (int, float, np.integer, np.floating)):
                    return bool(np.isfinite(float(v)) and float(v) != 0.0)
                s = str(v).strip().lower()
                if s in {"true", "1", "yes", "y", "t"}:
                    return True
                if s in {"false", "0", "no", "n", "f", "", "nan", "none", "null"}:
                    return False
                return False
            return series.map(_parse_b).astype(bool)

        valid_mask = pd.Series(True, index=df.index)
        if "waveform_metric_valid" in df.columns:
            valid_mask &= _safe_bool_mask(df["waveform_metric_valid"])
        for c in feat_cols:
            vals_c = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
            valid_mask &= pd.Series(np.isfinite(vals_c), index=df.index)

        return self._fit_strata(df, feat_cols, valid_mask, recordings_df, "waveform", "W")

    def fit_feature_strata(
        self, units_df: pd.DataFrame, features: list[str], *, family: str, recordings_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        """Apply the same anonymous null and stability checks to a prespecified non-waveform feature set."""
        if family not in {"activity", "response"} or not features or set(features) & {
            "animal_id", "group", "recording_id", "unit_key", "unit_id", "condition"
        }:
            raise ValueError("Expected continuous activity or response features, without metadata")
        df = units_df.copy()
        df[features] = df[features].apply(pd.to_numeric, errors="coerce")
        valid = pd.Series(np.isfinite(df[features].to_numpy(float)).all(axis=1), index=df.index)
        return self._fit_strata(df, features, valid, recordings_df, family, family[0].upper())

    def _fit_strata(self, df, feat_cols, valid_mask, recordings_df, family, prefix):
        cluster = family + "_cluster"
        posterior = cluster + "_posterior"
        continuum = f"single_{family}_continuum"
        invalid = family + "_invalid"
        ambiguous = family + "_ambiguous"
        # Sort valid units deterministically by unit_key so clustering & RNG subsampling are
        # 100% invariant to input DataFrame row order.
        valid_df = df.loc[valid_mask].copy()
        valid_df["unit_key"] = valid_df["unit_key"].astype(str)
        valid_df = valid_df.sort_values("unit_key", kind="mergesort").reset_index(drop=True)
        n_valid = len(valid_df)
        diag_rows: list[dict[str, Any]] = []

        # Resolve per-unit animal_id (strictly group-blind) for multi-animal occupancy (>=2 animals)
        # and Leave-One-Animal-Out ARI stability (>=3 animals). Never drop `animal_arr` when only 1
        # animal contributed valid units inside a multi-animal cohort (`n_cohort_animals >= 2`),
        # so single-animal domination fails `multi_animal_ok` and retains K=1!
        r2a: dict[str, str] = {}
        n_rec_animals = 0
        if (
            recordings_df is not None
            and not recordings_df.empty
            and {"recording_id", "animal_id"} <= set(recordings_df.columns)
        ):
            r_ids_s = recordings_df["recording_id"].fillna("").astype(str).str.strip()
            a_ids_s = recordings_df["animal_id"].fillna("").astype(str).str.strip()
            r2a = {rk: ak for rk, ak in zip(r_ids_s, a_ids_s) if rk and ak}
            n_rec_animals = len({ak for ak in a_ids_s.tolist() if ak})

        animal_arr: np.ndarray | None = None
        if n_valid > 0:
            if "animal_id" in valid_df.columns:
                cand_a = valid_df["animal_id"].fillna("").astype(str).str.strip().to_numpy(dtype=object)
            else:
                cand_a = np.full(n_valid, "", dtype=object)
            if r2a and "recording_id" in valid_df.columns:
                blank_m = np.asarray([str(x) == "" for x in cand_a], dtype=bool)
                if np.any(blank_m):
                    mapped_a = valid_df["recording_id"].fillna("").astype(str).str.strip().map(r2a).fillna("").to_numpy(dtype=object)
                    cand_a = np.where(blank_m, mapped_a, cand_a)
            cand_a_str = np.asarray([str(x) for x in cand_a], dtype=object)
            if np.all(cand_a_str != ""):
                animal_arr = cand_a_str
        n_cohort_animals = max(
            n_rec_animals,
            int(len(np.unique(animal_arr))) if animal_arr is not None else 0,
        )

        if n_valid < 2 * self.min_cluster_size:
            out = df.copy()
            out[cluster] = np.where(valid_mask, continuum, invalid)
            out[posterior] = np.where(valid_mask, 1.0, np.nan)
            meta = {
                "best_k": 1,
                "selection_reason": "insufficient_valid_units_for_k>1",
                "n_valid": n_valid,
                "features_used": list(feat_cols),
            }
            return out, pd.DataFrame(diag_rows), meta

        X_raw = valid_df[feat_cols].to_numpy(float)
        X = StandardScaler().fit_transform(X_raw)
        gmm1 = GaussianMixture(n_components=1, covariance_type="full", random_state=self.random_seed, n_init=3).fit(X)
        bic1 = float(gmm1.bic(X))
        rng = np.random.default_rng(self.random_seed)

        best_k = 1
        best_labels = np.zeros(n_valid, dtype=int)
        best_post = np.ones(n_valid, dtype=float)
        best_score = -np.inf
        best_bic_imp = -np.inf
        best_reason = "k1_null_retained"

        max_k = min(self.k_max, n_valid // self.min_cluster_size)
        for k in range(2, max_k + 1):
            gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=self.random_seed, n_init=5).fit(X)
            labels = gmm.predict(X)
            post = np.max(gmm.predict_proba(X), axis=1)
            bic_imp = bic1 - float(gmm.bic(X))
            counts = np.bincount(labels, minlength=k)
            min_sz = int(counts.min())
            conf_mask = np.isfinite(post) & (post >= self.min_posterior)
            conf_counts = np.bincount(labels[conf_mask], minlength=k) if np.any(conf_mask) else np.zeros(k, dtype=int)
            min_conf_sz = int(conf_counts.min())
            sil = float(silhouette_score(X, labels)) if len(np.unique(labels)) >= 2 else -1.0

            # Cross-method agreement with Ward hierarchical clustering
            ward_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
            method_ari = float(adjusted_rand_score(labels, ward_labels))

            # 80% subsample stability ARI (fit StandardScaler inside each subsample to prevent scaling leakage)
            sub_aris: list[float] = []
            sub_n = max(k + 1, int(round(0.8 * n_valid)))
            for s_idx in range(self.n_subsamples):
                pick = rng.choice(n_valid, size=sub_n, replace=False)
                X_sub = StandardScaler().fit_transform(X_raw[pick])
                g_sub = GaussianMixture(
                    n_components=k, covariance_type="full", random_state=self.random_seed + s_idx + 1, n_init=2
                ).fit(X_sub)
                sub_aris.append(float(adjusted_rand_score(labels[pick], g_sub.predict(X_sub))))
            stab_ari = float(np.median(sub_aris)) if sub_aris else 0.0

            # Leave-One-Animal-Out ARI stability: use WORST-CASE (min) held-out animal fold (>=3 animals)
            # AND multi-animal occupancy (>=2 animals) so a single outlier/batch animal can NEVER
            # manufacture a fake cohort cluster!
            loao_ari = float("nan")
            loao_pass = True
            multi_animal_ok = True
            if animal_arr is not None:
                n_uniq_anim = int(len(np.unique(animal_arr)))
                min_anim_per_cl = 2 if n_cohort_animals >= 2 else 1
                multi_animal_ok = all(
                    int(len(np.unique(animal_arr[(labels == cl_i) & conf_mask]))) >= min_anim_per_cl
                    for cl_i in range(k)
                )
                loao_aris: list[float] = []
                if n_uniq_anim >= 3:
                    for a_out in sorted(np.unique(animal_arr).tolist()):
                        keep_m = animal_arr != a_out
                        n_keep = int(np.count_nonzero(keep_m))
                        # Never silently skip a dominant animal's held-out fold! If removing one animal leaves
                        # too few units or collapses any cluster to <2 units, k clusters are not reproducible without it.
                        rem_counts = np.bincount(labels[keep_m], minlength=k) if n_keep > 0 else np.zeros(k, dtype=int)
                        if n_keep < max(k + 1, 2 * k) or int(rem_counts.min()) < 2:
                            loao_aris.append(0.0)
                            continue
                        try:
                            X_loao = StandardScaler().fit_transform(X_raw[keep_m])
                            g_loao = GaussianMixture(
                                n_components=k, covariance_type="full", random_state=self.random_seed, n_init=3
                            ).fit(X_loao)
                            loao_aris.append(float(adjusted_rand_score(labels[keep_m], g_loao.predict(X_loao))))
                        except Exception:
                            loao_aris.append(0.0)
                if loao_aris:
                    loao_ari = float(np.min(loao_aris))
                    loao_pass = bool(loao_ari >= self.min_loao_ari) and multi_animal_ok
                else:
                    loao_pass = multi_animal_ok

            passes = (
                min_sz >= self.min_cluster_size
                and min_conf_sz >= self.min_cluster_size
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
                    "min_confident_cluster_size": min_conf_sz,
                    "bic_improvement_over_k1": bic_imp,
                    "silhouette": sil,
                    "subsample_ari": stab_ari,
                    "leave_one_animal_out_ari": loao_ari,
                    "ward_agreement_ari": method_ari,
                    "multi_animal_ok": bool(multi_animal_ok),
                    "accepted": bool(passes),
                }
            )
            if passes:
                stab_floor = min(stab_ari, method_ari, loao_ari) if math.isfinite(loao_ari) else min(stab_ari, method_ari)
                score = stab_floor + 0.25 * sil
                # Never prefer a strictly worse-BIC higher-K model over an already-accepted lower-K model
                bic_ok = (best_k == 1) or (bic_imp >= best_bic_imp)
                if bic_ok and score > best_score:
                    best_score = score
                    best_bic_imp = bic_imp
                    best_k = k
                    best_labels = labels
                    best_post = post
                    best_reason = (
                        f"accepted_k={k}_gmm_ward_loao_consensus"
                        if math.isfinite(loao_ari)
                        else f"accepted_k={k}_gmm_ward_consensus_no_loao"
                    )

        # Assign width-ordered anonymous W1, W2, ...
        if best_k == 1:
            valid_df[cluster] = continuum
            valid_df[posterior] = 1.0
        else:
            width_col = "trough_to_peak_ms_upsampled" if "trough_to_peak_ms_upsampled" in feat_cols else feat_cols[0]
            medians = {
                lab: float(np.nanmedian(valid_df.loc[best_labels == lab, width_col].to_numpy(float)))
                for lab in np.unique(best_labels)
            }
            ordered = [lab for lab, _ in sorted(medians.items(), key=lambda item: item[1])]
            lmap = {lab: f"{prefix}{i + 1}" for i, lab in enumerate(ordered)}
            cl_names = [
                lmap[int(lab)] if (math.isfinite(float(p)) and float(p) >= self.min_posterior) else ambiguous
                for lab, p in zip(best_labels, best_post)
            ]
            valid_df[cluster] = cl_names
            valid_df[posterior] = best_post

        df["unit_key"] = df["unit_key"].astype(str)
        out = df.merge(
            valid_df[["unit_key", cluster, posterior]],
            on="unit_key",
            how="left",
            validate="one_to_one",
        )
        out[cluster] = out[cluster].fillna(invalid)
        meta = {
            "best_k": int(best_k),
            "selection_reason": best_reason,
            "n_valid": n_valid,
            "features_used": list(feat_cols),
            "interpretation": ("Anonymous extracellular morphology only; not verified molecular or E/I identity." if family == "waveform" else "Exploratory descriptive groups only."),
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
        w = (
            pd.to_numeric(out["trough_to_peak_ms_upsampled"], errors="coerce")
            if "trough_to_peak_ms_upsampled" in out.columns
            else pd.Series(np.nan, index=out.index, dtype=float)
        )
        if "waveform_metric_valid" in out.columns:
            def _pb(v: Any) -> bool:
                if v is None or pd.isna(v):
                    return False
                if isinstance(v, (bool, np.bool_)):
                    return bool(v)
                if isinstance(v, (int, float, np.integer, np.floating)):
                    return bool(np.isfinite(float(v)) and float(v) != 0.0)
                return str(v).strip().lower() in {"true", "1", "yes", "y", "t"}
            vm_s = out["waveform_metric_valid"].map(_pb).astype(bool)
        else:
            vm_s = pd.Series(True, index=out.index)
        valid = vm_s & pd.Series(np.isfinite(w.to_numpy(float)), index=out.index)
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
