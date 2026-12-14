"""Primitive 1 (`ExposureClock`): domain-, mask-, and seam-guard-aware exposure accounting.

Hard scientific invariants:
1. Every rate denominator uses the EXACT observable `valid_duration_s` inside
   the unit/channel's clean analysis spans (subtracting domain masks AND sorting
   boundary exclusion guards).
2. Unobservable windows (`valid_duration_s <= 0`) emit `NaN`, NEVER a fake `0.0 Hz`.
3. Every `entity x window` Cartesian cell is emitted explicitly, retaining `0.0 Hz`
   for silent curated units so population rates are never biased upward.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..intervals import (
    domain_masks_for_recording,
    intersect_intervals,
    mask_times_to_intervals,
    merge_intervals,
    subtract_intervals,
    total_interval_duration,
)


def validate_min_valid_fraction(min_valid_fraction: Any) -> float:
    """Enforce that `min_valid_fraction` is a finite numeric fraction in `[0.0, 1.0]`."""
    if isinstance(min_valid_fraction, bool):
        raise ValueError(f"min_valid_fraction must be a finite number in [0.0, 1.0]; got {min_valid_fraction!r}.")
    try:
        mvf = float(min_valid_fraction)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"min_valid_fraction must be a finite number in [0.0, 1.0]; got {min_valid_fraction!r}.") from exc
    if not np.isfinite(mvf) or mvf < 0.0 or mvf > 1.0:
        raise ValueError(f"min_valid_fraction must be a finite number in [0.0, 1.0]; got {min_valid_fraction!r}.")
    return mvf


def has_sufficient_valid_duration(
    valid_duration_s: float,
    nominal_duration_s: float,
    min_valid_fraction: float = 0.5,
) -> bool:
    """Shared boundary-safe exposure gate across core primitives, playbooks, and validator.

    Prevents IEEE-754 subtraction drift at exact boundary fractions (e.g. 60 ms out of 120 ms
    computing 0.49999999999998934) from creating analysis-vs-validator divergence, while still
    rejecting genuinely underexposed windows.
    """
    val = float(valid_duration_s)
    nom = float(nominal_duration_s)
    mvf = validate_min_valid_fraction(min_valid_fraction)
    if not (np.isfinite(val) and np.isfinite(nom)):
        return False
    if val <= 0.0 or nom <= 0.0:
        return False
    if mvf <= 0.0:
        return True
    req = nom * mvf
    tol = max(1.0e-12 * max(val, req), min(1.0e-9, 1.0e-5 * req))
    return bool((val + tol) >= req)


def _gap_safe_isi_metrics(
    spikes_by_span: Sequence[np.ndarray],
    *,
    burst_isi_s: float = 0.015,
    min_spikes: int = 5,
) -> dict[str, float]:
    isis_list: list[np.ndarray] = []
    n_bursts = 0
    for seg in spikes_by_span:
        if seg.size >= 2:
            d = np.diff(seg)
            isis_list.append(d)
            short = d <= float(burst_isi_s)
            n_bursts += int(np.count_nonzero(short & ~np.r_[False, short[:-1]]))
    isis = np.concatenate(isis_list) if isis_list else np.empty(0, dtype=float)
    if isis.size < max(1, int(min_spikes) - 1):
        return {
            "isi_median_s": np.nan,
            "isi_cv": np.nan,
            "isi_cv2": np.nan,
            "isi_lv": np.nan,
            "burst_isi_fraction": np.nan,
            "n_bursts": int(n_bursts),
        }
    mean_isi = float(np.mean(isis))
    cv = float(np.std(isis, ddof=1) / mean_isi) if (isis.size >= 2 and mean_isi > 0) else np.nan
    # Gap-safe CV2 and LV computed strictly from adjacent ISI pairs within the same span
    cv2_vals: list[np.ndarray] = []
    lv_vals: list[np.ndarray] = []
    for d in isis_list:
        if d.size >= 2:
            a, b = d[:-1], d[1:]
            denom = a + b
            ok = denom > 0
            if np.any(ok):
                cv2_vals.append(2.0 * np.abs(b[ok] - a[ok]) / denom[ok])
                lv_vals.append(3.0 * ((a[ok] - b[ok]) / denom[ok]) ** 2)
    cv2 = float(np.mean(np.concatenate(cv2_vals))) if cv2_vals else np.nan
    lv = float(np.mean(np.concatenate(lv_vals))) if lv_vals else np.nan
    return {
        "isi_median_s": float(np.median(isis)),
        "isi_cv": cv,
        "isi_cv2": cv2,
        "isi_lv": lv,
        "burst_isi_fraction": float(np.mean(isis <= float(burst_isi_s))),
        "n_bursts": int(n_bursts),
    }


class ExposureClock:
    """Authoritative mask- and seam-guard-aware clock for one recording."""

    def __init__(
        self,
        recording_id: str,
        total_duration_s: float,
        *,
        bad_intervals: pd.DataFrame | None = None,
        domain: str = "WBC",
        channel_ids: Sequence[str] | None = None,
        pad_s: float = 0.0,
        analysis_spans_by_mask_key: Mapping[str, Sequence[tuple[float, float]]] | None = None,
        active_start_s: float = 0.0,
        active_stop_s: float | None = None,
        lfp_rereference_mode: str = "none",
        lfp_channel_ids: Sequence[str] | None = None,
        geometry_df: pd.DataFrame | None = None,
        mask_domain: str | None = None,
        regions_df: pd.DataFrame | None = None,
        lfp_source_domain: str = "WBC",
        allow_cross_region_reference: bool = False,
    ) -> None:
        if not np.isfinite(total_duration_s) or total_duration_s <= 0:
            raise ValueError(f"total_duration_s must be positive and finite; got {total_duration_s!r}")
        self.recording_id = str(recording_id)
        self.total_duration_s = float(total_duration_s)
        self.active_start_s = float(active_start_s)
        self.active_stop_s = float(total_duration_s if active_stop_s is None else active_stop_s)
        self.domain = str(domain).upper()
        self._mask_domain = str(mask_domain or domain).upper()
        self._pad_s = float(pad_s)
        self._bad_intervals = bad_intervals.copy() if bad_intervals is not None else None
        self._lfp_rereference_mode = str(lfp_rereference_mode or "none").strip().lower()
        self._lfp_channel_ids = [str(c) for c in lfp_channel_ids] if lfp_channel_ids is not None else None
        self._geometry_df = geometry_df.copy() if geometry_df is not None else None
        self._regions_df = regions_df.copy() if regions_df is not None else None
        self._lfp_source_domain = str(lfp_source_domain or "WBC").strip().upper()
        self._allow_cross_region_reference = bool(allow_cross_region_reference)
        clip_start = min(0.0, self.active_start_s)
        clip_stop = max(self.total_duration_s, self.active_stop_s)
        self.excluded_intervals = domain_masks_for_recording(
            bad_intervals,
            self.recording_id,
            domain=self._mask_domain,
            channel_ids=channel_ids,
            pad_s=pad_s,
            total_duration_s=clip_stop,
            clip_start_s=clip_start,
        )
        # Stream-wide masks only (blank channel_id): ensures Channel A's local mask
        # never marks Channel B's sliding windows globally non-estimable.
        self.stream_excluded_intervals = domain_masks_for_recording(
            bad_intervals,
            self.recording_id,
            domain=self._mask_domain,
            channel_ids=(),
            pad_s=pad_s,
            total_duration_s=clip_stop,
            clip_start_s=clip_start,
        )
        self.analysis_spans_by_mask_key: dict[str, list[tuple[float, float]]] = {
            str(k): merge_intervals(v)
            for k, v in (analysis_spans_by_mask_key or {}).items()
        }

    @classmethod
    def from_bundle(
        cls,
        bundle: Any,
        recording_id: str,
        *,
        domain: str = "WBC",
        pad_s: float | None = None,
    ) -> "ExposureClock":
        lock_payload = getattr(bundle, "lock_payload", None)
        lock_pad = lock_payload.get("qc_mask_padding_sec") if isinstance(lock_payload, Mapping) else None
        eff_pad_s = float(pad_s) if pad_s is not None else (float(lock_pad) if lock_pad is not None else 0.0)
        mua_pad_s = eff_pad_s if (pad_s is not None or lock_pad is not None) else 0.5
        iv_map = bundle.clean_interval_map(recording_id)
        by_key: dict[str, list[tuple[float, float]]] = {}
        if not iv_map.empty and {"mask_key", "analysis_start_s", "analysis_stop_s"} <= set(iv_map.columns):
            for mk, grp in iv_map.groupby("mask_key", sort=False):
                by_key[str(mk)] = list(
                    zip(
                        pd.to_numeric(grp["analysis_start_s"], errors="coerce").to_numpy(float),
                        pd.to_numeric(grp["analysis_stop_s"], errors="coerce").to_numpy(float),
                    )
                )
        cur_u = bundle.curated_units(recording_id)
        if not cur_u.empty:
            if "mask_key" not in cur_u.columns:
                raise RuntimeError(f"curated_units for {recording_id!r} lacks 'mask_key' column.")
            missing_mks = sorted(
                {
                    str(mk).strip()
                    for mk in cur_u["mask_key"].tolist()
                    if not str(mk).strip() or str(mk).strip() not in by_key
                }
            )
            if missing_mks:
                raise RuntimeError(
                    f"ExposureClock.from_bundle: clean_interval_map for {recording_id!r} is missing "
                    f"exposure spans for curated unit mask_key(s) {missing_mks}."
                )
        if hasattr(bundle, "channel_mua_summary"):
            mua_sum = bundle.channel_mua_summary(recording_id)
            if mua_sum is not None and not mua_sum.empty and "channel_id" in mua_sum.columns:
                has_mua_iv = any(str(k).startswith("mua__") for k in by_key)
                rec_dur_s = bundle.recording_duration_s(recording_id)
                bad_iv = bundle.bad_intervals(recording_id)
                for r_m in mua_sum.itertuples(index=False):
                    cid_m = str(getattr(r_m, "channel_id", "")).strip()
                    if not cid_m:
                        continue
                    mk_m = str(getattr(r_m, "mask_key", "") or "").strip() or f"mua__{cid_m}"
                    if mk_m in by_key:
                        continue
                    if has_mua_iv:
                        by_key[mk_m] = []
                    else:
                        ex_m = domain_masks_for_recording(
                            bad_iv,
                            recording_id,
                            domain="WBC",
                            channel_ids=[cid_m],
                            pad_s=mua_pad_s,
                            total_duration_s=rec_dur_s,
                        )
                        raw_clean_m = subtract_intervals(0.0, rec_dur_s, ex_m)
                        by_key[mk_m] = [
                            (s_m + 0.010, e_m - 0.010)
                            for s_m, e_m in raw_clean_m
                            if (e_m - 0.010) > (s_m + 0.010)
                        ]
        cov_s, cov_e = (
            bundle.stream_coverage_s(recording_id, domain=domain)
            if hasattr(bundle, "stream_coverage_s")
            else (0.0, bundle.recording_duration_s(recording_id))
        )
        # Resolve LFP spatial re-reference mode, usable LFP contacts & geometry from bundle for
        # accurate constituent masking under CAR / CMR / local_laplacian_1d / bipolar_adjacent!
        lfp_reref_mode = "none"
        if isinstance(lock_payload, Mapping):
            lfp_reref_mode = str(lock_payload.get("lfp_rereference_mode") or "").strip().lower()
            if not lfp_reref_mode:
                rec_entry = (lock_payload.get("recordings") or {}).get(str(recording_id)) or {}
                lfp_reref_mode = str(rec_entry.get("lfp_rereference_mode") or "").strip().lower()
        if not lfp_reref_mode:
            hw_meta = getattr(bundle, "hardware_topology", None)
            if isinstance(hw_meta, Mapping):
                lfp_reref_mode = str(hw_meta.get("lfp_rereference_mode") or "").strip().lower()
        lfp_reref_mode = lfp_reref_mode or "none"

        lfp_src_dom = (
            str(bundle.lfp_source_domain(recording_id)).strip().upper()
            if callable(getattr(bundle, "lfp_source_domain", None))
            else "WBC"
        )
        eff_mask_domain = "JOINT" if (str(domain).strip().upper() == "LFP" and lfp_src_dom == "WBC") else str(domain).strip().upper()

        lfp_ch_list: list[str] | None = None
        lfp_qc_fn = getattr(bundle, "lfp_channel_qc", None)
        if callable(lfp_qc_fn):
            try:
                qc_df_b = lfp_qc_fn(recording_id)
                if qc_df_b is not None and not qc_df_b.empty and "channel_id" in qc_df_b.columns:
                    qc_u = qc_df_b.loc[qc_df_b["is_usable"].astype(bool)] if "is_usable" in qc_df_b.columns else qc_df_b
                    cands = [str(c).strip() for c in qc_u["channel_id"].dropna().tolist() if str(c).strip()]
                    if cands:
                        lfp_ch_list = cands
            except Exception:
                pass
        if lfp_ch_list is None and lfp_reref_mode != "bipolar_adjacent":
            tr_fn = getattr(bundle, "lfp_traces", None)
            if callable(tr_fn):
                try:
                    tr_obj = tr_fn(recording_id)
                    if isinstance(tr_obj, Mapping) and tr_obj.get("channel_ids"):
                        cands = [str(c).strip() for c in tr_obj["channel_ids"] if str(c).strip()]
                        if cands:
                            lfp_ch_list = cands
                except Exception:
                    pass
            if lfp_ch_list is None:
                for lfp_tbl_attr in ("lfp_band_power", "lfp_aperiodic"):
                    tbl_fn = getattr(bundle, lfp_tbl_attr, None)
                    if callable(tbl_fn):
                        try:
                            tbl_df_b = tbl_fn(recording_id)
                            if tbl_df_b is not None and not tbl_df_b.empty and "channel_id" in tbl_df_b.columns:
                                cands = list(dict.fromkeys(str(c).strip() for c in tbl_df_b["channel_id"].dropna().tolist() if str(c).strip()))
                                if cands:
                                    lfp_ch_list = cands
                                    break
                        except Exception:
                            pass
        if lfp_ch_list is None and lfp_src_dom != "LFP":
            wbc_qc_fn = getattr(bundle, "channel_qc", None)
            if callable(wbc_qc_fn):
                try:
                    qc_df_b = wbc_qc_fn(recording_id)
                    if qc_df_b is not None and not qc_df_b.empty and "channel_id" in qc_df_b.columns:
                        qc_u = qc_df_b.loc[qc_df_b["is_usable"].astype(bool)] if "is_usable" in qc_df_b.columns else qc_df_b
                        cands = [str(c).strip() for c in qc_u["channel_id"].dropna().tolist() if str(c).strip()]
                        if cands:
                            lfp_ch_list = cands
                except Exception:
                    pass
        geom_df_b = getattr(bundle, "geometry", None)
        reg_df_b = getattr(bundle, "regions", None)
        allow_cr_b = False
        if isinstance(lock_payload, Mapping) and "allow_cross_region_reference" in lock_payload:
            allow_cr_b = bool(lock_payload.get("allow_cross_region_reference", False))
        else:
            hw_meta_cr = getattr(bundle, "hardware_topology", None)
            if isinstance(hw_meta_cr, Mapping):
                allow_cr_b = bool(hw_meta_cr.get("allow_cross_region_reference", False))
        return cls(
            recording_id=recording_id,
            total_duration_s=bundle.recording_duration_s(recording_id),
            bad_intervals=bundle.bad_intervals(recording_id),
            domain=domain,
            pad_s=eff_pad_s,
            analysis_spans_by_mask_key=by_key,
            active_start_s=cov_s,
            active_stop_s=cov_e,
            lfp_rereference_mode=lfp_reref_mode,
            lfp_channel_ids=lfp_ch_list,
            geometry_df=geom_df_b,
            mask_domain=eff_mask_domain,
            regions_df=reg_df_b,
            lfp_source_domain=lfp_src_dom,
            allow_cross_region_reference=allow_cr_b,
        )

    def clean_spans(
        self,
        start_s: float,
        stop_s: float,
        *,
        mask_key: str | None = None,
        stream_wide_only: bool = False,
    ) -> list[tuple[float, float]]:
        lo_bound = self.active_start_s
        hi_bound = self.active_stop_s
        if hi_bound <= lo_bound:
            return []
        s = float(np.clip(float(start_s), lo_bound, hi_bound))
        e = float(np.clip(float(stop_s), lo_bound, hi_bound))
        if e <= s:
            return []
        clip_start = min(0.0, lo_bound)
        clip_stop = max(self.total_duration_s, hi_bound)
        if mask_key is not None:
            mk = str(mask_key).strip()
            # `analysis_spans_by_mask_key` encodes WBC sorting exposure (never LFP masks!).
            # For LFP, ALWAYS subtract LFP channel+stream masks; for JOINT, enforce BOTH LFP/JOINT
            # domain masks AND any matching WBC sorting spans so channel LFP artifacts are never skipped!
            if self.domain == "WBC":
                if mk in self.analysis_spans_by_mask_key:
                    return intersect_intervals([(s, e)], self.analysis_spans_by_mask_key[mk])
                if self._bad_intervals is not None and mk:
                    ch_excl = domain_masks_for_recording(
                        self._bad_intervals,
                        self.recording_id,
                        domain="WBC",
                        channel_ids=[mk],
                        pad_s=self._pad_s,
                        total_duration_s=clip_stop,
                        clip_start_s=clip_start,
                    )
                    return subtract_intervals(s, e, ch_excl)
            else:
                if self._bad_intervals is not None and mk:
                    from ..core.bundle import _resolve_lfp_mask_constituents

                    const_chs = _resolve_lfp_mask_constituents(
                        mk,
                        self._bad_intervals,
                        rereference_mode=self._lfp_rereference_mode,
                        all_lfp_channels=self._lfp_channel_ids,
                        geometry_df=self._geometry_df,
                        recording_id=self.recording_id,
                        regions_df=self._regions_df,
                        lfp_source_domain=self._lfp_source_domain,
                        allow_cross_region_reference=self._allow_cross_region_reference,
                    )
                    ch_excl = domain_masks_for_recording(
                        self._bad_intervals,
                        self.recording_id,
                        domain=self._mask_domain,
                        channel_ids=const_chs,
                        pad_s=self._pad_s,
                        total_duration_s=clip_stop,
                        clip_start_s=clip_start,
                    )
                    spans = subtract_intervals(s, e, ch_excl)
                elif mk:
                    spans = [(s, e)]
                else:
                    excl_empty = self.stream_excluded_intervals if stream_wide_only else self.excluded_intervals
                    spans = subtract_intervals(s, e, excl_empty)
                if self.domain == "JOINT" and mk and mk in self.analysis_spans_by_mask_key:
                    spans = intersect_intervals(spans, self.analysis_spans_by_mask_key[mk])
                return spans
        excl = self.stream_excluded_intervals if stream_wide_only else self.excluded_intervals
        return subtract_intervals(s, e, excl)

    def valid_duration(
        self,
        start_s: float,
        stop_s: float,
        *,
        mask_key: str | None = None,
        stream_wide_only: bool = False,
    ) -> float:
        return total_interval_duration(
            self.clean_spans(start_s, stop_s, mask_key=mask_key, stream_wide_only=stream_wide_only)
        )

    def build_sliding_windows(
        self,
        start_s: float,
        stop_s: float,
        window_s: float,
        *,
        step_s: float | None = None,
        min_valid_fraction: float = 0.5,
        phase: str = "custom",
        prefix: str = "win",
        mask_key: str | None = None,
    ) -> pd.DataFrame:
        if isinstance(start_s, bool) or isinstance(stop_s, bool) or not (np.isfinite(float(start_s)) and np.isfinite(float(stop_s))):
            raise ValueError(f"start_s and stop_s must be finite numbers; got ({start_s!r}, {stop_s!r})")
        if isinstance(window_s, bool) or not np.isfinite(float(window_s)) or float(window_s) <= 0.0:
            raise ValueError(f"window_s must be finite and positive; got {window_s!r}")
        if step_s is not None and isinstance(step_s, bool):
            raise ValueError(f"step_s must be finite and positive; got {step_s!r}")
        step = float(window_s if step_s is None else step_s)
        if not np.isfinite(step) or step <= 0.0:
            raise ValueError(f"step_s must be finite and positive; got {step_s!r}")
        min_vf_checked = validate_min_valid_fraction(min_valid_fraction)
        s0 = max(0.0, float(start_s))
        e0 = min(self.total_duration_s, float(stop_s))
        rows: list[dict[str, Any]] = []
        cursor = s0
        idx = 0
        while cursor < e0 - 1e-9:
            w_end = min(e0, cursor + float(window_s))
            idx += 1
            decl = w_end - cursor
            # Use mask_key if requested, else stream-wide masks ONLY so one contact's
            # local bad segment never drops another clean contact's sliding window.
            val = self.valid_duration(
                cursor, w_end, mask_key=mask_key, stream_wide_only=(mask_key is None)
            )
            nom_win = float(window_s)
            min_vf_f = min_vf_checked
            min_req_dur = nom_win * min_vf_f
            rows.append(
                {
                    "recording_id": self.recording_id,
                    "window_id": f"{prefix}_{idx:04d}",
                    "phase": str(phase),
                    "start_s": cursor,
                    "stop_s": w_end,
                    "center_s": 0.5 * (cursor + w_end),
                    "nominal_window_s": nom_win,
                    "declared_duration_s": decl,
                    "min_valid_fraction": min_vf_f,
                    "min_valid_duration_s": min_req_dur,
                    "stream_valid_duration_s": val,
                    "valid_duration_s": val,
                    "valid_fraction": val / nom_win if nom_win > 0 else 0.0,
                    "estimable": has_sufficient_valid_duration(val, nom_win, min_vf_f),
                }
            )
            if w_end >= e0 - 1e-9:
                break
            cursor += step
        return pd.DataFrame(rows)

    def measure_spike_trains(
        self,
        entity_spikes: Mapping[str, np.ndarray],
        windows: pd.DataFrame,
        *,
        entity_column: str = "unit_key",
        window_id_column: str = "window_id",
        mask_key_by_entity: Mapping[str, str] | None = None,
        burst_isi_s: float = 0.015,
        min_valid_fraction: float | None = None,
        min_valid_duration_s: float | None = None,
    ) -> pd.DataFrame:
        """Measure mask-exact rates and gap-safe ISI/burst metrics on a complete rectangular grid."""
        if min_valid_fraction is not None:
            mvf_param = float(min_valid_fraction)
            if isinstance(min_valid_fraction, bool) or not np.isfinite(mvf_param) or not (0.0 <= mvf_param <= 1.0):
                raise ValueError(f"min_valid_fraction must be finite in [0, 1]; got {min_valid_fraction!r}")
        else:
            mvf_param = None
        if min_valid_duration_s is not None:
            mvd_param = float(min_valid_duration_s)
            if isinstance(min_valid_duration_s, bool) or not np.isfinite(mvd_param) or mvd_param < 0.0:
                raise ValueError(f"min_valid_duration_s must be finite and >= 0; got {min_valid_duration_s!r}")
        else:
            mvd_param = None
        if windows is None or windows.empty:
            raise ValueError("windows table must not be empty")
        win_df = windows.copy()
        if "recording_id" in win_df.columns:
            win_df = win_df.loc[win_df["recording_id"].astype(str) == self.recording_id].copy()
        if win_df.empty:
            raise ValueError(f"windows table has no rows for recording_id={self.recording_id!r}")
        if window_id_column not in win_df.columns:
            if "epoch_id" in win_df.columns:
                window_id_column = "epoch_id"
            elif "event_id" in win_df.columns:
                window_id_column = "event_id"
            else:
                win_df[window_id_column] = [f"win_{i:04d}" for i in range(1, len(win_df) + 1)]
        if win_df[window_id_column].astype(str).duplicated().any():
            dups = sorted(set(win_df.loc[win_df[window_id_column].astype(str).duplicated(), window_id_column].astype(str)))
            raise ValueError(
                f"Duplicate {window_id_column!r} values in windows for recording {self.recording_id!r}: {dups[:6]}. "
                "Use unique prefixes per epoch/recording when tiling multiple epochs of the same phase."
            )

        entities = [str(k) for k in entity_spikes.keys()]
        opt_meta_cols = [col for col in ("phase", "condition", "role") if col in win_df.columns]
        fixed_cols = [
            "recording_id",
            entity_column,
            window_id_column,
            *opt_meta_cols,
            "start_s",
            "stop_s",
            "declared_duration_s",
            "valid_duration_s",
            "valid_fraction",
            "n_spikes",
            "firing_rate_hz",
            "burst_rate_per_min",
            "isi_median_s",
            "isi_cv",
            "isi_cv2",
            "isi_lv",
            "burst_isi_fraction",
        ]
        if not entities:
            return pd.DataFrame(columns=fixed_cols)

        rows: list[dict[str, Any]] = []
        win_records = win_df.to_dict(orient="records")

        for ent_id in entities:
            mk = (mask_key_by_entity or {}).get(ent_id)
            times = np.sort(np.asarray(entity_spikes[ent_id], dtype=float))
            for w_row in win_records:
                s = float(w_row["start_s"])
                e = float(w_row["stop_s"])
                if not (np.isfinite(s) and np.isfinite(e) and e > s):
                    raise ValueError(f"Invalid window [{s}, {e}) in {w_row.get(window_id_column)!r}")
                spans = self.clean_spans(s, e, mask_key=mk)
                val_dur = total_interval_duration(spans)
                decl_dur = e - s
                min_req_raw = w_row.get("min_valid_duration_s")
                nom_win_raw = w_row.get("nominal_window_s")
                min_vf = w_row.get("min_valid_fraction")
                ref_dur = (
                    float(nom_win_raw)
                    if (nom_win_raw is not None and not pd.isna(nom_win_raw) and np.isfinite(float(nom_win_raw)) and float(nom_win_raw) > 0.0)
                    else decl_dur
                )
                if mvf_param is not None:
                    estimable = has_sufficient_valid_duration(val_dur, ref_dur, mvf_param)
                elif min_vf is not None and not pd.isna(min_vf):
                    estimable = has_sufficient_valid_duration(val_dur, ref_dur, float(min_vf))
                elif min_req_raw is not None and not pd.isna(min_req_raw):
                    min_req_f = float(min_req_raw)
                    if not np.isfinite(min_req_f) or min_req_f < 0.0:
                        raise ValueError(f"min_valid_duration_s must be finite and >= 0; got {min_req_raw!r}")
                    # When min_valid_duration_s == 0.0 (from min_valid_fraction == 0.0), judge against positive ref_dur
                    # while still requiring strictly positive observable exposure `val_dur > 0.0`!
                    estimable = (
                        bool(val_dur > 0.0 and ref_dur > 0.0)
                        if min_req_f == 0.0
                        else has_sufficient_valid_duration(val_dur, min_req_f, 1.0)
                    )
                else:
                    estimable = bool(w_row.get("estimable", True)) and (val_dur > 0.0)
                if mvd_param is not None and mvd_param > 0.0:
                    estimable = bool(estimable and (val_dur + 1e-12 >= mvd_param))
                if spans and times.size:
                    kept = times[mask_times_to_intervals(times, spans)]
                    by_span = [kept[(kept >= a) & (kept < b)] for a, b in spans]
                else:
                    kept = np.empty(0, dtype=float)
                    by_span = []
                isi_stats = (
                    _gap_safe_isi_metrics(by_span, burst_isi_s=burst_isi_s)
                    if estimable
                    else {
                        "isi_median_s": np.nan, "isi_cv": np.nan, "isi_cv2": np.nan,
                        "isi_lv": np.nan, "burst_isi_fraction": np.nan, "n_bursts": 0,
                    }
                )
                rec: dict[str, Any] = {
                    "recording_id": self.recording_id,
                    entity_column: ent_id,
                    window_id_column: str(w_row[window_id_column]),
                }
                for col in ("phase", "condition", "role"):
                    if col in w_row:
                        rec[col] = w_row[col]
                rec.update(
                    {
                        "start_s": float(np.clip(s, 0.0, self.total_duration_s)),
                        "stop_s": float(np.clip(e, 0.0, self.total_duration_s)),
                        "declared_duration_s": e - s,
                        "valid_duration_s": val_dur,
                        "valid_fraction": float(val_dur / decl_dur) if decl_dur > 0.0 else 0.0,
                        "n_spikes": int(kept.size),
                        "firing_rate_hz": float(kept.size / val_dur) if estimable else np.nan,
                        "burst_rate_per_min": float(isi_stats["n_bursts"] * 60.0 / val_dur) if estimable else np.nan,
                        "isi_median_s": isi_stats["isi_median_s"],
                        "isi_cv": isi_stats["isi_cv"],
                        "isi_cv2": isi_stats["isi_cv2"],
                        "isi_lv": isi_stats["isi_lv"],
                        "burst_isi_fraction": isi_stats["burst_isi_fraction"],
                    }
                )
                rows.append(rec)

        result = pd.DataFrame(rows)
        expected = len(entities) * len(win_records)
        if len(result) != expected:
            raise RuntimeError(f"ExposureClock rectangular grid violated: expected {expected}, got {len(result)}")
        return result
