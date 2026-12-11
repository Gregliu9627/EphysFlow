"""Primitive 2 (`EventEpochEngine`): overlap-audited event PSTH, repeated-stim trials & onset-relative epochs.

Hard invariants:
1. Default `overlap_policy="exclude"` audits the inferential union of
   `[baseline_start_s, baseline_stop_s]` and `[response_start_s, response_stop_s]`
   across events and excludes BOTH conflicting events rather than shortening windows.
2. All event-aligned rates divide by exact mask- and seam-guard-corrected `valid_duration_s`.
3. Silent units (`0.0 Hz`) are retained on every valid trial; unobservable trials emit `NaN`.
4. Onset-relative epoch generation fails loudly if any requested window exceeds
   `[0, duration_s]` (never silently clips).
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd

from ..intervals import intersect_intervals, mask_times_to_intervals, merge_intervals, total_interval_duration
from .exposure import ExposureClock, has_sufficient_valid_duration, validate_min_valid_fraction


class EventEpochEngine:
    """Overlap-audited event-aligned PSTH & onset-relative epoch engine."""

    def __init__(
        self,
        clock: ExposureClock,
        *,
        overlap_policy: str = "exclude",
        min_valid_fraction: float = 0.75,
    ) -> None:
        if overlap_policy not in {"exclude", "error", "allow"}:
            raise ValueError(f"overlap_policy must be exclude|error|allow; got {overlap_policy!r}")
        self.clock = clock
        self.overlap_policy = overlap_policy
        self.min_valid_fraction = validate_min_valid_fraction(min_valid_fraction)

    def audit_event_overlaps(
        self,
        events: pd.DataFrame,
        *,
        event_name: str,
        baseline_start_s: float,
        baseline_stop_s: float,
        response_start_s: float,
        response_stop_s: float,
        check_cross_event_names: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Audit pairwise inferential-union (`B_i U R_i`) overlaps and return `(retained_events, overlap_qc)`."""
        if baseline_start_s >= baseline_stop_s or response_start_s >= response_stop_s:
            raise ValueError("baseline/response start must precede stop")
        target_ev = str(event_name).strip()
        target_rid = str(self.clock.recording_id).strip()
        rec_ev_all = events.loc[events["recording_id"].astype(str).str.strip() == target_rid].copy()
        if not rec_ev_all.empty and "event_time_s" in rec_ev_all.columns:
            rec_ev_all["event_time_s"] = pd.to_numeric(rec_ev_all["event_time_s"], errors="coerce")
        ev = (
            rec_ev_all.loc[rec_ev_all["event_name"].astype(str).str.strip() == target_ev]
            .sort_values("event_time_s", kind="mergesort")
            .reset_index(drop=True)
        )
        if ev.empty:
            return ev, pd.DataFrame(columns=["recording_id", "event_id_a", "event_id_b", "overlap_s"])

        times = pd.to_numeric(ev["event_time_s"], errors="coerce").to_numpy(float)
        if not np.all(np.isfinite(times)) or np.any(times < 0.0):
            raise ValueError(f"Recording {self.clock.recording_id!r} has non-finite or negative event timestamps.")
        if self.clock.total_duration_s > 0.0 and np.any(times > float(self.clock.total_duration_s) + 1e-6):
            bad_t = [float(x) for x in times[times > float(self.clock.total_duration_s) + 1e-6][:5]]
            raise ValueError(
                f"Recording {self.clock.recording_id!r} has out-of-bounds event timestamp(s) {bad_t} s "
                f"after recording end ({float(self.clock.total_duration_s):.4f} s)."
            )

        b0, b1 = float(baseline_start_s), float(baseline_stop_s)
        r0, r1 = float(response_start_s), float(response_stop_s)

        conflict_rows: list[dict[str, Any]] = []
        conflicted_ids: set[str] = set()
        ids = ev["event_id"].astype(str).tolist()
        # Use exact 2-interval set union (B_i U R_i), NEVER convex hull [min, max] across unused gaps!
        event_spans = [
            merge_intervals([(float(t0 + b0), float(t0 + b1)), (float(t0 + r0), float(t0 + r1))])
            for t0 in times
        ]
        for i in range(len(ev)):
            spans_i = event_spans[i]
            for j in range(i + 1, len(ev)):
                ov = total_interval_duration(intersect_intervals(spans_i, event_spans[j]))
                if ov > 1e-9:
                    conflict_rows.append(
                        {
                            "recording_id": self.clock.recording_id,
                            "event_id_a": ids[i],
                            "event_id_b": ids[j],
                            "overlap_s": float(ov),
                        }
                    )
                    conflicted_ids.add(ids[i])
                    conflicted_ids.add(ids[j])

        if check_cross_event_names:
            other_ev = rec_ev_all.loc[rec_ev_all["event_name"].astype(str).str.strip() != target_ev].sort_values(
                "event_time_s"
            )
            if not other_ev.empty:
                other_times = pd.to_numeric(other_ev["event_time_s"], errors="coerce").to_numpy(float)
                other_ids = other_ev["event_id"].astype(str).tolist()
                other_spans = [
                    merge_intervals([(float(to + b0), float(to + b1)), (float(to + r0), float(to + r1))])
                    if np.isfinite(to)
                    else []
                    for to in other_times
                ]
                for i in range(len(ev)):
                    spans_i = event_spans[i]
                    for j, spans_o in enumerate(other_spans):
                        if not spans_o:
                            continue
                        ov = total_interval_duration(intersect_intervals(spans_i, spans_o))
                        if ov > 1e-9:
                            conflict_rows.append(
                                {
                                    "recording_id": self.clock.recording_id,
                                    "event_id_a": ids[i],
                                    "event_id_b": other_ids[j],
                                    "overlap_s": float(ov),
                                }
                            )
                            conflicted_ids.add(ids[i])

        overlap_qc = pd.DataFrame(conflict_rows, columns=["recording_id", "event_id_a", "event_id_b", "overlap_s"])
        if conflicted_ids and self.overlap_policy == "error":
            raise ValueError(
                f"Recording {self.clock.recording_id!r} has {len(conflict_rows)} overlapping event pair(s) "
                f"under overlap_policy='error': {sorted(conflicted_ids)[:6]}"
            )
        ev["overlap_excluded"] = ev["event_id"].astype(str).isin(conflicted_ids) if self.overlap_policy == "exclude" else False
        ev["trial_index"] = np.arange(len(ev), dtype=int)
        retained = ev.loc[~ev["overlap_excluded"]].reset_index(drop=True)
        return retained, overlap_qc

    def measure_event_responses(
        self,
        entity_spikes: Mapping[str, np.ndarray],
        events: pd.DataFrame,
        *,
        event_name: str,
        pre_s: float,
        post_s: float,
        baseline_start_s: float,
        baseline_stop_s: float,
        response_start_s: float,
        response_stop_s: float,
        bin_s: float = 0.25,
        min_bin_valid_fraction: float = 0.20,
        min_bin_valid_s: float = 0.005,
        entity_column: str = "unit_key",
        mask_key_by_entity: Mapping[str, str] | None = None,
        reject_blanked_early_phasic: bool = False,
        check_cross_event_names: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return `(unit_event_df, unit_summary_df, psth_df)` preserving complete 0-Hz grids."""
        for param_nm, param_v in (
            ("pre_s", pre_s),
            ("post_s", post_s),
            ("baseline_start_s", baseline_start_s),
            ("baseline_stop_s", baseline_stop_s),
            ("response_start_s", response_start_s),
            ("response_stop_s", response_stop_s),
        ):
            if isinstance(param_v, bool) or not np.isfinite(float(param_v)):
                raise ValueError(f"{param_nm} must be finite; got {param_v!r}")
        if pre_s < 0 or post_s <= 0:
            raise ValueError("pre_s must be >= 0 and post_s must be > 0")
        if isinstance(bin_s, bool) or not np.isfinite(float(bin_s)) or float(bin_s) <= 0:
            raise ValueError(f"bin_s must be positive and finite; got {bin_s!r}")
        if isinstance(min_bin_valid_fraction, bool) or not np.isfinite(float(min_bin_valid_fraction)) or not (0.0 <= float(min_bin_valid_fraction) <= 1.0):
            raise ValueError(f"min_bin_valid_fraction must be finite in [0, 1]; got {min_bin_valid_fraction!r}")
        if isinstance(min_bin_valid_s, bool) or not np.isfinite(float(min_bin_valid_s)) or float(min_bin_valid_s) < 0.0:
            raise ValueError(f"min_bin_valid_s must be finite and >= 0; got {min_bin_valid_s!r}")
        if not (-pre_s <= baseline_start_s < baseline_stop_s <= post_s):
            raise ValueError("baseline window must lie inside [-pre_s, post_s]")
        if not (-pre_s <= response_start_s < response_stop_s <= post_s):
            raise ValueError("response window must lie inside [-pre_s, post_s]")

        target_ev = str(event_name).strip()
        retained, _ = self.audit_event_overlaps(
            events,
            event_name=target_ev,
            baseline_start_s=baseline_start_s,
            baseline_stop_s=baseline_stop_s,
            response_start_s=response_start_s,
            response_stop_s=response_stop_s,
            check_cross_event_names=check_cross_event_names,
        )
        base_decl = float(baseline_stop_s - baseline_start_s)
        resp_decl = float(response_stop_s - response_start_s)
        start_edge = -float(pre_s)
        stop_edge = float(post_s)
        bw = float(bin_s)
        # Anchor PSTH bin edges at t = 0.0 whenever pre_s >= bin_s so no bin straddles stimulus onset
        # while preserving full [-pre_s, post_s]. If 0 < pre_s < bin_s (sub-bin pre-window), tile
        # uniformly from -pre_s to avoid creating a sliver bin narrower than requested bin_s.
        if start_edge < -1e-9 < stop_edge and float(pre_s) >= bw - 1e-9:
            neg_edges_list: list[float] = []
            cur = 0.0
            while cur - bw > start_edge + 1e-9:
                cur = round(cur - bw, 12)
                neg_edges_list.append(cur)
            neg_edges_list.append(start_edge)
            neg_edges_list.reverse()
            pos_edges_list: list[float] = [0.0]
            cur = 0.0
            while cur + bw < stop_edge - 1e-9:
                cur = round(cur + bw, 12)
                pos_edges_list.append(cur)
            pos_edges_list.append(stop_edge)
            edges = np.asarray(neg_edges_list + pos_edges_list, dtype=float)
        else:
            edges_list: list[float] = [start_edge]
            cur = start_edge
            while cur + bw < stop_edge - 1e-9:
                cur = round(cur + bw, 12)
                edges_list.append(cur)
            edges_list.append(stop_edge)
            edges = np.asarray(edges_list, dtype=float)
        if edges.size < 2:
            edges = np.array([start_edge, stop_edge], dtype=float)
        centers = 0.5 * (edges[:-1] + edges[1:])

        trial_rows: list[dict[str, Any]] = []
        psth_rows: list[dict[str, Any]] = []
        summary_rows: list[dict[str, Any]] = []

        ev_records = retained.to_dict(orient="records")
        for ent_id, raw_sp in entity_spikes.items():
            eid = str(ent_id)
            mk = (mask_key_by_entity or {}).get(eid)
            times = np.sort(np.asarray(raw_sp, dtype=float))

            unit_trials: list[dict[str, Any]] = []
            bin_rate_acc: list[np.ndarray] = []
            trial_base_acc: list[float] = []

            for ev_row in ev_records:
                t0 = float(ev_row["event_time_s"])
                b_spans = self.clock.clean_spans(t0 + baseline_start_s, t0 + baseline_stop_s, mask_key=mk)
                r_spans = self.clock.clean_spans(t0 + response_start_s, t0 + response_stop_s, mask_key=mk)
                b_dur = total_interval_duration(b_spans)
                r_dur = total_interval_duration(r_spans)
                b_ok = has_sufficient_valid_duration(b_dur, base_decl, self.min_valid_fraction)
                r_ok = has_sufficient_valid_duration(r_dur, resp_decl, self.min_valid_fraction)
                paired_ok = bool(b_ok and r_ok and b_dur > 0 and r_dur > 0)
                # Audit whether stimulus-artifact masking completely blanked the early phasic [0, 200 ms] sub-window
                early_blanked = False
                if float(response_stop_s) > 0.0 and float(response_start_s) < 0.20:
                    ep_lo = t0 + max(0.0, float(response_start_s))
                    ep_hi = t0 + min(float(response_stop_s), 0.20)
                    if ep_hi > ep_lo + 1e-9:
                        ep_dur = total_interval_duration(self.clock.clean_spans(ep_lo, ep_hi, mask_key=mk))
                        early_blanked = bool(r_ok and ep_dur <= 1e-9)
                if reject_blanked_early_phasic and early_blanked:
                    r_ok = False
                    paired_ok = False

                b_cnt = int(np.count_nonzero(mask_times_to_intervals(times, b_spans))) if (b_spans and times.size) else 0
                r_cnt = int(np.count_nonzero(mask_times_to_intervals(times, r_spans))) if (r_spans and times.size) else 0
                b_rate = float(b_cnt / b_dur) if (b_dur > 0 and b_ok) else np.nan
                r_rate = float(r_cnt / r_dur) if (r_dur > 0 and r_ok) else np.nan
                delta = float(r_rate - b_rate) if paired_ok else np.nan
                mod_idx = (
                    float((r_rate - b_rate) / (r_rate + b_rate))
                    if (paired_ok and (r_rate + b_rate) > 0)
                    else (0.0 if paired_ok else np.nan)
                )

                trec = {
                    "recording_id": self.clock.recording_id,
                    entity_column: eid,
                    "event_id": str(ev_row["event_id"]),
                    "event_name": target_ev,
                    "trial_index": int(ev_row["trial_index"]),
                    "event_time_s": t0,
                    "baseline_start_s": float(t0 + baseline_start_s),
                    "baseline_stop_s": float(t0 + baseline_stop_s),
                    "response_start_s": float(t0 + response_start_s),
                    "response_stop_s": float(t0 + response_stop_s),
                    "baseline_n_spikes": b_cnt,
                    "response_n_spikes": r_cnt,
                    "n_spikes": r_cnt,
                    "baseline_valid_duration_s": b_dur,
                    "response_valid_duration_s": r_dur,
                    "valid_duration_s": r_dur,
                    "total_valid_duration_s": b_dur + r_dur,
                    "included_for_paired_response": paired_ok,
                    "early_phasic_window_blanked": early_blanked,
                    "baseline_rate_hz": b_rate,
                    "response_rate_hz": r_rate,
                    "firing_rate_hz": r_rate,
                    "delta_rate_hz": delta,
                    "modulation_index": mod_idx,
                }
                trial_rows.append(trec)
                unit_trials.append(trec)

                # Mask-corrected PSTH per bin (with sliver-duration guard preventing 500+ Hz edge explosions)
                if paired_ok:
                    rates_b = np.full(centers.size, np.nan, dtype=float)
                    for bi in range(centers.size):
                        bs, be = t0 + float(edges[bi]), t0 + float(edges[bi + 1])
                        nom_w = max(0.0, be - bs)
                        bsp = self.clock.clean_spans(bs, be, mask_key=mk)
                        bd = total_interval_duration(bsp)
                        min_req_bd = max(
                            min(float(min_bin_valid_s), nom_w) * (1.0 - 1e-9),
                            nom_w * float(min_bin_valid_fraction) * (1.0 - 1e-9),
                        )
                        if bd > 0.0 and bd >= min_req_bd:
                            bc = int(np.count_nonzero(mask_times_to_intervals(times, bsp))) if times.size else 0
                            rates_b[bi] = bc / bd
                    bin_rate_acc.append(rates_b)
                    trial_base_acc.append(b_rate)

            valid_t = [r for r in unit_trials if r["included_for_paired_response"]]
            early_blanked_cnt = int(sum(1 for r in unit_trials if bool(r.get("early_phasic_window_blanked"))))
            b_mean = float(np.mean([r["baseline_rate_hz"] for r in valid_t])) if valid_t else np.nan
            r_mean = float(np.mean([r["response_rate_hz"] for r in valid_t])) if valid_t else np.nan
            d_mean = float(np.mean([r["delta_rate_hz"] for r in valid_t])) if valid_t else np.nan
            first_t0 = [r for r in unit_trials if int(r["trial_index"]) == 0 and r["included_for_paired_response"]]
            first_d = float(first_t0[0]["delta_rate_hz"]) if first_t0 else np.nan
            summary_rows.append(
                {
                    "recording_id": self.clock.recording_id,
                    entity_column: eid,
                    "event_name": target_ev,
                    "n_trials_total": len(unit_trials),
                    "n_trials_valid": len(valid_t),
                    "early_phasic_blanked_trials": early_blanked_cnt,
                    "baseline_rate_hz": b_mean,
                    "response_rate_hz": r_mean,
                    "delta_rate_hz": d_mean,
                    "first_trial_delta_rate_hz": first_d,
                    "modulation_index": float((r_mean - b_mean) / (r_mean + b_mean))
                    if (valid_t and (r_mean + b_mean) > 0)
                    else (0.0 if valid_t else np.nan),
                }
            )

            if bin_rate_acc:
                mat = np.vstack(bin_rate_acc)
                trial_bases = np.asarray(trial_base_acc, dtype=float)
                # Subtract each contributing trial's OWN mask-corrected baseline rate BEFORE averaging across trials
                # in each bin, and record that bin's true contributing trial count `n_valid_per_bin[bi]`!
                # Prevents partial trial masking in a bin from subtracting non-contributing trials' baselines.
                centered_mat = mat - trial_bases[:, None]
                n_valid_per_bin = np.sum(np.isfinite(mat), axis=0).astype(int)
                mean_curve = np.full(centers.size, np.nan, dtype=float)
                mean_centered_curve = np.full(centers.size, np.nan, dtype=float)
                for bi_k in range(centers.size):
                    if n_valid_per_bin[bi_k] > 0:
                        col_r = mat[:, bi_k]
                        col_c = centered_mat[:, bi_k]
                        fin_mask = np.isfinite(col_r) & np.isfinite(col_c)
                        if np.any(fin_mask):
                            fin_r = col_r[fin_mask]
                            fin_c = col_c[fin_mask]
                            mean_curve[bi_k] = float(np.mean(fin_r))
                            mc_val = float(np.mean(fin_c))
                            op_scale_b = float(np.max(np.abs(fin_r))) + float(np.max(np.abs(trial_bases[fin_mask])))
                            if abs(mc_val) <= 1.0e-12 * op_scale_b:
                                mc_val = 0.0
                            mean_centered_curve[bi_k] = mc_val
                strict_base_bins = (
                    (edges[:-1] >= baseline_start_s - 1e-9)
                    & (edges[1:] <= baseline_stop_s + 1e-9)
                    & np.isfinite(mean_centered_curve)
                )
                n_strict_base = int(np.count_nonzero(strict_base_bins))
                if n_strict_base >= 2:
                    bw_arr = np.asarray(edges[1:] - edges[:-1], dtype=float)[strict_base_bins]
                    vals_b = mean_centered_curve[strict_base_bins]
                    vals_scale = float(np.max(np.abs(vals_b))) if vals_b.size else 0.0
                    if bool(np.all(vals_b == vals_b[0])) or float(np.ptp(vals_b)) <= 1.0e-12 * vals_scale:
                        base_sd = 0.0
                    else:
                        w_sum = float(np.sum(bw_arr))
                        w_sq_sum = float(np.sum(bw_arr * bw_arr))
                        w_denom = w_sum - (w_sq_sum / w_sum) if w_sum > 0.0 else 0.0
                        if w_denom > 1e-12:
                            w_mean = float(np.sum(bw_arr * vals_b) / w_sum)
                            w_var = float(np.sum(bw_arr * ((vals_b - w_mean) ** 2)) / w_denom)
                            base_sd = float(np.sqrt(max(0.0, w_var)))
                        else:
                            base_sd = float(np.nanstd(vals_b, ddof=1))
                        if not np.isfinite(base_sd) or base_sd <= 1.0e-12 * vals_scale:
                            base_sd = 0.0
                else:
                    fin_tb = trial_bases[np.isfinite(trial_bases)]
                    tb_scale = float(np.max(np.abs(fin_tb))) if fin_tb.size else 0.0
                    if fin_tb.size < 2 or bool(np.all(fin_tb == fin_tb[0])) or float(np.ptp(fin_tb)) <= 1.0e-12 * tb_scale:
                        base_sd = np.nan
                    else:
                        base_sd = float(np.std(fin_tb, ddof=1) / np.sqrt(float(fin_tb.size)))
                        if not np.isfinite(base_sd) or base_sd <= 1.0e-12 * tb_scale:
                            base_sd = 0.0
                for bi, c_sec in enumerate(centers):
                    val = float(mean_curve[bi])
                    centered = float(mean_centered_curve[bi])
                    z = float(centered / base_sd) if (np.isfinite(centered) and np.isfinite(base_sd) and base_sd > 0) else np.nan
                    psth_rows.append(
                        {
                            "recording_id": self.clock.recording_id,
                            entity_column: eid,
                            "event_name": target_ev,
                            "bin_start_s": float(edges[bi]),
                            "bin_stop_s": float(edges[bi + 1]),
                            "bin_width_s": float(edges[bi + 1] - edges[bi]),
                            "time_bin_center_s": float(c_sec),
                            "mean_rate_hz": val,
                            "baseline_centered_rate_hz": centered,
                            "baseline_z_rate": z,
                            "n_trials_valid": int(n_valid_per_bin[bi]),
                        }
                    )
            else:
                # Preserve curated units even when 0 trials passed exposure gating (complete unit roster, NaN rates).
                for bi, c_sec in enumerate(centers):
                    psth_rows.append(
                        {
                            "recording_id": self.clock.recording_id,
                            entity_column: eid,
                            "event_name": target_ev,
                            "bin_start_s": float(edges[bi]),
                            "bin_stop_s": float(edges[bi + 1]),
                            "bin_width_s": float(edges[bi + 1] - edges[bi]),
                            "time_bin_center_s": float(c_sec),
                            "mean_rate_hz": np.nan,
                            "baseline_centered_rate_hz": np.nan,
                            "baseline_z_rate": np.nan,
                            "n_trials_valid": 0,
                        }
                    )

        trial_cols = [
            "recording_id", entity_column, "event_id", "event_name", "trial_index", "event_time_s",
            "baseline_start_s", "baseline_stop_s", "response_start_s", "response_stop_s",
            "baseline_n_spikes", "response_n_spikes", "n_spikes",
            "baseline_valid_duration_s", "response_valid_duration_s", "valid_duration_s",
            "included_for_paired_response", "early_phasic_window_blanked", "baseline_rate_hz", "response_rate_hz",
            "firing_rate_hz", "delta_rate_hz", "modulation_index",
        ]
        summary_cols = [
            "recording_id", entity_column, "event_name", "n_trials_total", "n_trials_valid",
            "early_phasic_blanked_trials", "baseline_rate_hz", "response_rate_hz", "delta_rate_hz",
            "first_trial_delta_rate_hz", "modulation_index",
        ]
        psth_cols = [
            "recording_id", entity_column, "event_name",
            "bin_start_s", "bin_stop_s", "bin_width_s", "time_bin_center_s",
            "mean_rate_hz", "baseline_centered_rate_hz", "baseline_z_rate", "n_trials_valid",
        ]
        return (
            pd.DataFrame(trial_rows, columns=trial_cols) if not trial_rows else pd.DataFrame(trial_rows),
            pd.DataFrame(summary_rows, columns=summary_cols) if not summary_rows else pd.DataFrame(summary_rows),
            pd.DataFrame(psth_rows, columns=psth_cols) if not psth_rows else pd.DataFrame(psth_rows),
        )

    def build_onset_relative_epochs(
        self,
        events: pd.DataFrame,
        *,
        event_name: str,
        rules: Mapping[str, tuple[float, float]],
    ) -> pd.DataFrame:
        """Generate onset-relative epochs (`pre_onset`, `post_onset_early`, ...) with strict bounds checking."""
        target_ev = str(event_name).strip()
        ev = events.loc[
            (events["recording_id"].astype(str).str.strip() == str(self.clock.recording_id).strip())
            & (events["event_name"].astype(str).str.strip() == target_ev)
        ].copy()
        if ev.empty:
            raise ValueError(f"Recording {self.clock.recording_id!r} has no events named {target_ev!r}")
        if "event_time_s" not in ev.columns:
            raise ValueError(f"Events table for {self.clock.recording_id!r} lacks required 'event_time_s' column.")
        times_arr = pd.to_numeric(ev["event_time_s"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if (
            not np.all(np.isfinite(times_arr))
            or np.any(times_arr < 0.0)
            or np.any(times_arr > self.clock.total_duration_s + 1e-6)
        ):
            raise ValueError(
                f"Events for {self.clock.recording_id!r} contain non-finite or out-of-bounds event_time_s "
                f"(expected finite values in [0, {self.clock.total_duration_s:.2f}]s)."
            )
        ev["event_time_s"] = times_arr
        ev = ev.sort_values("event_time_s", kind="mergesort")

        rows: list[dict[str, Any]] = []
        for idx, ev_row in enumerate(ev.itertuples(index=False)):
            t0 = float(ev_row.event_time_s)
            for phase_name, (rel_s, rel_e) in rules.items():
                rs_f = float(rel_s)
                re_f = float(rel_e)
                if not (np.isfinite(rs_f) and np.isfinite(re_f)) or re_f <= rs_f:
                    raise ValueError(f"Epoch rule {phase_name!r} has non-finite or non-increasing bounds ({rel_s}, {rel_e})")
                a_s = t0 + rs_f
                a_e = t0 + re_f
                if not (np.isfinite(a_s) and np.isfinite(a_e)) or a_s < 0.0 or a_e > self.clock.total_duration_s:
                    raise ValueError(
                        f"Onset-relative epoch {phase_name!r} [{a_s:.2f}, {a_e:.2f}]s falls outside "
                        f"[0, {self.clock.total_duration_s:.2f}]s for {self.clock.recording_id!r}; never silently clipped."
                    )
                rows.append(
                    {
                        "recording_id": self.clock.recording_id,
                        "epoch_id": f"{phase_name}_{idx + 1:03d}",
                        "phase": str(phase_name),
                        "source_event_id": str(ev_row.event_id),
                        "start_s": a_s,
                        "stop_s": a_e,
                    }
                )
        return pd.DataFrame(rows)


def resolve_ordered_epoch_phases(
    epochs: pd.DataFrame,
    *,
    baseline_phase: str | None = None,
    treatment_phase: str | None = None,
) -> list[str]:
    """Resolve chronological `[baseline_phase, treatment_phase, ...]` independent of Excel/CSV row order.

    Enforces:
    1. Per-recording epochs are ordered strictly by actual `start_s` / `stop_s` (never table row index).
    2. Chronological phase ordering must be consistent across recordings.
    3. Explicit `baseline_phase` / `treatment_phase` (when provided) must exist and satisfy
       `max_stop(baseline_phase) <= min_start(treatment_phase)` in every recording containing both.
    """
    if epochs is None or epochs.empty:
        raise ValueError("epochs table is empty; cannot resolve baseline/treatment phases.")
    req = {"recording_id", "phase", "start_s", "stop_s"}
    if not req <= set(epochs.columns):
        raise ValueError(f"epochs table lacks required columns {sorted(req)}.")

    df = epochs.copy()
    df["recording_id"] = df["recording_id"].astype(str).str.strip()
    df["phase"] = df["phase"].astype(str).str.strip()
    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    df["stop_s"] = pd.to_numeric(df["stop_s"], errors="coerce")
    if df[["start_s", "stop_s"]].isna().any().any():
        raise ValueError("epochs table contains non-numeric start_s or stop_s.")

    per_rec_orders: dict[str, list[str]] = {}
    for rid, rgrp in df.groupby("recording_id", sort=False):
        ordered = rgrp.sort_values(["start_s", "stop_s"], kind="mergesort")
        per_rec_orders[str(rid)] = list(dict.fromkeys(ordered["phase"].tolist()))

    # Verify pairwise chronological consistency across recordings
    precedence_pairs: dict[tuple[str, str], str] = {}
    for rid, ph_list in per_rec_orders.items():
        for i in range(len(ph_list)):
            for j in range(i + 1, len(ph_list)):
                a, b = ph_list[i], ph_list[j]
                if (b, a) in precedence_pairs:
                    other_rid = precedence_pairs[(b, a)]
                    raise ValueError(
                        f"Inconsistent chronological phase order across recordings: "
                        f"{other_rid!r} has {b!r} -> {a!r}, whereas {rid!r} has {a!r} -> {b!r}."
                    )
                precedence_pairs.setdefault((a, b), rid)

    # Order phases by a topological sort of the WITHIN-RECORDING precedence relations actually observed
    # (a recording containing both A and B is direct evidence of their order). Cross-recording median
    # first-start is used ONLY to break ties between phases with no observed within-recording relation,
    # so recordings that each contain a single phase can never invert an observed baseline -> treatment order.
    median_first_start = (
        df.groupby(["recording_id", "phase"], as_index=False)["start_s"]
        .min()
        .groupby("phase")["start_s"]
        .median()
    )
    all_phases = sorted(dict.fromkeys(df["phase"].tolist()))
    succ: dict[str, set[str]] = {p: set() for p in all_phases}
    indeg: dict[str, int] = {p: 0 for p in all_phases}
    for a, b in precedence_pairs:
        if b not in succ[a]:
            succ[a].add(b)
            indeg[b] += 1

    # Row-order-invariant tie key (NEVER uses worksheet row order!)
    def _tie_key(ph: str) -> tuple[float, str]:
        return (float(median_first_start.get(ph, np.inf)), ph)

    indeg_work = dict(indeg)
    ready = sorted([p for p in all_phases if indeg_work[p] == 0], key=_tie_key)
    chrono_phases: list[str] = []
    while ready:
        cur = ready.pop(0)
        chrono_phases.append(str(cur))
        for nxt in sorted(succ[cur], key=_tie_key):
            indeg_work[nxt] -= 1
            if indeg_work[nxt] == 0:
                ready.append(nxt)
        ready.sort(key=_tie_key)
    if len(chrono_phases) != len(all_phases):
        cyc = sorted(p for p in all_phases if p not in chrono_phases)
        raise ValueError(
            f"Inconsistent chronological phase order across recordings (cyclic precedence among {cyc}); "
            "pass --baseline-phase / --treatment-phase explicitly or correct the Epochs sheet."
        )

    def _find_precedence_path(start: str, target: str) -> list[str] | None:
        if start == target:
            return [start]
        queue: list[list[str]] = [[start]]
        seen: set[str] = {start}
        while queue:
            path = queue.pop(0)
            cur_p = path[-1]
            for nxt in sorted(succ.get(cur_p, ())):
                if nxt == target:
                    return [*path, nxt]
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append([*path, nxt])
        return None

    bp = str(baseline_phase).strip() if (baseline_phase is not None and str(baseline_phase).strip()) else None
    tp = str(treatment_phase).strip() if (treatment_phase is not None and str(treatment_phase).strip()) else None

    if bp is not None and bp not in chrono_phases:
        raise ValueError(f"baseline_phase={bp!r} not found in epochs (available: {chrono_phases}).")
    if tp is not None and tp not in chrono_phases:
        raise ValueError(f"treatment_phase={tp!r} not found in epochs (available: {chrono_phases}).")
    if bp is not None and tp is not None and bp == tp:
        raise ValueError(f"baseline_phase and treatment_phase must be distinct; both were {bp!r}.")

    def _earliest_tied_subset(candidates: list[str]) -> tuple[list[str], float]:
        if not candidates:
            return [], float("nan")
        min_s = min(float(median_first_start.get(p, np.inf)) for p in candidates)
        tied = sorted(p for p in candidates if abs(float(median_first_start.get(p, np.inf)) - min_s) <= 1e-9)
        return tied, min_s

    if bp is not None:
        resolved_base = bp
    elif tp is not None:
        others_tp = [p for p in chrono_phases if p != tp]
        if not others_tp:
            raise ValueError(
                f"Cannot resolve an independent baseline phase for treatment_phase={tp!r}: "
                f"epochs contain only a single phase {chrono_phases}."
            )
        if len(others_tp) == 1:
            resolved_base = others_tp[0]
        else:
            # Exclude ONLY phases proven by within-recording precedence to follow `tp`
            # (NEVER exclude tied phases merely by alphabetical/topological position).
            pool_b = [p for p in others_tp if _find_precedence_path(tp, p) is None] or others_tp
            indeg_b = {p: sum(1 for a in pool_b if p in succ[a]) for p in pool_b}
            cand_b = [p for p in pool_b if indeg_b[p] == 0] or pool_b
            tied_b, min_b = _earliest_tied_subset(cand_b)
            if len(tied_b) >= 2:
                raise ValueError(
                    f"Ambiguous chronological baseline phase for treatment_phase={tp!r}: phases {tied_b} "
                    f"have no within-recording precedence and identical median start time ({min_b:.3f}s). "
                    "Pass explicit --baseline-phase."
                )
            resolved_base = tied_b[0]
    else:
        roots = [p for p in all_phases if indeg[p] == 0]
        tied_roots, min_r = _earliest_tied_subset(roots)
        if len(tied_roots) >= 2:
            raise ValueError(
                f"Ambiguous chronological phase order: phases {tied_roots} have no within-recording precedence "
                f"and identical median start time ({min_r:.3f}s). Pass explicit --baseline-phase and "
                "--treatment-phase instead of relying on Epochs worksheet row order."
            )
        resolved_base = chrono_phases[0]

    remaining_other = [p for p in chrono_phases if p != resolved_base]
    if tp is not None:
        resolved_treat: str | None = tp
    elif not remaining_other:
        resolved_treat = None
    elif len(remaining_other) == 1:
        resolved_treat = remaining_other[0]
    else:
        # Exclude ONLY phases proven by observed within-recording precedence to precede `resolved_base`
        # (NEVER exclude tied phases merely because their name sorted earlier alphabetically!).
        pool = [p for p in remaining_other if _find_precedence_path(p, resolved_base) is None] or remaining_other
        indeg_after = {
            p: sum(1 for a in pool if p in succ[a])
            for p in pool
        }
        cand_t = [p for p in pool if indeg_after[p] == 0] or pool
        tied_t, min_t = _earliest_tied_subset(cand_t)
        if len(tied_t) >= 2:
            raise ValueError(
                f"Ambiguous chronological treatment phase after baseline_phase={resolved_base!r}: "
                f"phases {tied_t} have no within-recording precedence and identical median start time "
                f"({min_t:.3f}s). Pass explicit --treatment-phase."
            )
        resolved_treat = tied_t[0]

    if resolved_treat is not None and resolved_treat == resolved_base:
        raise ValueError(
            f"baseline_phase and treatment_phase must be distinct; both resolved to {resolved_base!r}."
        )
    if resolved_treat is not None:
        for rid, rgrp in df.groupby("recording_id", sort=False):
            b_sub = rgrp.loc[rgrp["phase"] == resolved_base]
            t_sub = rgrp.loc[rgrp["phase"] == resolved_treat]
            if not b_sub.empty and not t_sub.empty:
                max_b_stop = float(b_sub["stop_s"].max())
                min_t_start = float(t_sub["start_s"].min())
                if max_b_stop > min_t_start + 1e-6:
                    raise ValueError(
                        f"Chronological phase order violation in recording {rid!r}: "
                        f"baseline_phase={resolved_base!r} ends at {max_b_stop:.3f}s, which is after "
                        f"treatment_phase={resolved_treat!r} starts at {min_t_start:.3f}s."
                    )
        rev_chain = _find_precedence_path(resolved_treat, resolved_base)
        if rev_chain is not None:
            chain_str = " -> ".join(repr(p) for p in rev_chain)
            raise ValueError(
                f"Chronological phase order violation across recordings: observed within-recording "
                f"precedence implies {chain_str}, which contradicts "
                f"baseline_phase={resolved_base!r} before treatment_phase={resolved_treat!r}."
            )

    result = [resolved_base]
    if resolved_treat is not None:
        result.append(resolved_treat)
    for p in chrono_phases:
        if p not in result:
            result.append(p)
    return result


_TRIAL_LABEL_RE = re.compile(r"^trial_(\d+)$", flags=re.IGNORECASE)
_PREFIX_NUM_RE = re.compile(r"^(.*?)(\d+)$")


def extract_trial_number(label: Any) -> int | None:
    """Return 1-based integer trial number for `'trial_<N>'`, or `None` if not a trial label."""
    m = _TRIAL_LABEL_RE.match(str(label).strip())
    return int(m.group(1)) if m is not None else None


def trial_label_sort_key(label: Any) -> tuple[int, str, int, str]:
    """Natural numeric sort key ordering `trial_01 < trial_02 < ... < trial_99 < trial_100`."""
    s = str(label).strip()
    m_tr = _TRIAL_LABEL_RE.match(s)
    if m_tr is not None:
        return (0, "trial", int(m_tr.group(1)), s)
    m_pn = _PREFIX_NUM_RE.match(s)
    if m_pn is not None:
        return (1, m_pn.group(1), int(m_pn.group(2)), s)
    return (2, s, 0, s)


def sort_trial_labels(labels: Iterable[Any]) -> list[str]:
    """Return deduplicated labels ordered strictly by numeric trial/bin index."""
    unique = list(dict.fromkeys(str(x).strip() for x in labels if str(x).strip()))
    return sorted(unique, key=trial_label_sort_key)
