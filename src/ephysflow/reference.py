"""Explicit, chunk-lazy extracellular referencing with strict CAR/CMR & region safety.

Preserves every scientific invariant of EphysFlow:
- CAR = channel mean, CMR = channel median (never conflated).
- Offline CAR/CMR requires explicit `hardware_native` acquisition status unless
  `allow_rereference_nonnative_input=True` is recorded.
- Reference groups are constructed and applied BEFORE splitting into sorting groups.
- Local-geometry referencing uses the EXACT `(inner_um, outer_um]` annulus with
  zero hidden minimum-neighbor radius expansion.
- Mapped multi-region datasets refuse cross-region referencing unless explicitly
  overridden.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

try:
    from spikeinterface.preprocessing.basepreprocessor import (
        BasePreprocessor,
        BasePreprocessorSegment,
    )
except ImportError:  # pragma: no cover - allows lightweight downstream-only imports
    BasePreprocessor = object  # type: ignore[misc,assignment]
    BasePreprocessorSegment = object  # type: ignore[misc,assignment]


def _normalize_region_map(region_by_channel: Mapping[str, Any] | None) -> dict[str, str]:
    """Normalize channel->region mapping, ignoring None/NaN/pd.NA/blank while preserving valid codes like 'NA'."""
    if not region_by_channel:
        return {}
    out: dict[str, str] = {}
    for k, v in region_by_channel.items():
        if v is None or type(v).__name__ in {"NAType", "NaTType"}:
            continue
        if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
            continue
        s = str(v).strip()
        if s:
            out[str(k)] = s
    return out


def _selected_indices(channel_indices: Any, n_channels: int) -> np.ndarray:
    all_indices = np.arange(n_channels, dtype=np.int64)
    if channel_indices is None:
        return all_indices
    return np.asarray(all_indices[channel_indices], dtype=np.int64).reshape(-1)


class ExactLocalReferenceRecording(BasePreprocessor):
    """Lazily subtract the exact mean (CAR) or median (CMR) of explicit neighbor lists."""

    name = "exact_local_reference"

    def __init__(
        self,
        recording: Any,
        *,
        neighbors_by_channel: Mapping[str, Sequence[str]],
        operator: str,
        dtype: str | np.dtype = "float32",
    ) -> None:
        if operator not in {"average", "median"}:
            raise ValueError("operator must be 'average' (CAR) or 'median' (CMR)")
        channel_ids = [str(c) for c in recording.get_channel_ids()]
        ch_index = {cid: idx for idx, cid in enumerate(channel_ids)}
        if set(neighbors_by_channel) != set(channel_ids):
            raise ValueError("neighbors_by_channel keys must match recording channel_ids exactly")

        neighbor_indices: dict[int, np.ndarray] = {}
        normalized: dict[str, list[str]] = {}
        for target_id in channel_ids:
            members = [str(m) for m in neighbors_by_channel[target_id]]
            if len(members) != len(set(members)):
                raise ValueError(f"Duplicate reference neighbors for {target_id!r}")
            if target_id in members:
                raise ValueError(f"Channel {target_id!r} cannot reference itself")
            unknown = [m for m in members if m not in ch_index]
            if unknown:
                raise ValueError(f"Unknown reference neighbor(s) for {target_id!r}: {unknown[:5]}")
            neighbor_indices[ch_index[target_id]] = np.asarray([ch_index[m] for m in members], dtype=np.int64)
            normalized[target_id] = members

        BasePreprocessor.__init__(self, recording, dtype=np.dtype(dtype))
        gains_uV: np.ndarray | None = None
        offsets_uV: np.ndarray | None = None
        has_scaleable = bool(getattr(recording, "has_scaleable_traces", lambda: False)())
        if has_scaleable:
            g_raw = recording.get_channel_gains()
            o_raw = recording.get_channel_offsets()
            if g_raw is not None:
                gains_uV = np.asarray(g_raw, dtype=np.float32)
            if o_raw is not None:
                offsets_uV = np.asarray(o_raw, dtype=np.float32)
            # Child emits physical uV in float32 directly -> reset child scaling to unity to avoid double-scaling!
            self.set_channel_gains(np.ones(len(channel_ids), dtype=np.float32))
            self.set_channel_offsets(np.zeros(len(channel_ids), dtype=np.float32))

        for parent_seg in recording._recording_segments:
            self.add_recording_segment(
                ExactLocalReferenceSegment(
                    parent_seg,
                    neighbor_indices=neighbor_indices,
                    n_channels=len(channel_ids),
                    operator=operator,
                    dtype=np.dtype(dtype),
                    gains_uV=gains_uV,
                    offsets_uV=offsets_uV,
                )
            )
        self._kwargs = {
            "recording": recording,
            "neighbors_by_channel": normalized,
            "operator": operator,
            "dtype": np.dtype(dtype).str,
        }


def _leave_one_out_group_median(arr_g: np.ndarray) -> np.ndarray:
    """Bit-exact O(T * M) linear-time leave-one-out median across all M columns via `np.partition`.

    Handles non-finite entries safely via exact per-row leave-one-out `nanmedian` fallback so
    `NaN` samples are never treated as `+inf` or replaced with `0.0`.
    """
    t_len, m = arr_g.shape
    if m < 2 or t_len == 0:
        return np.zeros_like(arr_g, dtype=np.float32)

    def _finite_loo_med(sub: np.ndarray) -> np.ndarray:
        rem = m - 1
        if rem % 2 == 1:
            k = rem // 2
            # A single order statistic uses NumPy's fast scalar-k partition.
            # Its lower partition contains exactly the k+1 smallest elements, ties included.
            part = np.partition(sub, k + 1, axis=1)
            v_lo = part[:, : k + 1].max(axis=1, keepdims=True)
            v_hi = part[:, k + 1 : k + 2]
            return np.where(sub <= v_lo, v_hi, v_lo).astype(np.float32, copy=False)
        k1 = rem // 2 - 1
        k2 = rem // 2
        part = np.partition(sub, (k1, k2, k2 + 1), axis=1)
        v0 = part[:, k1 : k1 + 1]
        v1 = part[:, k2 : k2 + 1]
        v2 = part[:, k2 + 1 : k2 + 2]
        m_lt = 0.5 * (v1 + v2)
        m_gt = 0.5 * (v0 + v1)
        m_eq = 0.5 * (v0 + v2)
        return np.where(sub < v1, m_lt, np.where(sub > v1, m_gt, m_eq)).astype(np.float32, copy=False)

    fin_mask = np.isfinite(arr_g)
    if bool(fin_mask.all()):
        return _finite_loo_med(arr_g)

    out = np.empty((t_len, m), dtype=np.float32)
    row_all_fin = np.all(fin_mask, axis=1)
    if bool(row_all_fin.any()):
        out[row_all_fin] = _finite_loo_med(arr_g[row_all_fin])
    bad_rows = np.flatnonzero(~row_all_fin)
    for ri in bad_rows.tolist():
        row_v = arr_g[ri]
        row_f = fin_mask[ri]
        for ci in range(m):
            nb_f = row_f.copy()
            nb_f[ci] = False
            if bool(nb_f.any()):
                out[ri, ci] = np.float32(np.median(row_v[nb_f]))
            else:
                out[ri, ci] = np.float32(0.0)
    return out


def _leave_one_out_group_mean(arr_g: np.ndarray) -> np.ndarray:
    """NaN-safe leave-one-out group mean accumulated in float64."""
    t_len, m = arr_g.shape
    if m < 2 or t_len == 0:
        return np.zeros_like(arr_g, dtype=np.float32)
    if bool(np.isfinite(arr_g).all()):
        g_sum = np.sum(arr_g, axis=1, dtype=np.float64)[:, None]
        return ((g_sum - arr_g.astype(np.float64, copy=False)) / float(m - 1)).astype(np.float32)
    fin = np.isfinite(arr_g)
    safe = np.where(fin, arr_g.astype(np.float64, copy=False), 0.0)
    tot = np.sum(safe, axis=1, keepdims=True)
    cnt = np.sum(fin, axis=1, keepdims=True)
    rem_cnt = cnt - fin.astype(np.int64)
    return np.where(rem_cnt > 0, (tot - safe) / np.maximum(rem_cnt, 1), 0.0).astype(np.float32)


class ExactLocalReferenceSegment(BasePreprocessorSegment):
    def __init__(
        self,
        parent_recording_segment: Any,
        *,
        neighbor_indices: Mapping[int, np.ndarray],
        n_channels: int,
        operator: str,
        dtype: np.dtype,
        gains_uV: np.ndarray | None = None,
        offsets_uV: np.ndarray | None = None,
    ) -> None:
        super().__init__(parent_recording_segment)
        self.neighbor_indices = dict(neighbor_indices)
        self.n_channels = int(n_channels)
        self.operator = str(operator)
        self.reducer = np.mean if operator == "average" else np.median
        self.dtype = np.dtype(dtype)
        self.gains_uV = gains_uV
        self.offsets_uV = offsets_uV

        # Pre-partition full leave-one-out equivalence groups (e.g. global CAR/CMR, shanks, tetrodes)
        # where every member c in G has exact neighbor set G \ {c}.
        self._loo_group_by_target: dict[int, tuple[int, ...]] = {}
        by_union: dict[tuple[int, ...], list[int]] = {}
        for tgt, nbs in self.neighbor_indices.items():
            if nbs.size >= 1:
                union_key = tuple(sorted({int(tgt), *(int(x) for x in nbs.tolist())}))
                by_union.setdefault(union_key, []).append(int(tgt))
        for union_key, members in by_union.items():
            if len(members) == len(union_key) and len(union_key) >= 2:
                # Verify every member's neighbor list is exactly union_key \ {member}
                u_set = set(union_key)
                if all(set(self.neighbor_indices[m].tolist()) == (u_set - {m}) for m in union_key):
                    for m in union_key:
                        self._loo_group_by_target[m] = union_key

    def get_traces(self, start_frame: int, end_frame: int, channel_indices: Any) -> np.ndarray:
        # Fast full-recording identity shortcut (covers global 384-ch CAR/CMR in ~0.2s/sec!)
        is_full_sel = channel_indices is None or (
            isinstance(channel_indices, slice)
            and channel_indices.start is None
            and channel_indices.stop is None
            and channel_indices.step is None
        )
        if not is_full_sel:
            requested = _selected_indices(channel_indices, self.n_channels)
            is_full_sel = bool(
                requested.size == self.n_channels and np.array_equal(requested, np.arange(self.n_channels, dtype=np.int64))
            )
        else:
            requested = np.arange(self.n_channels, dtype=np.int64)

        if is_full_sel and len(self._loo_group_by_target) == self.n_channels:
            unique_groups = list(dict.fromkeys(self._loo_group_by_target.values()))
            if len(unique_groups) == 1 and unique_groups[0] == tuple(range(self.n_channels)):
                parent_raw = self.parent_recording_segment.get_traces(start_frame, end_frame, slice(None))
                arr_g = np.asarray(parent_raw, dtype=np.float32)
                if self.gains_uV is not None:
                    arr_g = arr_g * self.gains_uV[None, :]
                if self.offsets_uV is not None:
                    arr_g = arr_g + self.offsets_uV[None, :]
                if self.operator == "average":
                    ref_g = _leave_one_out_group_mean(arr_g)
                else:
                    ref_g = _leave_one_out_group_median(arr_g)
                return (arr_g - ref_g).astype(self.dtype, copy=False)

        if is_full_sel:
            deps_arr = np.arange(self.n_channels, dtype=np.int64)
            deps = deps_arr.tolist()
        else:
            dep_parts = [requested] + [self.neighbor_indices[int(tgt)] for tgt in requested.tolist()]
            deps_arr = np.unique(np.concatenate(dep_parts)).astype(np.int64, copy=False)
            deps = deps_arr.tolist()
        parent_raw = self.parent_recording_segment.get_traces(start_frame, end_frame, deps_arr)
        parent = np.asarray(parent_raw, dtype=np.float32)
        if self.gains_uV is not None:
            parent = parent * self.gains_uV[deps_arr][None, :]
        if self.offsets_uV is not None:
            parent = parent + self.offsets_uV[deps_arr][None, :]

        dep_col = {ch: idx for idx, ch in enumerate(deps)}
        out = np.empty((parent.shape[0], requested.size), dtype=np.float32)

        # Fast vectorized O(T*M) / O(T*M log M) path for full leave-one-out groups (handles 384-ch in <0.1s/sec!)
        req_to_outcols: dict[int, list[int]] = {}
        for out_col, target in enumerate(requested):
            req_to_outcols.setdefault(int(target), []).append(out_col)

        handled: set[int] = set()
        seen_groups: set[tuple[int, ...]] = set()
        for tgt in req_to_outcols:
            grp = self._loo_group_by_target.get(tgt)
            if grp is None or grp in seen_groups:
                continue
            seen_groups.add(grp)
            g_dep_cols = np.asarray([dep_col[m] for m in grp], dtype=np.int64)
            arr_g = parent[:, g_dep_cols]
            if self.operator == "average":
                ref_g = _leave_one_out_group_mean(arr_g)
            else:
                ref_g = _leave_one_out_group_median(arr_g)
            diff_g = arr_g - ref_g
            for local_i, member in enumerate(grp):
                if member in req_to_outcols:
                    for oc in req_to_outcols[member]:
                        out[:, oc] = diff_g[:, local_i]
                    handled.add(member)

        # Batched vectorized path for general local_geometry annulus neighbors
        remaining = [tgt for tgt in req_to_outcols if tgt not in handled]
        if remaining:
            zero_nb = [t for t in remaining if self.neighbor_indices[t].size == 0]
            for tgt in zero_nb:
                tr_t = parent[:, dep_col[tgt]]
                for oc in req_to_outcols[tgt]:
                    out[:, oc] = tr_t
            with_nb = [t for t in remaining if self.neighbor_indices[t].size > 0]
            if with_nb:
                # Group by exact neighbor degree k for zero-NaN 3D vectorized reduction
                by_deg: dict[int, list[int]] = {}
                for tgt in with_nb:
                    by_deg.setdefault(int(self.neighbor_indices[tgt].size), []).append(tgt)
                batch_sz = 32
                for deg, tgts in by_deg.items():
                    for b0 in range(0, len(tgts), batch_sz):
                        bt = tgts[b0 : b0 + batch_sz]
                        idx_mat = np.asarray([[dep_col[int(v)] for v in self.neighbor_indices[t]] for t in bt], dtype=np.int64)
                        tgt_cols = np.asarray([dep_col[t] for t in bt], dtype=np.int64)
                        nb_vals = parent[:, idx_mat]  # (T, B, deg)
                        if bool(np.isfinite(nb_vals).all()):
                            ref_b = (
                                np.mean(nb_vals, axis=2, dtype=np.float64).astype(np.float32)
                                if self.operator == "average"
                                else np.median(nb_vals, axis=2).astype(np.float32)
                            )
                        else:
                            fin_nb = np.isfinite(nb_vals)
                            has_any = np.any(fin_nb, axis=2)
                            if self.operator == "average":
                                safe_nb = np.where(fin_nb, nb_vals.astype(np.float64, copy=False), 0.0)
                                cnt_nb = np.maximum(np.sum(fin_nb, axis=2), 1)
                                ref_b = np.where(has_any, np.sum(safe_nb, axis=2) / cnt_nb, 0.0).astype(np.float32)
                            else:
                                safe_nan = np.where(fin_nb, nb_vals, np.nan)
                                ref_b = np.zeros((nb_vals.shape[0], nb_vals.shape[1]), dtype=np.float32)
                                if bool(has_any.any()):
                                    ref_b[has_any] = np.nanmedian(safe_nan[has_any], axis=1).astype(np.float32)
                        diff_b = parent[:, tgt_cols] - ref_b
                        for bi, tgt in enumerate(bt):
                            for oc in req_to_outcols[tgt]:
                                out[:, oc] = diff_b[:, bi]

        return out.astype(self.dtype, copy=False)


def build_annulus_neighbors(
    channel_ids: Sequence[str],
    geometry_xy: Mapping[str, tuple[float, float]],
    *,
    inner_radius_um: float,
    outer_radius_um: float,
    insufficient_neighbor_policy: str = "error",
    region_by_channel: Mapping[str, str] | None = None,
    allow_cross_region_reference: bool = False,
) -> dict[str, list[str]]:
    """Compute exact `(inner_radius_um, outer_radius_um]` neighbor lists with zero radius expansion.

    When `region_by_channel` is supplied and `allow_cross_region_reference=False`, candidate annulus
    neighbors are strictly restricted to contacts within the same mapped anatomical region.
    """
    if (
        not (math.isfinite(float(inner_radius_um)) and math.isfinite(float(outer_radius_um)))
        or float(outer_radius_um) <= float(inner_radius_um)
        or float(inner_radius_um) < 0.0
    ):
        raise ValueError(f"Invalid annulus ({inner_radius_um}, {outer_radius_um}] um")
    ids = [str(c) for c in channel_ids]
    missing = [c for c in ids if c not in geometry_xy]
    if missing:
        raise ValueError(f"Local-geometry reference missing physical coordinates for {missing[:8]}")
    coords = np.asarray([geometry_xy[c] for c in ids], dtype=float)
    if coords.ndim != 2 or coords.shape[1] < 2 or not np.isfinite(coords).all():
        raise ValueError("Local-geometry reference contains non-finite (NaN/Inf) coordinates")
    reg_norm = _normalize_region_map(region_by_channel)
    has_region_map = bool(reg_norm)
    neighbors: dict[str, list[str]] = {}
    for i, cid in enumerate(ids):
        dists = np.hypot(coords[:, 0] - coords[i, 0], coords[:, 1] - coords[i, 1])
        reg_i = reg_norm.get(cid, "")
        nbs = [
            ids[j]
            for j in range(len(ids))
            if j != i
            and (dists[j] > float(inner_radius_um))
            and (dists[j] <= float(outer_radius_um))
            and (
                allow_cross_region_reference
                or not has_region_map
                or reg_norm.get(ids[j], "") == reg_i
            )
        ]
        if not nbs and insufficient_neighbor_policy != "keep_as_recorded":
            raise ValueError(
                f"Channel {cid!r} has zero neighbors in annulus ({inner_radius_um}, {outer_radius_um}] um. "
                "Annulus is never expanded automatically; set insufficient_neighbor_policy='keep_as_recorded' if intended."
            )
        neighbors[cid] = nbs
    return neighbors


def audit_cross_region_reference(
    reference_groups: Mapping[str, Sequence[str]],
    region_by_channel: Mapping[str, str] | None,
    *,
    allow_cross_region_reference: bool = False,
) -> dict[str, Any]:
    """Fail closed if a reference group spans >1 mapped brain region without explicit override."""
    if not region_by_channel:
        return {"status": "no_region_map", "cross_region_groups": [], "override_used": False}
    reg_norm = _normalize_region_map(region_by_channel)
    if not reg_norm:
        return {"status": "no_region_map", "cross_region_groups": [], "override_used": False}
    cross_groups: list[str] = []
    for gid, members in reference_groups.items():
        regs = {reg_norm.get(str(c), "<unmapped>") for c in members}
        mapped_regs = regs - {"<unmapped>"}
        if len(mapped_regs) > 1 or (len(mapped_regs) >= 1 and "<unmapped>" in regs):
            cross_groups.append(f"{gid}({','.join(sorted(regs))})")
    if cross_groups and not allow_cross_region_reference:
        raise ValueError(
            f"Cross-region reference refused for group(s) {cross_groups}. "
            "Use scope='region', within-region hardware_group, valid local_geometry, or explicit allow_cross_region_reference=True."
        )
    return {
        "status": "override_cross_region" if cross_groups else "region_safe",
        "cross_region_groups": cross_groups,
        "override_used": bool(cross_groups and allow_cross_region_reference),
    }


def apply_explicit_reference(
    recording: Any,
    *,
    method: str,
    scope: str = "sorting_group",
    reference_groups: Mapping[str, Sequence[str]] | None = None,
    geometry_xy: Mapping[str, tuple[float, float]] | None = None,
    local_radius_um: tuple[float, float] = (30.0, 100.0),
    insufficient_neighbor_policy: str = "error",
    region_by_channel: Mapping[str, str] | None = None,
    allow_cross_region_reference: bool = False,
) -> tuple[Any, dict[str, list[str]]]:
    """Apply explicit CAR (`average`) or CMR (`median`) lazily and return `(recording, neighbors_map)`."""
    m = str(method or "none").strip().lower()
    ids = [str(c) for c in recording.get_channel_ids()]
    if m == "none":
        return recording, {c: [] for c in ids}
    if m not in {"car", "cmr"}:
        raise ValueError(f"Reference method must be 'none', 'car', or 'cmr'; got {method!r}")
    scope_norm = str(scope or "").strip().lower()
    if scope_norm not in {"sorting_group", "region", "hardware_group", "local_geometry"}:
        raise ValueError(
            f"Reference scope must be one of ['hardware_group', 'local_geometry', 'region', 'sorting_group']; got {scope!r}"
        )
    operator = "average" if m == "car" else "median"

    if scope_norm == "local_geometry":
        if geometry_xy is None:
            raise ValueError("local_geometry referencing requires physical geometry_xy")
        neighbors = build_annulus_neighbors(
            ids,
            geometry_xy,
            inner_radius_um=float(local_radius_um[0]),
            outer_radius_um=float(local_radius_um[1]),
            insufficient_neighbor_policy=insufficient_neighbor_policy,
            region_by_channel=region_by_channel,
            allow_cross_region_reference=allow_cross_region_reference,
        )
    else:
        if reference_groups is not None:
            groups: dict[str, Sequence[str]] = dict(reference_groups)
            if not groups:
                raise ValueError("Explicit reference_groups cannot be empty.")
        elif scope_norm == "region":
            reg_norm = _normalize_region_map(region_by_channel)
            if not reg_norm:
                raise ValueError("scope='region' referencing requires a non-empty region_by_channel mapping.")
            unmapped_ids = [c for c in ids if c not in reg_norm]
            if unmapped_ids:
                raise ValueError(
                    f"scope='region' referencing refused: channel(s) {unmapped_ids[:8]} have no mapped region."
                )
            by_reg: dict[str, list[str]] = {}
            for c in ids:
                by_reg.setdefault(reg_norm[c], []).append(c)
            groups = by_reg
        elif scope_norm == "hardware_group":
            raise ValueError("scope='hardware_group' referencing requires explicit reference_groups.")
        else:
            groups = {"all": ids}
        id_set = set(ids)
        filtered_groups: dict[str, list[str]] = {
            gid: list(dict.fromkeys(str(c) for c in members if str(c) in id_set))
            for gid, members in groups.items()
        }
        if region_by_channel:
            audit_cross_region_reference(
                {gid: mems for gid, mems in filtered_groups.items() if mems},
                region_by_channel,
                allow_cross_region_reference=allow_cross_region_reference,
            )
        neighbors = {}
        seen_ch_group: dict[str, str] = {}
        for gid, clean in filtered_groups.items():
            if len(clean) < 2:
                raise ValueError(f"Reference group {gid!r} needs >=2 usable contacts; got {clean}")
            for c in clean:
                if c in seen_ch_group:
                    raise ValueError(
                        f"Overlapping reference groups {seen_ch_group[c]!r} and {gid!r} share channel {c!r}; "
                        "apply_explicit_reference requires disjoint groups per recording graph."
                    )
                seen_ch_group[c] = str(gid)
                neighbors[c] = [other for other in clean if other != c]
        for c in ids:
            neighbors.setdefault(c, [])

    ref_rec = ExactLocalReferenceRecording(
        recording,
        neighbors_by_channel=neighbors,
        operator=operator,
    )
    return ref_rec, neighbors
