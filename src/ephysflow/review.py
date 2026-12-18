"""Mandatory Human SUA Waveform Review & SHA-256 Fail-Closed Gate.

Every auto-eligible candidate unit (`strict_sua` / `usable_responsive`) must be
reviewed by a human in `unit_review.html` (or by completing
`curation_overrides_template.csv`) before `CanonicalEphysBundle` can be frozen
or any downstream SUA stage can run.

Hard invariants:
1. Review can only REMOVE units (`decision=excluded`), never promote an
   automatically excluded unit.
2. Zero-candidate cohorts still require the explicit `confirm_empty` sentinel row
   plus non-empty reviewer identity.
3. `curation_status.json` binds SHA-256 hashes of the automatic quality table,
   the curation policy, `curation_overrides.csv`, and `curated_sua_units.parquet`.
   Stale, missing, duplicate, extra, or malformed rows fail closed.
"""

from __future__ import annotations

from html import escape
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np
import pandas as pd

from . import review_panels
from .contracts import read_table, write_table_pair
from .paths import (
    AUTOMATIC_METRICS_NAME,
    CURATED_METRICS_NAME,
    CURATION_STATUS_NAME,
    OVERRIDES_NAME,
    OVERRIDES_TEMPLATE_NAME,
    RecordingLayout,
)
from .provenance import canonical_json_sha256, full_sha256

CURATION_SCHEMA_VERSION = 2
ISI_FRACTION_ALERT = 0.02
ISI_RATIO_ALERT = 0.5
EMPTY_SENTINEL_KEY = "__EMPTY_COHORT_CONFIRMATION__"


class ReviewRefused(RuntimeError):
    """Raised when manual SUA review is absent, incomplete, tampered, or stale."""


def _inline_waveform_svg(t_ms: np.ndarray, mean_uv: np.ndarray, p10: np.ndarray, p90: np.ndarray) -> str:
    t_arr = np.asarray(t_ms, dtype=float)
    m_arr = np.asarray(mean_uv, dtype=float)
    p10_arr = np.asarray(p10, dtype=float)
    p90_arr = np.asarray(p90, dtype=float)
    fin_m = np.isfinite(t_arr) & np.isfinite(m_arr) & np.isfinite(p10_arr) & np.isfinite(p90_arr)
    if int(np.count_nonzero(fin_m)) < 2:
        return '<svg width="248" height="102"><text x="16" y="54" font-size="11" fill="#64748b">No waveform</text></svg>'
    t_arr, m_arr, p10_arr, p90_arr = t_arr[fin_m], m_arr[fin_m], p10_arr[fin_m], p90_arr[fin_m]
    w, h, pad_l, pad_r, pad_y = 248.0, 102.0, 44.0, 8.0, 10.0
    lo_raw = float(np.nanmin(p10_arr))
    hi_raw = float(np.nanmax(p90_arr))
    lo = min(lo_raw, 0.0)
    hi = max(hi_raw, 0.0)
    span = hi - lo if hi > lo else max(1.0, abs(hi))
    x_min, x_max = float(t_arr[0]), float(t_arr[-1])
    x_span = x_max - x_min if x_max > x_min else 1.0
    p2p_uv = float(np.nanmax(m_arr) - np.nanmin(m_arr)) if np.isfinite(m_arr).any() else float("nan")

    def _y(yv: float) -> float:
        return (h - pad_y) - (h - 2.0 * pad_y) * ((yv - lo) / span)

    def _xy(ts: np.ndarray, ys: np.ndarray) -> list[str]:
        pts = []
        for tv, yv in zip(ts, ys):
            x = pad_l + (w - pad_l - pad_r) * ((float(tv) - x_min) / x_span)
            pts.append(f"{x:.1f},{_y(float(yv)):.1f}")
        return pts

    upper = _xy(t_arr, p90_arr)
    lower = list(reversed(_xy(t_arr, p10_arr)))
    mean_pts = _xy(t_arr, m_arr)
    y0 = _y(0.0)
    y_top_txt = pad_y + 4.0
    y_bot_txt = h - pad_y + 3.0
    y0_txt = min(h - 4.0, max(pad_y + 12.0, y0 + 3.0))
    show_zero_lbl = (abs(y0_txt - y_top_txt) >= 9.0) and (abs(y0_txt - y_bot_txt) >= 9.0)
    zero_lbl_svg = f'<text x="2" y="{y0_txt:.1f}" font-size="9" fill="#64748b">0 µV</text>' if show_zero_lbl else ""
    p2p_txt = f"P2P {p2p_uv:.0f} µV" if np.isfinite(p2p_uv) else ""
    return (
        f'<svg width="248" height="102" viewBox="0 0 248 102">'
        f'<line x1="{pad_l:.1f}" y1="{y0:.1f}" x2="{w - pad_r:.1f}" y2="{y0:.1f}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,2"/>'
        f'<text x="2" y="{y_top_txt:.1f}" font-size="9" fill="#64748b">{hi:+.0f} µV</text>'
        f"{zero_lbl_svg}"
        f'<text x="2" y="{y_bot_txt:.1f}" font-size="9" fill="#64748b">{lo:+.0f} µV</text>'
        f'<polygon fill="#93c5fd" fill-opacity="0.35" points="{" ".join(upper + lower)}"/>'
        f'<polyline fill="none" stroke="#1d4ed8" stroke-width="1.8" points="{" ".join(mean_pts)}"/>'
        f'<text x="{w - pad_r:.1f}" y="{y_top_txt:.1f}" text-anchor="end" font-size="9.5" font-weight="600" fill="#1e3a8a">{escape(p2p_txt)}</text>'
        f"</svg>"
    )


def _isi_warning_html(fraction: float, ratio: float) -> str:
    """Explain which refractory metric triggered the badge, including ratio-only alerts."""
    reasons = []
    if np.isfinite(fraction) and fraction > ISI_FRACTION_ALERT:
        reasons.append("fraction &gt; 2%")
    if np.isfinite(ratio) and ratio > ISI_RATIO_ALERT:
        reasons.append(f"ratio {ratio:.3g} &gt; 0.5" if ratio >= 0.501 else "ratio &gt; 0.5")
    if not reasons:
        return ""
    return '<div class="warn-badge">⚠ High ISI · ' + " · ".join(reasons) + "</div>"


def _sorter_label(row: Any) -> str:
    value = getattr(row, "kilosort_label", None)
    return str(value).strip().lower() if pd.notna(value) else ""


def _isolation_evidence_html(row: Any) -> str:
    def number(key: str) -> str:
        value = getattr(row, key, None)
        return f"{value:.4g}" if pd.notna(value) and np.isfinite(value) else "n/a"

    label = _sorter_label(row)
    style = "warn-badge" if label in {"mua", "noise"} else "meta"
    ks = f'<div class="{style}">Kilosort automatic label · {escape(label)}</div>' if label else ""
    return ks + (
        f'<div class="meta">Isolation distance {number("isolation_distance")} · '
        f'L-ratio {number("l_ratio")}</div>'
    )


def _sorter_filter(rows: list[dict[str, Any]]) -> str:
    if not any(row.get("ks_mua") for row in rows):
        return ""
    return """<button class="fbtn" data-filter="ks_mua" onclick="applyFilter('ks_mua', this)">Kilosort mua</button>"""


def _inline_isi_svg(isi_json_str: Any, *, refractory_ms: float = 2.0) -> str:
    """Render compact 0–25 ms ISI histogram highlighting refractory-period (<2 ms) bins in red."""
    counts: list[int] = []
    if isi_json_str is not None and not (isinstance(isi_json_str, float) and np.isnan(isi_json_str)):
        s = str(isi_json_str).strip()
        if s:
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list) and parsed:
                    counts = [max(0, int(x)) for x in parsed]
            except Exception:
                counts = []
    if not counts:
        return ""
    w, h, pad_x, pad_top, pad_bot = 248.0, 48.0, 8.0, 4.0, 14.0
    n_bins = len(counts)
    max_c = max(counts) or 1
    bw = (w - 2.0 * pad_x) / float(n_bins)
    plot_h = h - pad_top - pad_bot
    bars = []
    for i, c in enumerate(counts):
        bh = (float(c) / float(max_c)) * plot_h
        x = pad_x + i * bw
        y = pad_top + (plot_h - bh)
        fill = "#ef4444" if float(i) < float(refractory_ms) - 1e-9 else "#64748b"
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1.0, bw - 1.0):.1f}" height="{bh:.1f}" fill="{fill}"/>')
    x_ref = pad_x + refractory_ms * bw
    return (
        f'<svg width="248" height="48" viewBox="0 0 248 48">'
        f'{"".join(bars)}'
        f'<line x1="{x_ref:.1f}" y1="{pad_top:.1f}" x2="{x_ref:.1f}" y2="{pad_top + plot_h:.1f}" stroke="#dc2626" stroke-width="1" stroke-dasharray="2,2"/>'
        f'<text x="{pad_x:.1f}" y="{h - 2:.1f}" font-size="8.5" fill="#64748b">ISI 0 ms</text>'
        f'<text x="{w / 2:.1f}" y="{h - 2:.1f}" text-anchor="middle" font-size="9" fill="#dc2626">Refractory threshold {refractory_ms:g} ms</text>'
        f'<text x="{w - pad_x:.1f}" y="{h - 2:.1f}" text-anchor="end" font-size="8.5" fill="#64748b">{n_bins} ms</text>'
        f"</svg>"
    )


def _safe_inline_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def export_unit_review(
    *,
    review_dir: Path,
    quality_metrics_path: Path,
    waveform_templates_path: Path | None,
    curation_cfg: dict[str, Any],
    recording_id: str | None = None,
) -> dict[str, Any]:
    """Generate `curation_overrides_template.csv` and interactive offline `unit_review.html`."""
    review_dir = Path(review_dir).expanduser().resolve()
    review_dir.mkdir(parents=True, exist_ok=True)
    quality_path = Path(quality_metrics_path).expanduser().resolve()
    metrics = read_table(quality_path)
    quality_sha = full_sha256(quality_path)
    policy_sha = canonical_json_sha256(dict(curation_cfg))

    rec_id_resolved = str(recording_id or "").strip()
    if not rec_id_resolved and not metrics.empty and "recording_id" in metrics.columns:
        rvals = [str(v).strip() for v in metrics["recording_id"].dropna().unique().tolist() if str(v).strip()]
        if len(rvals) == 1:
            rec_id_resolved = rvals[0]

    retained_tiers = [str(t) for t in curation_cfg.get("retained_tiers", ("strict_sua", "usable_responsive"))]
    candidates = (
        metrics.loc[metrics["auto_tier"].astype(str).isin(set(retained_tiers))].copy()
        if "auto_tier" in metrics.columns
        else pd.DataFrame()
    )

    templates = (
        read_table(waveform_templates_path)
        if waveform_templates_path is not None and Path(waveform_templates_path).is_file()
        else pd.DataFrame()
    )

    template_rows: list[dict[str, Any]] = []
    if candidates.empty:
        template_rows.append(
            {
                "unit_key": EMPTY_SENTINEL_KEY,
                "recording_id": rec_id_resolved,
                "unit_id": "",
                "auto_tier": "empty_cohort",
                "decision": "",
                "reviewer": "",
                "note": "set decision='confirm_empty' and fill reviewer",
                "quality_metrics_sha256": quality_sha,
                "curation_policy_sha256": policy_sha,
            }
        )
    else:
        for row in candidates.itertuples(index=False):
            template_rows.append(
                {
                    "unit_key": str(row.unit_key),
                    "recording_id": str(row.recording_id),
                    "unit_id": str(row.unit_id),
                    "auto_tier": str(row.auto_tier),
                    "decision": "",
                    "reviewer": "",
                    "note": "set decision='retain' or 'excluded' and fill reviewer",
                    "quality_metrics_sha256": quality_sha,
                    "curation_policy_sha256": policy_sha,
                }
            )

    template_df = pd.DataFrame(template_rows)
    template_path = review_dir / OVERRIDES_TEMPLATE_NAME
    template_df.to_csv(template_path, index=False)

    # Render interactive offline HTML review page
    cards_html: list[str] = []
    js_rows: list[dict[str, Any]] = []
    if candidates.empty:
        js_rows.append(
            {
                "unit_key": EMPTY_SENTINEL_KEY,
                "recording_id": rec_id_resolved,
                "unit_id": "",
                "auto_tier": "empty_cohort",
                "decision": "confirm_empty",
                "quality_metrics_sha256": quality_sha,
                "curation_policy_sha256": policy_sha,
            }
        )
        cards_html.append(
            '<div class="card empty-card"><h3>Zero-Candidate Cohort Confirmation</h3>'
            f'<p>Recording <b>{escape(rec_id_resolved or "(current)")}</b> has 0 automatically screened SUA candidate units. '
            'Enter Reviewer name and click Export below to confirm the empty cohort.</p></div>'
        )
    else:
        isi_thresh_ms = float(curation_cfg.get("isi_threshold_ms", 2.0))
        tpl_by_uk: dict[str, pd.DataFrame] = (
            {str(k): g.sort_values("sample_index") for k, g in templates.groupby(templates["unit_key"].astype(str), sort=False)}
            if (not templates.empty and "unit_key" in templates.columns)
            else {}
        )
        multi_mk = ("mask_key" in candidates.columns) and (candidates["mask_key"].astype(str).nunique() > 1)
        candidate_keys = set(candidates.unit_key.astype(str))
        for row in candidates.itertuples(index=False):
            uk = str(row.unit_key)
            svg = ""
            sub_t = tpl_by_uk.get(uk)
            if sub_t is not None and not sub_t.empty:
                svg = _inline_waveform_svg(
                    sub_t["time_ms"].to_numpy(float),
                    sub_t["mean_uV"].to_numpy(float),
                    sub_t["p10_uV"].to_numpy(float),
                    sub_t["p90_uV"].to_numpy(float),
                )
            if not svg:
                svg = _inline_waveform_svg(np.array([]), np.array([]), np.array([]), np.array([]))
            isi_svg = _inline_isi_svg(getattr(row, "isi_hist_0_25ms_json", None), refractory_ms=isi_thresh_ms)
            snr_v = getattr(row, "snr", np.nan)
            isi_v = getattr(row, "isi_violation_fraction", np.nan)
            isi_r = getattr(row, "isi_violations_ratio", np.nan)
            pres_v = getattr(row, "presence_ratio", np.nan)
            n_sp = getattr(row, "num_spikes", 0)
            warn_html = _isi_warning_html(isi_v, isi_r)
            js_rows.append(
                {
                    "unit_key": uk,
                    "recording_id": str(row.recording_id),
                    "unit_id": str(row.unit_id),
                    "auto_tier": str(row.auto_tier),
                    "decision": "pending",
                    "grade": str(getattr(row, "quality_grade", "")), **review_panels.review_fields(row),
                    "note": "",
                    "high_isi": bool(warn_html),
                    "ks_mua": _sorter_label(row) == "mua",
                    "snr": float(snr_v) if np.isfinite(snr_v) else -1e9,
                    "isi_frac": float(isi_v) if np.isfinite(isi_v) else 1e9,
                    "num_spikes": int(n_sp) if np.isfinite(n_sp) else 0,
                    "order": len(js_rows),
                    "quality_metrics_sha256": quality_sha,
                    "curation_policy_sha256": policy_sha,
                }
            )
            peak = escape(str(getattr(row, "peak_channel_id", "")))
            hdr_sub = f" [{getattr(row, 'mask_key', '')}]" if multi_mk else ""
            cards_html.append(
                f'<div class="card pending" tabindex="0" data-uk="{escape(uk)}" data-tier="{escape(str(row.auto_tier))}" '
                f'data-high-isi="{1 if warn_html else 0}" onclick="setFocusCard(this)">'
                f'<div class="hdr"><b>{escape(str(row.recording_id))} / {escape(str(row.unit_id))}{escape(hdr_sub)}</b>'
                f'<span class="tag">{escape(str(row.auto_tier))}</span></div>'
                f"{warn_html}{_isolation_evidence_html(row)}{review_panels.panels(row)}"
                f'<div class="wf">{svg}</div>'
                + (f'<div class="isi">{isi_svg}</div>' if isi_svg else "")
                + review_panels.pair_panels(row, tpl_by_uk, candidate_keys)
                + f'<div class="meta">{("Peak " + peak + " · ") if peak else ""}SNR={snr_v:.2f} · ISI&lt;{isi_thresh_ms:g}ms={isi_v*100:.2f}% · Pres={pres_v:.2f} · N={int(n_sp) if np.isfinite(n_sp) else 0}</div>'
                f'<input class="note-input" type="text" placeholder="Optional note..." '
                f'onclick="event.stopPropagation()" oninput="updateNote(this, this.closest(\'.card\').dataset.uk)"/>'
                f'<div class="state">PENDING</div>{review_panels.buttons(False)}'
                f"</div>"
            )

    download_fname = f"{rec_id_resolved}__curation_overrides.csv" if rec_id_resolved else "curation_overrides.csv"
    storage_key = f"ephysflow_review_v3::{rec_id_resolved}::{quality_sha[:16]}::{policy_sha[:16]}"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>EphysFlow Manual SUA Waveform Curation</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }}
.bar {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:14px 16px; margin-bottom:14px; position:sticky; top:8px; z-index:10; }}
.filters {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:16px; }}
.fbtn {{ padding:5px 12px; border:1px solid #cbd5e1; border-radius:999px; background:#fff; color:#334155; font-size:12.5px; font-weight:600; cursor:pointer; }}
.fbtn.active {{ background:#0f172a; color:#fff; border-color:#0f172a; }}
input, select {{ padding:7px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:14px; background:#fff; }}
.note-input {{ width:100%; box-sizing:border-box; margin-top:6px; padding:4px 8px; font-size:12px; border:1px solid #cbd5e1; border-radius:5px; background:#f8fafc; }}
button {{ padding:8px 16px; border:none; border-radius:6px; background:#2563eb; color:#fff; font-weight:600; cursor:pointer; }}
button.secondary {{ background:#64748b; }}
button.warn {{ background:#d97706; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(275px, 1fr)); gap:14px; }}
.card {{ background:#fff; border:2px solid #22c55e; border-radius:10px; padding:12px; cursor:pointer; transition:0.15s; outline:none; content-visibility:auto; contain-intrinsic-size:250px; }}
.card.focused {{ box-shadow:0 0 0 3px #2563eb; }}
.card.excluded {{ border-color:#ef4444; background:#fef2f2; opacity:0.85; }}
.hdr {{ display:flex; justify-content:space-between; font-size:13px; margin-bottom:6px; }}
.tag {{ background:#dbeafe; color:#1e40af; padding:1px 7px; border-radius:999px; font-size:11px; }}
.warn-badge {{ background:#fef3c7; color:#92400e; border:1px solid #f59e0b; border-radius:6px; padding:2px 7px; font-size:11px; font-weight:600; margin-bottom:5px; }}
.isi {{ margin-top:2px; }}
.meta {{ font-size:12px; color:#475569; margin-top:4px; }}
.state {{ margin-top:6px; font-size:12px; font-weight:700; color:#15803d; }}
.card.excluded .state {{ color:#b91c1c; }}
{review_panels.STYLE}
</style>
</head>
<body>
<h1>EphysFlow Manual SUA Waveform Curation</h1>
<p style="color:#475569;font-size:13.5px;">{review_panels.INSTRUCTIONS}</p>
{review_panels.quality_controls(js_rows)}
<div class="bar">
  <label>Reviewer: <input id="reviewer" placeholder="Required, e.g. J. Smith" oninput="scheduleSaveDraft()"/></label>
  <button onclick="exportCsv()">Export {escape(download_fname)}</button>

  {review_panels.PENDING_BUTTON}
  <button class="secondary" onclick="clearDraft()">Clear Local Draft</button>
  <span id="counts" style="font-size:13px;color:#334155;"></span>
  {review_panels.PENDING_STATUS}
</div>
<div class="filters">
  <button class="fbtn active" data-filter="all" onclick="applyFilter('all', this)">All</button>
  <button class="fbtn" data-filter="retain" onclick="applyFilter('retain', this)">Retain</button>
  <button class="fbtn" data-filter="excluded" onclick="applyFilter('excluded', this)">Excluded</button>
  <button class="fbtn" data-filter="strict_sua" onclick="applyFilter('strict_sua', this)">strict_sua</button>
  <button class="fbtn" data-filter="usable_responsive" onclick="applyFilter('usable_responsive', this)">usable_responsive</button>
  <button class="fbtn" data-filter="high_isi" onclick="applyFilter('high_isi', this)">⚠ High ISI (fraction &gt;2% or ratio &gt;0.5)</button>
  {_sorter_filter(js_rows)}
  {review_panels.FILTERS}
  <input id="searchBox" type="search" placeholder="Search unit / contact / note..." oninput="applyFilter(ACTIVE_FILTER)"/>
  <select id="sortSelect" onchange="applySort()">
    <option value="default">Sort: Default</option>
    <option value="snr_desc">Sort: SNR (High→Low)</option>
    <option value="isi_asc">Sort: ISI&lt;2ms (Low→High)</option>
    <option value="spikes_desc">Sort: Spikes (High→Low)</option>
  </select>
</div>
<div id="cardGrid" class="grid">{"".join(cards_html)}</div>
<script>
const ROWS = {_safe_inline_json(js_rows)};
const ROW_MAP = new Map(ROWS.map(r => [r.unit_key, r]));
const CARD_EL_MAP = new Map();
let ALL_CARD_ELS = Array.from(document.querySelectorAll('.card[data-uk]'));
for (const el of ALL_CARD_ELS) CARD_EL_MAP.set(el.dataset.uk, el);
const EXPORT_NAME = {_safe_inline_json(download_fname)};
const STORAGE_KEY = {_safe_inline_json(storage_key)};
let ACTIVE_FILTER = 'all';
let FOCUSED_UK = null;
let SAVE_TIMER = null;
let DRAFT_CLEARED = false;
function saveDraft() {{
  if (DRAFT_CLEARED) return;
  if (SAVE_TIMER !== null) {{ clearTimeout(SAVE_TIMER); SAVE_TIMER = null; }}
  try {{
    const payload = {{
      reviewer: document.getElementById('reviewer').value || '',
      decisions: Object.fromEntries(ROWS.map(r => [r.unit_key, r.decision])),
      notes: Object.fromEntries(ROWS.map(r => [r.unit_key, r.note || ''])),
    }};
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  }} catch (e) {{}}
}}
function scheduleSaveDraft() {{
  if (SAVE_TIMER !== null) clearTimeout(SAVE_TIMER);
  SAVE_TIMER = setTimeout(saveDraft, 250);
}}
function renderCardState(el, item) {{
  if (!el || !item) return;
  el.classList.toggle('pending', item.decision === 'pending');
  el.classList.toggle('excluded', item.decision === 'excluded');
  el.classList.toggle('retain', item.decision === 'retain');
  const st = el.querySelector('.state');
  if (st) st.textContent = item.decision.toUpperCase();
}}
function loadDraft() {{
  try {{
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const data = JSON.parse(raw);
    if (data && typeof data.reviewer === 'string') document.getElementById('reviewer').value = data.reviewer;
    for (const row of ROWS) {{
      if (row.decision === 'confirm_empty') continue;
      if (data.decisions && (data.decisions[row.unit_key] === 'retain' || data.decisions[row.unit_key] === 'excluded')) {{
        row.decision = data.decisions[row.unit_key];
      }}
      if (data.notes && typeof data.notes[row.unit_key] === 'string') {{
        row.note = data.notes[row.unit_key];
      }}
      const el = CARD_EL_MAP.get(row.unit_key);
      if (el) {{
        renderCardState(el, row);
        const inp = el.querySelector('.note-input');
        if (inp) inp.value = row.note || '';
      }}
    }}
  }} catch (e) {{}}
}}
function clearDraft() {{
  if (!confirm('Clear saved review decisions and notes on this device?')) return;
  DRAFT_CLEARED = true;
  if (SAVE_TIMER !== null) {{ clearTimeout(SAVE_TIMER); SAVE_TIMER = null; }}
  window.removeEventListener('pagehide', saveDraft);
  window.removeEventListener('beforeunload', saveDraft);
  try {{ window.localStorage.removeItem(STORAGE_KEY); }} catch (e) {{}}
  location.reload();
}}
function updateCounts() {{
  let r = 0, e = 0, c = 0, hi = 0, mua = 0, keptMua = 0;
  for (const x of ROWS) {{
    if (x.decision === 'retain') r++;
    else if (x.decision === 'excluded') e++;
    else if (x.decision === 'confirm_empty') c++;
    if (x.high_isi) hi++;
    if (x.ks_mua) {{
      mua++;
      if (x.decision === 'retain') keptMua++;
    }}
  }}
  updatePendingCount(ROWS.length - r - e - c);
  document.getElementById('counts').textContent = `Total: ${{ROWS.length}} | Pending: ${{ROWS.length - r - e - c}} | retain: ${{r}} | excluded: ${{e}} | High ISI: ${{hi}}` + (mua ? ` | Retained Kilosort mua: ${{keptMua}}/${{mua}}` : '') + (c ? ` | confirm_empty: ${{c}}` : '');
}}
function cardMatchesFilter(item, mode, q) {{
  let show = true;
  if (mode === 'pending') show = item.decision === 'pending';
  else if (['A','B','C'].includes(mode)) show = item.grade === mode;
  else if (mode === 'retain') show = item.decision === 'retain';
  else if (mode === 'excluded') show = item.decision === 'excluded';
  else if (mode === 'overlap') show = Boolean(item.overlap);
  else if (mode === 'wire_peak') show = Boolean(item.wire_peak);
  else if (mode === 'wire_preview') show = Boolean(item.wire_preview);
  else if (mode === 'insufficient' || mode === 'not_supported') show = item.rp === mode;
  else if (mode === 'separation') show = Boolean(item.reasons?.includes('local separation'));
  else if (mode === 'stability') show = Boolean(item.reasons?.includes('stability'));
  else if (mode === 'changed') show = previewChanged(item);
  else if (mode === 'high_isi') show = Boolean(item.high_isi);
  else if (mode === 'ks_mua') show = Boolean(item.ks_mua);
  else if (mode !== 'all') show = item.auto_tier === mode;
  if (show && q) {{
    const hay = `${{item.recording_id}} ${{item.unit_id}} ${{item.unit_key}} ${{item.peak || ''}} ${{item.note || ''}}`.toLowerCase();
    show = hay.includes(q);
  }}
  return show;
}}
function applyFilter(mode, btn) {{
  document.getElementById('pendingStatus').textContent = '';
  ACTIVE_FILTER = mode;
  refreshPreviews();
  document.querySelectorAll('.fbtn').forEach(b => b.classList.toggle('active', b.dataset.filter === mode));
  const q = (document.getElementById('searchBox')?.value || '').trim().toLowerCase();
  for (const el of ALL_CARD_ELS) {{
    const item = ROW_MAP.get(el.dataset.uk);
    if (!item) continue;
    el.style.display = cardMatchesFilter(item, mode, q) ? '' : 'none';
  }}
}}
function applySort() {{
  const grid = document.getElementById('cardGrid');
  if (!grid) return;
  const mode = document.getElementById('sortSelect')?.value || 'default';
  const cards = Array.from(grid.querySelectorAll('.card[data-uk]'));
  cards.sort((a, b) => {{
    const ra = ROW_MAP.get(a.dataset.uk);
    const rb = ROW_MAP.get(b.dataset.uk);
    if (!ra || !rb) return 0;
    if (mode === 'snr_desc') return (rb.snr - ra.snr) || (ra.order - rb.order);
    if (mode === 'isi_asc') return (ra.isi_frac - rb.isi_frac) || (ra.order - rb.order);
    if (mode === 'spikes_desc') return (rb.num_spikes - ra.num_spikes) || (ra.order - rb.order);
    return ra.order - rb.order;
  }});
  const frag = document.createDocumentFragment();
  for (const c of cards) frag.appendChild(c);
  grid.appendChild(frag);
  ALL_CARD_ELS = Array.from(grid.querySelectorAll('.card[data-uk]'));
}}
{review_panels.PENDING_NAVIGATION}
function setFocusCard(el, reveal = false) {{
  if (FOCUSED_UK !== null) {{
    const prev = CARD_EL_MAP.get(FOCUSED_UK);
    if (prev) prev.classList.remove('focused');
  }}
  if (!el) {{ FOCUSED_UK = null; return; }}
  el.classList.add('focused');
  FOCUSED_UK = el.dataset.uk;
  el.style.scrollMarginTop = (document.querySelector('.bar').offsetHeight + 20) + 'px';
  if (reveal) el.focus({{preventScroll: true}});
  el.scrollIntoView({{ block: reveal ? 'start' : 'nearest', behavior: reveal ? 'instant' : 'smooth' }});
}}
function setDecision(uk, dec) {{
  const item = ROW_MAP.get(uk);
  if (!item || item.decision === 'confirm_empty') return;
  const visBefore = (['pending','retain','excluded'].includes(ACTIVE_FILTER))
    ? ALL_CARD_ELS.filter(c => c.style.display !== 'none')
    : null;
  const prevPos = visBefore ? visBefore.findIndex(c => c.dataset.uk === uk) : -1;
  item.decision = dec;
  const el = CARD_EL_MAP.get(uk);
  renderCardState(el, item);
  updateCounts();
  scheduleSaveDraft();
  if (el && ACTIVE_FILTER === 'pending' && prevPos >= 0) {{
    applyFilter('pending');
    const next = visBefore[prevPos + 1] || (prevPos > 0 ? visBefore[0] : null);
    if (!next && ROWS.some(row => row.decision === 'pending')) jumpToPending();
    else focusPending(next);
    return;
  }}
  if (el && (['retain','excluded'].includes(ACTIVE_FILTER))) {{
    const q = (document.getElementById('searchBox')?.value || '').trim().toLowerCase();
    const stillVisible = cardMatchesFilter(item, ACTIVE_FILTER, q);
    el.style.display = stillVisible ? '' : 'none';
    if (!stillVisible && FOCUSED_UK === uk && visBefore) {{
      const nextEl = visBefore[prevPos + 1] || visBefore[prevPos - 1] || null;
      setFocusCard(nextEl);
    }}
  }}
}}
function updateNote(inp, uk) {{
  const item = ROW_MAP.get(uk);
  if (!item) return;
  item.note = inp.value || '';
  scheduleSaveDraft();
}}
document.addEventListener('keydown', ev => {{
  const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toLowerCase() : '';
  if (ev.repeat || ev.ctrlKey || ev.altKey || ev.metaKey || ['input','textarea','select'].includes(tag)) return;
  if (ev.key === 'p' || ev.key === 'P') {{
    ev.preventDefault();
    jumpToPending();
    return;
  }}
  const vis = ALL_CARD_ELS.filter(el => el.style.display !== 'none');
  if (!vis.length) return;
  let curPos = vis.findIndex(el => el.dataset.uk === FOCUSED_UK);
  if (ev.key === 'j' || ev.key === 'ArrowRight' || ev.key === 'ArrowDown') {{
    ev.preventDefault();
    setFocusCard(vis[Math.min(vis.length - 1, curPos + 1)]);
  }} else if (ev.key === 'k' || ev.key === 'ArrowLeft' || ev.key === 'ArrowUp') {{
    ev.preventDefault();
    setFocusCard(vis[Math.max(0, curPos <= 0 ? 0 : curPos - 1)]);
  }} else if (ev.key === 'e' || ev.key === 'E') {{
    ev.preventDefault();
    if (curPos < 0) return;
    const target = vis[curPos];
    setFocusCard(target);
    setDecision(target.dataset.uk, 'excluded');
  }} else if (ev.key === 'r' || ev.key === 'R') {{
    ev.preventDefault();
    if (curPos < 0) return;
    const target = vis[curPos];
    setFocusCard(target);
    setDecision(target.dataset.uk, 'retain');
  }}
}});
window.addEventListener('pagehide', saveDraft);
window.addEventListener('beforeunload', saveDraft);
function exportCsv() {{
  saveDraft();
  if (ROWS.some(row => row.decision === 'pending')) {{
    jumpToPending(true);
    return;
  }}
  const rev = document.getElementById('reviewer').value.trim();
  if (!rev) {{ alert('Please enter Reviewer name before exporting.'); return; }}
  const cols = ['unit_key','recording_id','unit_id','auto_tier','decision','reviewer','note','quality_metrics_sha256','curation_policy_sha256'];
  const lines = [cols.join(',')];
  for (const row of ROWS) {{
    const vals = [row.unit_key, row.recording_id, row.unit_id, row.auto_tier, row.decision, rev, row.note || '', row.quality_metrics_sha256, row.curation_policy_sha256];
    lines.push(vals.map(v => '"' + String(v).replaceAll('"','""') + '"').join(','));
  }}
  const blob = new Blob([lines.join('\\n') + '\\n'], {{type:'text/csv;charset=utf-8;'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = EXPORT_NAME;
  a.click();
}}
loadDraft();
refreshPreviews();
updateCounts();
</script>
</body>
</html>
"""
    html_path = review_dir / "unit_review.html"
    html_path.write_text(html, encoding="utf-8")

    # Write pending status until reviewer exports overrides
    status = {
        "schema_version": CURATION_SCHEMA_VERSION,
        "manual_curation_complete": False,
        "note": "Awaiting human review in unit_review.html",
        "quality_metrics_file": str(quality_path),
        "quality_metrics_sha256": quality_sha,
        "curation_policy_sha256": policy_sha,
        "retained_tiers": retained_tiers,
        "n_review_candidates": int(len(candidates)),
        "n_units_reviewed": 0,
        "n_units_curated": 0,
        "reviewers": [],
    }
    (review_dir / CURATION_STATUS_NAME).write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return {
        "review_html": str(html_path),
        "overrides_template": str(template_path),
        "n_candidates": int(len(candidates)),
        "quality_metrics_sha256": quality_sha,
        "curation_policy_sha256": policy_sha,
    }


def prepare_manual_review(
    *,
    review_dir: Path,
    quality_metrics_path: Path,
    overrides_csv_path: Path,
    curation_cfg: dict[str, Any],
    unit_scope: str = "primary",
) -> dict[str, Any]:
    """Validate human `curation_overrides.csv` without modifying any files on disk.

    Enables atomic all-or-nothing cohort review validation: validate every recording first,
    then call `commit_manual_review` only once every recording in the cohort passes.
    """
    rdir = Path(review_dir).expanduser().resolve()
    quality_path = Path(quality_metrics_path).expanduser().resolve()
    overrides_src = Path(overrides_csv_path).expanduser().resolve()
    if not overrides_src.is_file():
        raise ReviewRefused(f"Review CSV does not exist: {overrides_src}")

    metrics = read_table(quality_path)
    if "split_review_required" in metrics and not metrics.split_review_required.eq(False).all():
        raise ReviewRefused("Pending split decisions. Use split_review.html before final waveform review.")
    quality_sha = full_sha256(quality_path)
    policy_sha = canonical_json_sha256(dict(curation_cfg))
    retained_tiers = [str(t) for t in curation_cfg.get("retained_tiers", ("strict_sua", "usable_responsive"))]

    candidates = (
        metrics.loc[metrics["auto_tier"].astype(str).isin(set(retained_tiers))].copy()
        if "auto_tier" in metrics.columns
        else pd.DataFrame()
    )
    expected_keys = (
        {EMPTY_SENTINEL_KEY}
        if candidates.empty
        else set(candidates["unit_key"].astype(str))
    )

    ov = pd.read_csv(overrides_src, dtype=str, keep_default_na=False)
    req_cols = {"unit_key", "decision", "reviewer", "quality_metrics_sha256", "curation_policy_sha256"}
    missing_cols = req_cols - set(ov.columns)
    if missing_cols:
        raise ReviewRefused(f"curation_overrides.csv missing required column(s): {sorted(missing_cols)}")

    ov["unit_key"] = ov["unit_key"].astype(str).str.strip()
    ov["decision"] = ov["decision"].astype(str).str.strip().str.lower()
    ov["reviewer"] = ov["reviewer"].astype(str).str.strip()

    if ov["unit_key"].duplicated().any():
        raise ReviewRefused("curation_overrides.csv contains duplicate unit_key rows.")
    if set(ov["unit_key"]) != expected_keys:
        missing = sorted(expected_keys - set(ov["unit_key"]))
        extra = sorted(set(ov["unit_key"]) - expected_keys)
        raise ReviewRefused(
            f"curation_overrides.csv unit_key set does not match current auto-eligible cohort "
            f"(missing={missing[:5]}, extra={extra[:5]}). Review cannot promote auto-excluded units."
        )
    if not candidates.empty and candidates["auto_tier"].eq("excluded").any():
        raise ReviewRefused("A policy cannot promote auto-excluded units.")
    if ov["reviewer"].eq("").any():
        raise ReviewRefused("Every row in curation_overrides.csv must carry a non-empty reviewer identity.")

    if not (ov["quality_metrics_sha256"].astype(str).str.strip() == quality_sha).all():
        raise ReviewRefused("curation_overrides.csv quality_metrics_sha256 is stale (does not match current sorting).")
    if not (ov["curation_policy_sha256"].astype(str).str.strip() == policy_sha).all():
        raise ReviewRefused("curation_overrides.csv curation_policy_sha256 is stale (does not match current policy).")

    if candidates.empty:
        if not (ov["decision"] == "confirm_empty").all():
            raise ReviewRefused("Zero-candidate cohort requires decision='confirm_empty' on the sentinel row.")
        curated = metrics.iloc[0:0].copy()
    else:
        bad_dec = sorted(set(ov["decision"]) - {"retain", "excluded"})
        if bad_dec:
            raise ReviewRefused(f"Invalid decision value(s) in curation_overrides.csv: {bad_dec}; expected 'retain' or 'excluded'.")
        retained_keys = set(ov.loc[ov["decision"] == "retain", "unit_key"])
        curated = candidates.loc[candidates["unit_key"].astype(str).isin(retained_keys)].copy().reset_index(drop=True)

    reviewed_count = len(curated)
    grade_counts = {}
    if unit_scope not in {"primary", "extended"}:
        raise ReviewRefused("Unknown unit scope. Choose primary or extended.")
    if "quality_grade" in metrics:
        if not candidates["quality_grade"].isin(["A", "B", "C"]).all():
            raise ReviewRefused("Only eligible, graded candidates can be reviewed.")
        grade_counts = curated["quality_grade"].value_counts().to_dict()
        allowed = {"A"} if unit_scope == "primary" else {"A","B"}
        curated = curated.loc[curated["quality_grade"].isin(allowed)].copy().reset_index(drop=True)
        curated = curated.drop(columns=["review_evidence_json"], errors="ignore")
    else:
        if unit_scope == "extended":
            raise ReviewRefused("Extended analysis requires regraded metrics. Run upstream first.")
        unit_scope = "legacy"
    return {
        "unit_scope": unit_scope, "reviewed_count": reviewed_count, "grade_counts": grade_counts,
        "review_dir": rdir,
        "quality_path": quality_path,
        "overrides_src": overrides_src,
        "ov": ov,
        "curated": curated,
        "quality_sha": quality_sha,
        "policy_sha": policy_sha,
        "retained_tiers": retained_tiers,
        "n_candidates": int(len(candidates)),
    }


def commit_manual_review(prepared: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Persist a pre-validated manual review payload to `review_dir`."""
    review_dir: Path = prepared["review_dir"]
    quality_path: Path = prepared["quality_path"]
    overrides_src: Path = prepared["overrides_src"]
    ov: pd.DataFrame = prepared["ov"]
    curated: pd.DataFrame = prepared["curated"]
    quality_sha: str = str(prepared["quality_sha"])
    policy_sha: str = str(prepared["policy_sha"])
    retained_tiers: list[str] = list(prepared["retained_tiers"])
    n_candidates = int(prepared["n_candidates"])

    review_dir.mkdir(parents=True, exist_ok=True)
    # Copy canonical overrides inside review_dir if provided from Downloads/staging/etc.
    canonical_ov = review_dir / OVERRIDES_NAME
    if overrides_src != canonical_ov.resolve():
        ov.to_csv(canonical_ov, index=False)

    curated_pq, _ = write_table_pair(review_dir, Path(CURATED_METRICS_NAME).stem, curated)
    status = {
        "schema_version": CURATION_SCHEMA_VERSION,
        "manual_curation_complete": True,
        "note": "Manual review verified and locked",
        "quality_metrics_file": str(quality_path),
        "curation_overrides_file": str(canonical_ov),
        "curated_sua_units_file": str(curated_pq),
        "quality_metrics_sha256": quality_sha,
        "curation_policy_sha256": policy_sha,
        "curation_overrides_sha256": full_sha256(canonical_ov),
        "curated_sua_units_sha256": full_sha256(curated_pq),
        "retained_tiers": retained_tiers,
        "n_review_candidates": n_candidates,
        "n_units_reviewed": n_candidates,
        "n_units_curated": int(len(curated)),
        "unit_scope": prepared["unit_scope"],
        "retained_by_grade": prepared["grade_counts"],
        "n_review_retained": prepared["reviewed_count"],
        "reviewers": sorted(set(ov["reviewer"].tolist())),
    }
    (review_dir / CURATION_STATUS_NAME).write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return curated_pq, status


def apply_manual_review(
    *,
    review_dir: Path,
    quality_metrics_path: Path,
    overrides_csv_path: Path,
    curation_cfg: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    """Validate human `curation_overrides.csv`, write `curated_sua_units.parquet`, and seal `curation_status.json`."""
    prepared = prepare_manual_review(
        review_dir=review_dir,
        quality_metrics_path=quality_metrics_path,
        overrides_csv_path=overrides_csv_path,
        curation_cfg=curation_cfg,
    )
    return commit_manual_review(prepared)


def require_current_review(
    *,
    review_dir: Path,
    quality_metrics_path: Path,
    expected_policy_sha256: str | None = None,
    expected_retained_tiers: Sequence[str] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Fail-closed SHA-256 verification of a completed, current manual SUA review."""
    rdir = Path(review_dir).expanduser().resolve()
    qpath = Path(quality_metrics_path).expanduser().resolve()
    status_path = rdir / CURATION_STATUS_NAME
    if not status_path.is_file():
        raise ReviewRefused(f"Missing {CURATION_STATUS_NAME} in {rdir}; complete human review first.")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if int(status.get("schema_version", -1)) != CURATION_SCHEMA_VERSION:
        raise ReviewRefused("Obsolete or malformed curation_status.json schema.")
    if not bool(status.get("manual_curation_complete")):
        raise ReviewRefused(str(status.get("note") or "Manual review is incomplete."))

    ov_path = rdir / OVERRIDES_NAME
    cur_path = rdir / CURATED_METRICS_NAME
    for p, name in ((qpath, "quality_metrics"), (ov_path, OVERRIDES_NAME), (cur_path, CURATED_METRICS_NAME)):
        if not p.is_file():
            raise ReviewRefused(f"Required review file missing: {name} ({p})")

    if full_sha256(qpath) != str(status.get("quality_metrics_sha256", "")):
        raise ReviewRefused("quality_metrics changed after manual review; re-review required.")
    if full_sha256(ov_path) != str(status.get("curation_overrides_sha256", "")):
        raise ReviewRefused("curation_overrides.csv changed after validation; re-run `ephys resume`.")
    if full_sha256(cur_path) != str(status.get("curated_sua_units_sha256", "")):
        raise ReviewRefused("curated_sua_units.parquet changed after validation; re-run `ephys resume`.")

    if expected_policy_sha256 is not None and str(status.get("curation_policy_sha256")) != str(expected_policy_sha256):
        raise ReviewRefused("Curation policy changed after manual review.")
    if expected_retained_tiers is not None and sorted(map(str, status.get("retained_tiers") or [])) != sorted(
        set(map(str, expected_retained_tiers))
    ):
        raise ReviewRefused("Retained tier selection changed after manual review.")

    reviewers = status.get("reviewers") or []
    if not any(str(r).strip() for r in reviewers):
        raise ReviewRefused("Reviewer identity is missing from curation_status.json.")

    cur_df = read_table(cur_path)
    if "quality_grade" in cur_df:
        allowed = {"primary": ["A"], "extended": ["A", "B"]}.get(status.get("unit_scope"))
        if allowed is None or not cur_df["quality_grade"].isin(allowed).all():
            raise ReviewRefused("Invalid graded selection for the recorded analysis scope.")
    if len(cur_df) != int(status.get("n_units_curated", -1)):
        raise ReviewRefused("Curated unit count mismatch in curation_status.json.")
    return cur_path, status


def generate_cohort_review_html(
    derivatives_dir: str | Path,
    recording_ids: Sequence[str],
    *,
    sorting_mode: str,
    sorter: str,
    curation_cfg: dict[str, Any],
) -> Path:
    """Render one unified offline `derivatives/cohort_unit_review.html` for all recordings in a cohort."""
    deriv = Path(derivatives_dir).expanduser().resolve()
    policy_sha = canonical_json_sha256(dict(curation_cfg))
    retained_tiers = [str(t) for t in curation_cfg.get("retained_tiers", ("strict_sua", "usable_responsive"))]

    sections_html: list[str] = []
    rendered_rec_ids: list[str] = []
    js_rows: list[dict[str, Any]] = []
    row_idx = 0
    for rid in recording_ids:
        rid_s = str(rid).strip()
        lay = RecordingLayout(deriv, rid_s, sorting_mode=sorting_mode, sorter=sorter)
        q_path = lay.sorting / AUTOMATIC_METRICS_NAME
        if not q_path.is_file():
            continue
        rendered_rec_ids.append(rid_s)
        metrics = read_table(q_path)
        quality_sha = full_sha256(q_path)
        tpl_path = lay.sorting / "waveform_templates.parquet"
        templates = read_table(tpl_path) if tpl_path.is_file() else pd.DataFrame()
        candidates = (
            metrics.loc[metrics["auto_tier"].astype(str).isin(set(retained_tiers))].copy()
            if "auto_tier" in metrics.columns
            else pd.DataFrame()
        )
        cards: list[str] = []
        if candidates.empty:
            js_rows.append(
                {
                    "idx": row_idx,
                    "unit_key": EMPTY_SENTINEL_KEY,
                    "recording_id": rid_s,
                    "unit_id": "",
                    "auto_tier": "empty_cohort",
                    "decision": "confirm_empty",
                    "quality_metrics_sha256": quality_sha,
                    "curation_policy_sha256": policy_sha,
                }
            )
            row_idx += 1
            cards.append(
                f'<div class="card empty-card"><h4>{escape(rid_s)} — Zero-Candidate Cohort</h4>'
                "<p>0 candidate SUA units passed automatic screening; exporting will write a confirm_empty confirmation row.</p></div>"
            )
        else:
            isi_thresh_ms = float(curation_cfg.get("isi_threshold_ms", 2.0))
            tpl_by_uk: dict[str, pd.DataFrame] = (
                {str(k): g.sort_values("sample_index") for k, g in templates.groupby(templates["unit_key"].astype(str), sort=False)}
                if (not templates.empty and "unit_key" in templates.columns)
                else {}
            )
            multi_mk = ("mask_key" in candidates.columns) and (candidates["mask_key"].astype(str).nunique() > 1)
            candidate_keys = set(candidates.unit_key.astype(str))
            for row in candidates.itertuples(index=False):
                uk = str(row.unit_key)
                svg = ""
                sub_t = tpl_by_uk.get(uk)
                if sub_t is not None and not sub_t.empty:
                    svg = _inline_waveform_svg(
                        sub_t["time_ms"].to_numpy(float),
                        sub_t["mean_uV"].to_numpy(float),
                        sub_t["p10_uV"].to_numpy(float),
                        sub_t["p90_uV"].to_numpy(float),
                    )
                if not svg:
                    svg = _inline_waveform_svg(np.array([]), np.array([]), np.array([]), np.array([]))
                isi_svg = _inline_isi_svg(getattr(row, "isi_hist_0_25ms_json", None), refractory_ms=isi_thresh_ms)
                snr_v = getattr(row, "snr", np.nan)
                isi_v = getattr(row, "isi_violation_fraction", np.nan)
                isi_r = getattr(row, "isi_violations_ratio", np.nan)
                pres_v = getattr(row, "presence_ratio", np.nan)
                n_sp = getattr(row, "num_spikes", 0)
                warn_html = _isi_warning_html(isi_v, isi_r)
                cur_idx = row_idx
                js_rows.append(
                    {
                        "idx": cur_idx,
                        "unit_key": uk,
                        "recording_id": rid_s,
                        "unit_id": str(row.unit_id),
                        "auto_tier": str(row.auto_tier),
                        "decision": "pending",
                        "grade": str(getattr(row, "quality_grade", "")), **review_panels.review_fields(row),
                        "note": "",
                        "high_isi": bool(warn_html),
                        "ks_mua": _sorter_label(row) == "mua",
                        "snr": float(snr_v) if np.isfinite(snr_v) else -1e9,
                        "isi_frac": float(isi_v) if np.isfinite(isi_v) else 1e9,
                        "num_spikes": int(n_sp) if np.isfinite(n_sp) else 0,
                        "quality_metrics_sha256": quality_sha,
                        "curation_policy_sha256": policy_sha,
                    }
                )
                row_idx += 1
                peak = escape(str(getattr(row, "peak_channel_id", "")))
                hdr_sub = f" [{getattr(row, 'mask_key', '')}]" if multi_mk else ""
                cards.append(
                    f'<div class="card pending" tabindex="0" data-idx="{cur_idx}" data-rec="{escape(rid_s)}" '
                    f'data-tier="{escape(str(row.auto_tier))}" data-high-isi="{1 if warn_html else 0}" onclick="setFocusCard(this)">'
                    f'<div class="hdr"><b>{escape(rid_s)} / {escape(str(row.unit_id))}{escape(hdr_sub)}</b>'
                    f'<span class="tag">{escape(str(row.auto_tier))}</span></div>'
                    f"{warn_html}{_isolation_evidence_html(row)}{review_panels.panels(row)}"
                    f'<div class="wf">{svg}</div>'
                    + (f'<div class="isi">{isi_svg}</div>' if isi_svg else "")
                    + review_panels.pair_panels(row, tpl_by_uk, candidate_keys)
                    + f'<div class="meta">{("Peak " + peak + " · ") if peak else ""}SNR={snr_v:.2f} · ISI&lt;{isi_thresh_ms:g}ms={isi_v*100:.2f}% · Pres={pres_v:.2f} · N={int(n_sp) if np.isfinite(n_sp) else 0}</div>'
                    f'<input class="note-input" type="text" placeholder="Optional note..." '
                    f'onclick="event.stopPropagation()" oninput="updateNote(this, {cur_idx})"/>'
                    f'<div class="state">PENDING</div>{review_panels.buttons(True)}'
                    f"</div>"
                )
        sections_html.append(
            f'<section data-rec="{escape(rid_s)}"><h2>{escape(rid_s)} ({len(candidates)} candidate units)</h2>'
            f'<div class="grid">{"".join(cards)}</div></section>'
        )

    rec_options_html = "".join(
        f'<option value="{escape(str(r).strip())}">Recording: {escape(str(r).strip())}</option>'
        for r in rendered_rec_ids
    )
    cohort_key_hash = canonical_json_sha256(
        {"policy_sha": policy_sha, "rows": [(r["recording_id"], r["unit_key"], r["quality_metrics_sha256"]) for r in js_rows]}
    )
    cohort_storage_key = f"ephysflow_cohort_review_v3::{cohort_key_hash[:24]}"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>EphysFlow Unified Cohort SUA Waveform Curation</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }}
.bar {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:14px 16px; margin-bottom:14px; position:sticky; top:8px; z-index:10; }}
.filters {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:16px; }}
.fbtn {{ padding:5px 12px; border:1px solid #cbd5e1; border-radius:999px; background:#fff; color:#334155; font-size:12.5px; font-weight:600; cursor:pointer; }}
.fbtn.active {{ background:#0f172a; color:#fff; border-color:#0f172a; }}
input, select {{ padding:7px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:14px; background:#fff; }}
.note-input {{ width:100%; box-sizing:border-box; margin-top:6px; padding:4px 8px; font-size:12px; border:1px solid #cbd5e1; border-radius:5px; background:#f8fafc; }}
button {{ padding:8px 16px; border:none; border-radius:6px; background:#2563eb; color:#fff; font-weight:600; cursor:pointer; }}
button.secondary {{ background:#64748b; }}
button.warn {{ background:#d97706; }}
h2 {{ font-size:16px; margin:20px 0 10px 0; border-bottom:1px solid #cbd5e1; padding-bottom:4px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(275px, 1fr)); gap:14px; }}
.card {{ background:#fff; border:2px solid #22c55e; border-radius:10px; padding:12px; cursor:pointer; transition:0.15s; outline:none; content-visibility:auto; contain-intrinsic-size:250px; }}
.card.focused {{ box-shadow:0 0 0 3px #2563eb; }}
.card.excluded {{ border-color:#ef4444; background:#fef2f2; opacity:0.85; }}
.card.empty-card {{ border-color:#94a3b8; cursor:default; }}
.hdr {{ display:flex; justify-content:space-between; font-size:13px; margin-bottom:6px; }}
.tag {{ background:#dbeafe; color:#1e40af; padding:1px 7px; border-radius:999px; font-size:11px; }}
.warn-badge {{ background:#fef3c7; color:#92400e; border:1px solid #f59e0b; border-radius:6px; padding:2px 7px; font-size:11px; font-weight:600; margin-bottom:5px; }}
.isi {{ margin-top:2px; }}
.meta {{ font-size:12px; color:#475569; margin-top:4px; }}
.state {{ margin-top:6px; font-size:12px; font-weight:700; color:#15803d; }}
.card.excluded .state {{ color:#b91c1c; }}
{review_panels.STYLE}
</style>
</head>
<body>
<h1>EphysFlow Unified Cohort SUA Waveform Curation</h1>
<p style="color:#475569;font-size:13.5px;">{review_panels.INSTRUCTIONS}</p>
{review_panels.quality_controls(js_rows)}
<div class="bar">
  <label>Reviewer: <input id="reviewer" placeholder="Required, e.g. J. Smith" oninput="scheduleSaveDraft()"/></label>
  <button onclick="exportCsv()">Export Unified curation_overrides.csv</button>

  {review_panels.PENDING_BUTTON}
  <button class="secondary" onclick="clearDraft()">Clear Local Draft</button>
  <span id="counts" style="font-size:13px;color:#334155;"></span>
  {review_panels.PENDING_STATUS}
</div>
<div class="filters">
  <button class="fbtn active" data-filter="all" onclick="applyFilter('all', this)">All</button>
  <button class="fbtn" data-filter="retain" onclick="applyFilter('retain', this)">Retain</button>
  <button class="fbtn" data-filter="excluded" onclick="applyFilter('excluded', this)">Excluded</button>
  <button class="fbtn" data-filter="strict_sua" onclick="applyFilter('strict_sua', this)">strict_sua</button>
  <button class="fbtn" data-filter="usable_responsive" onclick="applyFilter('usable_responsive', this)">usable_responsive</button>
  <button class="fbtn" data-filter="high_isi" onclick="applyFilter('high_isi', this)">⚠ High ISI (fraction &gt;2% or ratio &gt;0.5)</button>
  {_sorter_filter(js_rows)}
  {review_panels.FILTERS}
  <select id="recFilter" onchange="applyFilter(ACTIVE_FILTER)">
    <option value="__ALL__">All Recordings</option>
    {rec_options_html}
  </select>
  <input id="searchBox" type="search" placeholder="Search unit / contact / note..." oninput="applyFilter(ACTIVE_FILTER)"/>
  <select id="sortSelect" onchange="applySort()">
    <option value="default">Sort: Default</option>
    <option value="snr_desc">Sort: SNR (High→Low)</option>
    <option value="isi_asc">Sort: ISI&lt;2ms (Low→High)</option>
    <option value="spikes_desc">Sort: Spikes (High→Low)</option>
  </select>
</div>
{"".join(sections_html)}
<script>
const ROWS = {_safe_inline_json(js_rows)};
const ROW_MAP = new Map(ROWS.map(r => [r.idx, r]));
const CARD_EL_MAP = new Map();
let ALL_CARD_ELS = Array.from(document.querySelectorAll('.card[data-idx]'));
for (const el of ALL_CARD_ELS) CARD_EL_MAP.set(Number(el.dataset.idx), el);
const STORAGE_KEY = {_safe_inline_json(cohort_storage_key)};
let ACTIVE_FILTER = 'all';
let FOCUSED_IDX = null;
let SAVE_TIMER = null;
let DRAFT_CLEARED = false;
function recStorageKey(row) {{
  return `ephysflow_review_v3::${{row.recording_id}}::${{String(row.quality_metrics_sha256 || '').slice(0, 16)}}::${{String(row.curation_policy_sha256 || '').slice(0, 16)}}`;
}}
function saveDraft() {{
  if (DRAFT_CLEARED) return;
  if (SAVE_TIMER !== null) {{ clearTimeout(SAVE_TIMER); SAVE_TIMER = null; }}
  try {{
    const rev = document.getElementById('reviewer').value || '';
    const payload = {{
      reviewer: rev,
      decisions: Object.fromEntries(ROWS.map(r => [String(r.idx), r.decision])),
      notes: Object.fromEntries(ROWS.map(r => [String(r.idx), r.note || ''])),
    }};
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    const byRec = new Map();
    for (const r of ROWS) {{
      const rk = recStorageKey(r);
      if (!byRec.has(rk)) byRec.set(rk, {{ reviewer: rev, decisions: {{}}, notes: {{}} }});
      const slot = byRec.get(rk);
      slot.decisions[r.unit_key] = r.decision;
      slot.notes[r.unit_key] = r.note || '';
    }}
    for (const [rk, slot] of byRec.entries()) {{
      window.localStorage.setItem(rk, JSON.stringify(slot));
    }}
  }} catch (e) {{}}
}}
function scheduleSaveDraft() {{
  if (SAVE_TIMER !== null) clearTimeout(SAVE_TIMER);
  SAVE_TIMER = setTimeout(saveDraft, 250);
}}
function renderCardState(el, item) {{
  if (!el || !item) return;
  el.classList.toggle('pending', item.decision === 'pending');
  el.classList.toggle('excluded', item.decision === 'excluded');
  el.classList.toggle('retain', item.decision === 'retain');
  const st = el.querySelector('.state');
  if (st) st.textContent = item.decision.toUpperCase();
}}
function loadDraft() {{
  try {{
    let cohortData = null;
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw) cohortData = JSON.parse(raw);
    const recCache = new Map();
    let revLoaded = (cohortData && typeof cohortData.reviewer === 'string') ? cohortData.reviewer : '';
    for (const row of ROWS) {{
      if (row.decision === 'confirm_empty') continue;
      const k = String(row.idx);
      let dec = cohortData && cohortData.decisions ? cohortData.decisions[k] : null;
      let note = cohortData && cohortData.notes ? cohortData.notes[k] : null;
      if (dec !== 'retain' && dec !== 'excluded') {{
        const rk = recStorageKey(row);
        if (!recCache.has(rk)) {{
          const rRaw = window.localStorage.getItem(rk);
          recCache.set(rk, rRaw ? JSON.parse(rRaw) : null);
        }}
        const rData = recCache.get(rk);
        if (rData) {{
          if (!revLoaded && typeof rData.reviewer === 'string') revLoaded = rData.reviewer;
          if (rData.decisions && (rData.decisions[row.unit_key] === 'retain' || rData.decisions[row.unit_key] === 'excluded')) {{
            dec = rData.decisions[row.unit_key];
          }}
          if (rData.notes && typeof rData.notes[row.unit_key] === 'string') {{
            note = rData.notes[row.unit_key];
          }}
        }}
      }}
      if (dec === 'retain' || dec === 'excluded') row.decision = dec;
      if (typeof note === 'string') row.note = note;
      const el = CARD_EL_MAP.get(row.idx);
      if (el) {{
        renderCardState(el, row);
        const inp = el.querySelector('.note-input');
        if (inp) inp.value = row.note || '';
      }}
    }}
    if (revLoaded) document.getElementById('reviewer').value = revLoaded;
  }} catch (e) {{}}
}}
function clearDraft() {{
  if (!confirm('Clear saved review decisions and notes on this device?')) return;
  DRAFT_CLEARED = true;
  if (SAVE_TIMER !== null) {{ clearTimeout(SAVE_TIMER); SAVE_TIMER = null; }}
  window.removeEventListener('pagehide', saveDraft);
  window.removeEventListener('beforeunload', saveDraft);
  try {{
    window.localStorage.removeItem(STORAGE_KEY);
    const seen = new Set();
    for (const r of ROWS) {{
      const rk = recStorageKey(r);
      if (!seen.has(rk)) {{ seen.add(rk); window.localStorage.removeItem(rk); }}
    }}
  }} catch (e) {{}}
  location.reload();
}}
function updateCounts() {{
  let r = 0, e = 0, c = 0, hi = 0, mua = 0, keptMua = 0;
  for (const x of ROWS) {{
    if (x.decision === 'retain') r++;
    else if (x.decision === 'excluded') e++;
    else if (x.decision === 'confirm_empty') c++;
    if (x.high_isi) hi++;
    if (x.ks_mua) {{
      mua++;
      if (x.decision === 'retain') keptMua++;
    }}
  }}
  updatePendingCount(ROWS.length - r - e - c);
  document.getElementById('counts').textContent = `Total rows: ${{ROWS.length}} | Pending: ${{ROWS.length - r - e - c}} | retain: ${{r}} | excluded: ${{e}} | confirm_empty: ${{c}} | High ISI: ${{hi}}` + (mua ? ` | Retained Kilosort mua: ${{keptMua}}/${{mua}}` : '');
}}
function cardMatchesFilter(item, mode, q) {{
  let show = true;
  if (mode === 'pending') show = item.decision === 'pending';
  else if (['A','B','C'].includes(mode)) show = item.grade === mode;
  else if (mode === 'retain') show = item.decision === 'retain';
  else if (mode === 'excluded') show = item.decision === 'excluded';
  else if (mode === 'overlap') show = Boolean(item.overlap);
  else if (mode === 'wire_peak') show = Boolean(item.wire_peak);
  else if (mode === 'wire_preview') show = Boolean(item.wire_preview);
  else if (mode === 'insufficient' || mode === 'not_supported') show = item.rp === mode;
  else if (mode === 'separation') show = Boolean(item.reasons?.includes('local separation'));
  else if (mode === 'stability') show = Boolean(item.reasons?.includes('stability'));
  else if (mode === 'changed') show = previewChanged(item);
  else if (mode === 'high_isi') show = Boolean(item.high_isi);
  else if (mode === 'ks_mua') show = Boolean(item.ks_mua);
  else if (mode !== 'all') show = item.auto_tier === mode;
  if (show && q) {{
    const hay = `${{item.recording_id}} ${{item.unit_id}} ${{item.unit_key}} ${{item.peak || ''}} ${{item.note || ''}}`.toLowerCase();
    show = hay.includes(q);
  }}
  return show;
}}
function applyFilter(mode, btn) {{
  document.getElementById('pendingStatus').textContent = '';
  ACTIVE_FILTER = mode;
  refreshPreviews();
  document.querySelectorAll('.fbtn').forEach(b => b.classList.toggle('active', b.dataset.filter === mode));
  const recSel = document.getElementById('recFilter')?.value || '__ALL__';
  const q = (document.getElementById('searchBox')?.value || '').trim().toLowerCase();
  document.querySelectorAll('section[data-rec]').forEach(sec => {{
    const secRec = sec.dataset.rec;
    const recOk = (recSel === '__ALL__' || secRec === recSel);
    sec.style.display = recOk ? '' : 'none';
    if (!recOk) return;
    let visible = false;
    sec.querySelectorAll('.card[data-idx]').forEach(el => {{
      const item = ROW_MAP.get(Number(el.dataset.idx));
      if (!item) return;
      el.style.display = cardMatchesFilter(item, mode, q) ? '' : 'none';
      if (el.style.display !== 'none') visible = true;
    }});
    if ((mode !== 'all' || q) && !visible) sec.style.display = 'none';
  }});
}}
function applySort() {{
  const mode = document.getElementById('sortSelect')?.value || 'default';
  document.querySelectorAll('section[data-rec] .grid').forEach(grid => {{
    const cards = Array.from(grid.querySelectorAll('.card[data-idx]'));
    cards.sort((a, b) => {{
      const ra = ROW_MAP.get(Number(a.dataset.idx));
      const rb = ROW_MAP.get(Number(b.dataset.idx));
      if (!ra || !rb) return 0;
      if (mode === 'snr_desc') return (rb.snr - ra.snr) || (ra.idx - rb.idx);
      if (mode === 'isi_asc') return (ra.isi_frac - rb.isi_frac) || (ra.idx - rb.idx);
      if (mode === 'spikes_desc') return (rb.num_spikes - ra.num_spikes) || (ra.idx - rb.idx);
      return ra.idx - rb.idx;
    }});
    const frag = document.createDocumentFragment();
    for (const c of cards) frag.appendChild(c);
    grid.appendChild(frag);
  }});
  ALL_CARD_ELS = Array.from(document.querySelectorAll('.card[data-idx]'));
}}
{review_panels.PENDING_NAVIGATION}
function setFocusCard(el, reveal = false) {{
  if (FOCUSED_IDX !== null) {{
    const prev = CARD_EL_MAP.get(FOCUSED_IDX);
    if (prev) prev.classList.remove('focused');
  }}
  if (!el) {{ FOCUSED_IDX = null; return; }}
  el.classList.add('focused');
  FOCUSED_IDX = Number(el.dataset.idx);
  el.style.scrollMarginTop = (document.querySelector('.bar').offsetHeight + 20) + 'px';
  if (reveal) el.focus({{preventScroll: true}});
  el.scrollIntoView({{ block: reveal ? 'start' : 'nearest', behavior: reveal ? 'instant' : 'smooth' }});
}}
function setDecision(idx, dec) {{
  const item = ROW_MAP.get(idx);
  if (!item || item.decision === 'confirm_empty') return;
  const recSel = document.getElementById('recFilter')?.value || '__ALL__';
  const visBefore = (['pending','retain','excluded'].includes(ACTIVE_FILTER))
    ? ALL_CARD_ELS.filter(c => c.style.display !== 'none' && (recSel === '__ALL__' || c.dataset.rec === recSel))
    : null;
  const prevPos = visBefore ? visBefore.findIndex(c => Number(c.dataset.idx) === idx) : -1;
  item.decision = dec;
  const el = CARD_EL_MAP.get(idx);
  renderCardState(el, item);
  updateCounts();
  scheduleSaveDraft();
  if (el && ACTIVE_FILTER === 'pending' && prevPos >= 0) {{
    applyFilter('pending');
    const next = visBefore[prevPos + 1] || (prevPos > 0 ? visBefore[0] : null);
    if (!next && ROWS.some(row => row.decision === 'pending')) jumpToPending();
    else focusPending(next);
    return;
  }}
  if (el && (['retain','excluded'].includes(ACTIVE_FILTER))) {{
    const q = (document.getElementById('searchBox')?.value || '').trim().toLowerCase();
    const stillVisible = cardMatchesFilter(item, ACTIVE_FILTER, q);
    el.style.display = stillVisible ? '' : 'none';
    if (!stillVisible && FOCUSED_IDX === idx && visBefore) {{
      const nextEl = visBefore[prevPos + 1] || visBefore[prevPos - 1] || null;
      setFocusCard(nextEl);
    }}
  }}
}}
function updateNote(inp, idx) {{
  const item = ROW_MAP.get(idx);
  if (!item) return;
  item.note = inp.value || '';
  scheduleSaveDraft();
}}
document.addEventListener('keydown', ev => {{
  const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toLowerCase() : '';
  if (ev.repeat || ev.ctrlKey || ev.altKey || ev.metaKey || ['input','textarea','select'].includes(tag)) return;
  if (ev.key === 'p' || ev.key === 'P') {{
    ev.preventDefault();
    jumpToPending();
    return;
  }}
  const recSel = document.getElementById('recFilter')?.value || '__ALL__';
  const vis = ALL_CARD_ELS.filter(el => el.style.display !== 'none' && (recSel === '__ALL__' || el.dataset.rec === recSel));
  if (!vis.length) return;
  let curPos = vis.findIndex(el => Number(el.dataset.idx) === FOCUSED_IDX);
  if (ev.key === 'j' || ev.key === 'ArrowRight' || ev.key === 'ArrowDown') {{
    ev.preventDefault();
    setFocusCard(vis[Math.min(vis.length - 1, curPos + 1)]);
  }} else if (ev.key === 'k' || ev.key === 'ArrowLeft' || ev.key === 'ArrowUp') {{
    ev.preventDefault();
    setFocusCard(vis[Math.max(0, curPos <= 0 ? 0 : curPos - 1)]);
  }} else if (ev.key === 'e' || ev.key === 'E') {{
    ev.preventDefault();
    if (curPos < 0) return;
    const target = vis[curPos];
    setFocusCard(target);
    setDecision(Number(target.dataset.idx), 'excluded');
  }} else if (ev.key === 'r' || ev.key === 'R') {{
    ev.preventDefault();
    if (curPos < 0) return;
    const target = vis[curPos];
    setFocusCard(target);
    setDecision(Number(target.dataset.idx), 'retain');
  }}
}});
window.addEventListener('pagehide', saveDraft);
window.addEventListener('beforeunload', saveDraft);
function exportCsv() {{
  saveDraft();
  if (ROWS.some(row => row.decision === 'pending')) {{
    jumpToPending(true);
    return;
  }}
  const rev = document.getElementById('reviewer').value.trim();
  if (!rev) {{ alert('Please enter Reviewer name before exporting.'); return; }}
  const cols = ['unit_key','recording_id','unit_id','auto_tier','decision','reviewer','note','quality_metrics_sha256','curation_policy_sha256'];
  const lines = [cols.join(',')];
  for (const row of ROWS) {{
    const vals = [row.unit_key, row.recording_id, row.unit_id, row.auto_tier, row.decision, rev, row.note || '', row.quality_metrics_sha256, row.curation_policy_sha256];
    lines.push(vals.map(v => '"' + String(v).replaceAll('"','""') + '"').join(','));
  }}
  const blob = new Blob([lines.join('\\n') + '\\n'], {{type:'text/csv;charset=utf-8;'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'curation_overrides.csv';
  a.click();
}}
loadDraft();
refreshPreviews();
updateCounts();
</script>
</body>
</html>
"""
    out_path = deriv / "cohort_unit_review.html"
    tmp_p: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(deriv),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            fh.write(html)
            tmp_p = Path(fh.name)
        os.replace(tmp_p, out_path)
    except BaseException:
        if tmp_p is not None and tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise
    return out_path


def import_phy_curation(
    phy_dir: str | Path,
    quality_metrics_path: str | Path,
    curation_cfg: dict[str, Any],
    *,
    reviewer: str,
    recording_id: str | None = None,
) -> pd.DataFrame:
    """Convert Phy `cluster_group.tsv` (or `cluster_info.tsv`) into SHA-256-bound `curation_overrides.csv` rows.

    Enforces EphysFlow's unidirectional exclusion rule:
    - Only units in auto-eligible `retained_tiers` are included (Phy NEVER promotes auto-excluded units).
    - Phy `'good'` -> `'retain'`; `'mua'`, `'noise'`, `'unsorted'`, or missing label -> `'excluded'`.
    - Zero-candidate cohorts emit the `EMPTY_SENTINEL_KEY` `'confirm_empty'` row.
    """
    rev = str(reviewer or "").strip()
    if not rev:
        raise ReviewRefused("Phy curation import requires a non-empty reviewer identity.")
    pdir = Path(phy_dir).expanduser().resolve()
    if not pdir.is_dir():
        raise ReviewRefused(f"Phy directory does not exist: {pdir}")

    label_file: Path | None = None
    for cand_name in ("cluster_group.tsv", "cluster_info.tsv"):
        cp = pdir / cand_name
        if cp.is_file():
            label_file = cp
            break
    if label_file is None:
        if (pdir / "cluster_KSLabel.tsv").is_file():
            raise ReviewRefused(
                f"Only automatic Kilosort predictions ('cluster_KSLabel.tsv') found under {pdir}. "
                "Kilosort automatic labels are NOT accepted as human curation; curate units in Phy and save cluster_group.tsv."
            )
        raise ReviewRefused(
            f"No human Phy curation table (cluster_group.tsv / cluster_info.tsv) found under {pdir}"
        )

    phy_df = pd.read_csv(label_file, sep="\t", dtype=str, keep_default_na=False)
    id_col = next((c for c in ("cluster_id", "id", "unit_id") if c in phy_df.columns), None)
    grp_col = next((c for c in ("group", "label") if c in phy_df.columns), None)
    if id_col is None or grp_col is None:
        if "KSLabel" in phy_df.columns:
            raise ReviewRefused(
                f"Phy table {label_file.name} only contains automatic 'KSLabel' (no manual 'group' column). "
                "Save human curation decisions into the 'group' column in Phy before importing."
            )
        raise ReviewRefused(
            f"Phy table {label_file.name} missing required cluster_id/group columns (found {list(phy_df.columns)})."
        )

    phy_labels: dict[str, str] = {}
    for row in phy_df.itertuples(index=False):
        cid = str(getattr(row, id_col, "")).strip()
        lbl = str(getattr(row, grp_col, "")).strip().lower()
        if cid and lbl and lbl not in {"nan", "none"}:
            prev = phy_labels.get(cid)
            if prev is not None and prev != lbl:
                raise ReviewRefused(
                    f"Conflicting Phy labels for cluster_id {cid!r}: {prev!r} vs {lbl!r}. "
                    "Key per-channel Phy tables by unique unit_key or deduplicate cluster_id rows."
                )
            phy_labels[cid] = lbl

    qpath = Path(quality_metrics_path).expanduser().resolve()
    metrics = read_table(qpath)
    quality_sha = full_sha256(qpath)
    policy_sha = canonical_json_sha256(dict(curation_cfg))
    retained_tiers = [str(t) for t in curation_cfg.get("retained_tiers", ("strict_sua", "usable_responsive"))]

    rec_id_resolved = str(recording_id or "").strip()
    if not rec_id_resolved and not metrics.empty and "recording_id" in metrics.columns:
        rvals = [str(v).strip() for v in metrics["recording_id"].dropna().unique().tolist() if str(v).strip()]
        if len(rvals) == 1:
            rec_id_resolved = rvals[0]

    candidates = (
        metrics.loc[metrics["auto_tier"].astype(str).isin(set(retained_tiers))].copy()
        if "auto_tier" in metrics.columns
        else pd.DataFrame()
    )

    rows: list[dict[str, Any]] = []
    if candidates.empty:
        rows.append(
            {
                "unit_key": EMPTY_SENTINEL_KEY,
                "recording_id": rec_id_resolved,
                "unit_id": "",
                "auto_tier": "empty_cohort",
                "decision": "confirm_empty",
                "reviewer": rev,
                "note": f"phy:{label_file.name}:empty_cohort",
                "quality_metrics_sha256": quality_sha,
                "curation_policy_sha256": policy_sha,
            }
        )
    else:
        uid_counts = (
            metrics["unit_id"].astype(str).str.strip().value_counts().to_dict()
            if (not metrics.empty and "unit_id" in metrics.columns)
            else {}
        )
        n_mask_keys = (
            int(metrics["mask_key"].astype(str).nunique())
            if (not metrics.empty and "mask_key" in metrics.columns)
            else 1
        )
        n_matched = 0
        for row in candidates.itertuples(index=False):
            uk = str(row.unit_key).strip()
            uid = str(row.unit_id).strip()
            lbl = phy_labels.get(uk)
            if lbl is None:
                is_ambiguous_uid = (int(uid_counts.get(uid, 0)) > 1) or (n_mask_keys > 1 and uid in phy_labels)
                if is_ambiguous_uid and uid in phy_labels:
                    raise ReviewRefused(
                        f"Ambiguous Phy cluster_id {uid!r} across {n_mask_keys} sorting groups in recording {rec_id_resolved!r}. "
                        "Key multi-group Phy tables by full unique unit_key instead of bare cluster_id."
                    )
                if not is_ambiguous_uid:
                    lbl = phy_labels.get(uid)
            if lbl is None and ":" in uid:
                tail = uid.rsplit(":", 1)[-1].strip()
                if tail in phy_labels:
                    if n_mask_keys > 1:
                        raise ReviewRefused(
                            f"Ambiguous Phy cluster_id suffix {tail!r} across {n_mask_keys} sorting groups. "
                            "Key multi-group Phy tables by full unique unit_key."
                        )
                    lbl = phy_labels[tail]
            if lbl is not None:
                n_matched += 1
            else:
                lbl = "unlabeled"
            decision = "retain" if lbl == "good" else "excluded"
            rows.append(
                {
                    "unit_key": str(row.unit_key),
                    "recording_id": str(row.recording_id),
                    "unit_id": uid,
                    "auto_tier": str(row.auto_tier),
                    "decision": decision,
                    "reviewer": rev,
                    "note": f"phy:{lbl}",
                    "quality_metrics_sha256": quality_sha,
                    "curation_policy_sha256": policy_sha,
                }
            )
        if n_matched == 0:
            raise ReviewRefused(
                f"0 of {len(candidates)} candidate unit(s) in {qpath.name} matched any cluster_id in {label_file}. "
                "Verify that you pointed to the matching recording's Phy directory and that Phy cluster IDs match unit_key/unit_id."
            )
    return pd.DataFrame(rows)
