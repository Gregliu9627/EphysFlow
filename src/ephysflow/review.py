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
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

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
EMPTY_SENTINEL_KEY = "__EMPTY_COHORT_CONFIRMATION__"


class ReviewRefused(RuntimeError):
    """Raised when manual SUA review is absent, incomplete, tampered, or stale."""


def _inline_waveform_svg(t_ms: np.ndarray, mean_uv: np.ndarray, p10: np.ndarray, p90: np.ndarray) -> str:
    if len(t_ms) < 2:
        return '<svg width="248" height="102"><text x="16" y="54" font-size="11" fill="#64748b">No waveform</text></svg>'
    w, h, pad_l, pad_r, pad_y = 248.0, 102.0, 44.0, 8.0, 10.0
    lo_raw = float(np.nanmin(p10))
    hi_raw = float(np.nanmax(p90))
    lo = min(lo_raw, 0.0)
    hi = max(hi_raw, 0.0)
    span = hi - lo if hi > lo else max(1.0, abs(hi))
    x_min, x_max = float(t_ms[0]), float(t_ms[-1])
    x_span = x_max - x_min if x_max > x_min else 1.0
    p2p_uv = float(np.nanmax(mean_uv) - np.nanmin(mean_uv)) if np.isfinite(mean_uv).any() else float("nan")

    def _y(yv: float) -> float:
        return (h - pad_y) - (h - 2.0 * pad_y) * ((yv - lo) / span)

    def _xy(ts: np.ndarray, ys: np.ndarray) -> list[str]:
        pts = []
        for tv, yv in zip(ts, ys):
            x = pad_l + (w - pad_l - pad_r) * ((float(tv) - x_min) / x_span)
            pts.append(f"{x:.1f},{_y(float(yv)):.1f}")
        return pts

    upper = _xy(t_ms, p90)
    lower = list(reversed(_xy(t_ms, p10)))
    mean_pts = _xy(t_ms, mean_uv)
    y0 = _y(0.0)
    p2p_txt = f"P2P {p2p_uv:.0f} µV" if np.isfinite(p2p_uv) else ""
    return (
        f'<svg width="248" height="102" viewBox="0 0 248 102">'
        f'<line x1="{pad_l:.1f}" y1="{y0:.1f}" x2="{w - pad_r:.1f}" y2="{y0:.1f}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,2"/>'
        f'<text x="2" y="{pad_y + 4:.1f}" font-size="9" fill="#64748b">{hi:+.0f} µV</text>'
        f'<text x="2" y="{min(h - 4, max(pad_y + 12, y0 + 3)):.1f}" font-size="9" fill="#64748b">0 µV</text>'
        f'<text x="2" y="{h - pad_y + 3:.1f}" font-size="9" fill="#64748b">{lo:+.0f} µV</text>'
        f'<polygon fill="#93c5fd" fill-opacity="0.35" points="{" ".join(upper + lower)}"/>'
        f'<polyline fill="none" stroke="#1d4ed8" stroke-width="1.8" points="{" ".join(mean_pts)}"/>'
        f'<text x="{w - pad_r:.1f}" y="{pad_y + 4:.1f}" text-anchor="end" font-size="9.5" font-weight="600" fill="#1e3a8a">{escape(p2p_txt)}</text>'
        f"</svg>"
    )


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
        fill = "#ef4444" if (i + 1) <= int(round(refractory_ms)) else "#64748b"
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1.0, bw - 1.0):.1f}" height="{bh:.1f}" fill="{fill}"/>')
    x_ref = pad_x + refractory_ms * bw
    return (
        f'<svg width="248" height="48" viewBox="0 0 248 48">'
        f'{"".join(bars)}'
        f'<line x1="{x_ref:.1f}" y1="{pad_top:.1f}" x2="{x_ref:.1f}" y2="{pad_top + plot_h:.1f}" stroke="#dc2626" stroke-width="1" stroke-dasharray="2,2"/>'
        f'<text x="{pad_x:.1f}" y="{h - 2:.1f}" font-size="8.5" fill="#64748b">ISI 0 ms</text>'
        f'<text x="{x_ref + 2:.1f}" y="{h - 2:.1f}" font-size="8.5" fill="#dc2626">{refractory_ms:g} ms</text>'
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
        if not metrics.empty and "auto_tier" in metrics.columns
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
                "note": "",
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
                    "note": "",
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
        for row in candidates.itertuples(index=False):
            uk = str(row.unit_key)
            svg = ""
            if not templates.empty and "unit_key" in templates.columns:
                sub_t = templates.loc[templates["unit_key"].astype(str) == uk].sort_values("sample_index")
                if not sub_t.empty:
                    svg = _inline_waveform_svg(
                        sub_t["time_ms"].to_numpy(float),
                        sub_t["mean_uV"].to_numpy(float),
                        sub_t["p10_uV"].to_numpy(float),
                        sub_t["p90_uV"].to_numpy(float),
                    )
            if not svg:
                svg = _inline_waveform_svg(np.array([]), np.array([]), np.array([]), np.array([]))
            isi_svg = _inline_isi_svg(getattr(row, "isi_hist_0_25ms_json", None))
            snr_v = getattr(row, "snr", np.nan)
            isi_v = getattr(row, "isi_violation_fraction", np.nan)
            isi_r = getattr(row, "isi_violations_ratio", np.nan)
            pres_v = getattr(row, "presence_ratio", np.nan)
            n_sp = getattr(row, "num_spikes", 0)
            high_isi = bool(
                (np.isfinite(isi_v) and float(isi_v) > 0.02)
                or (np.isfinite(isi_r) and float(isi_r) > 0.5)
            )
            js_rows.append(
                {
                    "unit_key": uk,
                    "recording_id": str(row.recording_id),
                    "unit_id": str(row.unit_id),
                    "auto_tier": str(row.auto_tier),
                    "decision": "retain",
                    "note": "",
                    "high_isi": high_isi,
                    "quality_metrics_sha256": quality_sha,
                    "curation_policy_sha256": policy_sha,
                }
            )
            warn_html = (
                '<div class="warn-badge">⚠ High ISI &gt; 2% — check refractory 0–2 ms bin!</div>'
                if high_isi
                else ""
            )
            cards_html.append(
                f'<div class="card retain" data-uk="{escape(uk)}" data-tier="{escape(str(row.auto_tier))}" '
                f'data-high-isi="{1 if high_isi else 0}" onclick="toggleCard(this)">'
                f'<div class="hdr"><b>{escape(str(row.recording_id))} / {escape(str(row.unit_id))}</b>'
                f'<span class="tag">{escape(str(row.auto_tier))}</span></div>'
                f"{warn_html}"
                f'<div class="wf">{svg}</div>'
                + (f'<div class="isi">{isi_svg}</div>' if isi_svg else "")
                + f'<div class="meta">SNR={snr_v:.2f} · ISI&lt;2ms={isi_v*100:.2f}% · Pres={pres_v:.2f} · N={int(n_sp)}</div>'
                f'<input class="note-input" type="text" placeholder="Optional note..." '
                f'onclick="event.stopPropagation()" oninput="updateNote(this, this.closest(\'.card\').dataset.uk)"/>'
                f'<div class="state">RETAIN (Click to toggle EXCLUDED)</div>'
                f"</div>"
            )

    download_fname = f"{rec_id_resolved}__curation_overrides.csv" if rec_id_resolved else "curation_overrides.csv"
    storage_key = f"ephysflow_review_v2::{rec_id_resolved}::{quality_sha[:16]}::{policy_sha[:16]}"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>EphysFlow Manual SUA Waveform Curation</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }}
.bar {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:14px 16px; margin-bottom:14px; position:sticky; top:8px; z-index:10; }}
.filters {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px; }}
.fbtn {{ padding:5px 12px; border:1px solid #cbd5e1; border-radius:999px; background:#fff; color:#334155; font-size:12.5px; font-weight:600; cursor:pointer; }}
.fbtn.active {{ background:#0f172a; color:#fff; border-color:#0f172a; }}
input {{ padding:7px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:14px; }}
.note-input {{ width:100%; box-sizing:border-box; margin-top:6px; padding:4px 8px; font-size:12px; border:1px solid #cbd5e1; border-radius:5px; background:#f8fafc; }}
button {{ padding:8px 16px; border:none; border-radius:6px; background:#2563eb; color:#fff; font-weight:600; cursor:pointer; }}
button.secondary {{ background:#64748b; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(275px, 1fr)); gap:14px; }}
.card {{ background:#fff; border:2px solid #22c55e; border-radius:10px; padding:12px; cursor:pointer; transition:0.15s; }}
.card.excluded {{ border-color:#ef4444; background:#fef2f2; opacity:0.85; }}
.hdr {{ display:flex; justify-content:space-between; font-size:13px; margin-bottom:6px; }}
.tag {{ background:#dbeafe; color:#1e40af; padding:1px 7px; border-radius:999px; font-size:11px; }}
.warn-badge {{ background:#fef3c7; color:#92400e; border:1px solid #f59e0b; border-radius:6px; padding:2px 7px; font-size:11px; font-weight:600; margin-bottom:5px; }}
.isi {{ margin-top:2px; }}
.meta {{ font-size:12px; color:#475569; margin-top:4px; }}
.state {{ margin-top:6px; font-size:12px; font-weight:700; color:#15803d; }}
.card.excluded .state {{ color:#b91c1c; }}
</style>
</head>
<body>
<h1>EphysFlow Manual SUA Waveform Curation</h1>
<p style="color:#475569;font-size:13.5px;">All candidate units default to <b>retain</b>; click any artifactual/noise unit card to toggle to <b>excluded</b>. Progress autosaves locally in your browser (<code>localStorage</code>). When finished, enter your Reviewer name, export <code>{escape(download_fname)}</code>, and run <code>ephys resume</code>.</p>
<div class="bar">
  <label>Reviewer: <input id="reviewer" placeholder="Required, e.g. J. Smith" oninput="saveDraft()"/></label>
  <button onclick="exportCsv()">Export {escape(download_fname)}</button>
  <button class="secondary" onclick="clearDraft()">Clear Local Draft</button>
  <span id="counts" style="font-size:13px;color:#334155;"></span>
</div>
<div class="filters">
  <button class="fbtn active" data-filter="all" onclick="applyFilter('all', this)">All</button>
  <button class="fbtn" data-filter="retain" onclick="applyFilter('retain', this)">Retain</button>
  <button class="fbtn" data-filter="excluded" onclick="applyFilter('excluded', this)">Excluded</button>
  <button class="fbtn" data-filter="strict_sua" onclick="applyFilter('strict_sua', this)">strict_sua</button>
  <button class="fbtn" data-filter="usable_responsive" onclick="applyFilter('usable_responsive', this)">usable_responsive</button>
  <button class="fbtn" data-filter="high_isi" onclick="applyFilter('high_isi', this)">⚠ High ISI (&gt;2%)</button>
</div>
<div class="grid">{"".join(cards_html)}</div>
<script>
const ROWS = {_safe_inline_json(js_rows)};
const EXPORT_NAME = {_safe_inline_json(download_fname)};
const STORAGE_KEY = {_safe_inline_json(storage_key)};
let ACTIVE_FILTER = 'all';
function saveDraft() {{
  try {{
    const payload = {{
      reviewer: document.getElementById('reviewer').value || '',
      decisions: Object.fromEntries(ROWS.map(r => [r.unit_key, r.decision])),
      notes: Object.fromEntries(ROWS.map(r => [r.unit_key, r.note || ''])),
    }};
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  }} catch (e) {{}}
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
      const el = document.querySelector(`.card[data-uk="${{CSS.escape(row.unit_key)}}"]`);
      if (el) {{
        el.classList.toggle('excluded', row.decision === 'excluded');
        el.classList.toggle('retain', row.decision === 'retain');
        el.querySelector('.state').textContent = row.decision === 'retain' ? 'RETAIN (Click to toggle EXCLUDED)' : 'EXCLUDED (Click to restore RETAIN)';
        const inp = el.querySelector('.note-input');
        if (inp) inp.value = row.note || '';
      }}
    }}
  }} catch (e) {{}}
}}
function clearDraft() {{
  try {{ window.localStorage.removeItem(STORAGE_KEY); }} catch (e) {{}}
  location.reload();
}}
function updateCounts() {{
  const r = ROWS.filter(x => x.decision === 'retain').length;
  const e = ROWS.filter(x => x.decision === 'excluded').length;
  const c = ROWS.filter(x => x.decision === 'confirm_empty').length;
  const hi = ROWS.filter(x => x.high_isi).length;
  document.getElementById('counts').textContent = `Total: ${{ROWS.length}} | retain: ${{r}} | excluded: ${{e}} | High ISI: ${{hi}}` + (c ? ` | confirm_empty: ${{c}}` : '');
}}
function applyFilter(mode, btn) {{
  ACTIVE_FILTER = mode;
  document.querySelectorAll('.fbtn').forEach(b => b.classList.toggle('active', b.dataset.filter === mode));
  document.querySelectorAll('.card[data-uk]').forEach(el => {{
    const item = ROWS.find(x => x.unit_key === el.dataset.uk);
    if (!item) return;
    let show = true;
    if (mode === 'retain') show = item.decision === 'retain';
    else if (mode === 'excluded') show = item.decision === 'excluded';
    else if (mode === 'high_isi') show = Boolean(item.high_isi);
    else if (mode !== 'all') show = item.auto_tier === mode;
    el.style.display = show ? '' : 'none';
  }});
}}
function updateNote(inp, uk) {{
  const item = ROWS.find(x => x.unit_key === uk);
  if (!item) return;
  item.note = inp.value || '';
  saveDraft();
}}
function toggleCard(el) {{
  const uk = el.dataset.uk;
  const item = ROWS.find(x => x.unit_key === uk);
  if (!item) return;
  item.decision = item.decision === 'retain' ? 'excluded' : 'retain';
  el.classList.toggle('excluded', item.decision === 'excluded');
  el.classList.toggle('retain', item.decision === 'retain');
  el.querySelector('.state').textContent = item.decision === 'retain' ? 'RETAIN (Click to toggle EXCLUDED)' : 'EXCLUDED (Click to restore RETAIN)';
  updateCounts();
  saveDraft();
  if (ACTIVE_FILTER === 'retain' || ACTIVE_FILTER === 'excluded') applyFilter(ACTIVE_FILTER);
}}
function exportCsv() {{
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
    quality_sha = full_sha256(quality_path)
    policy_sha = canonical_json_sha256(dict(curation_cfg))
    retained_tiers = [str(t) for t in curation_cfg.get("retained_tiers", ("strict_sua", "usable_responsive"))]

    candidates = (
        metrics.loc[metrics["auto_tier"].astype(str).isin(set(retained_tiers))].copy()
        if not metrics.empty and "auto_tier" in metrics.columns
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

    return {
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
    js_rows: list[dict[str, Any]] = []
    row_idx = 0
    for rid in recording_ids:
        rid_s = str(rid).strip()
        lay = RecordingLayout(deriv, rid_s, sorting_mode=sorting_mode, sorter=sorter)
        q_path = lay.sorting / AUTOMATIC_METRICS_NAME
        if not q_path.is_file():
            continue
        metrics = read_table(q_path)
        quality_sha = full_sha256(q_path)
        tpl_path = lay.sorting / "waveform_templates.parquet"
        templates = read_table(tpl_path) if tpl_path.is_file() else pd.DataFrame()
        candidates = (
            metrics.loc[metrics["auto_tier"].astype(str).isin(set(retained_tiers))].copy()
            if not metrics.empty and "auto_tier" in metrics.columns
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
            for row in candidates.itertuples(index=False):
                uk = str(row.unit_key)
                svg = ""
                if not templates.empty and "unit_key" in templates.columns:
                    sub_t = templates.loc[templates["unit_key"].astype(str) == uk].sort_values("sample_index")
                    if not sub_t.empty:
                        svg = _inline_waveform_svg(
                            sub_t["time_ms"].to_numpy(float),
                            sub_t["mean_uV"].to_numpy(float),
                            sub_t["p10_uV"].to_numpy(float),
                            sub_t["p90_uV"].to_numpy(float),
                        )
                if not svg:
                    svg = _inline_waveform_svg(np.array([]), np.array([]), np.array([]), np.array([]))
                isi_svg = _inline_isi_svg(getattr(row, "isi_hist_0_25ms_json", None))
                snr_v = getattr(row, "snr", np.nan)
                isi_v = getattr(row, "isi_violation_fraction", np.nan)
                isi_r = getattr(row, "isi_violations_ratio", np.nan)
                pres_v = getattr(row, "presence_ratio", np.nan)
                n_sp = getattr(row, "num_spikes", 0)
                high_isi = bool(
                    (np.isfinite(isi_v) and float(isi_v) > 0.02)
                    or (np.isfinite(isi_r) and float(isi_r) > 0.5)
                )
                cur_idx = row_idx
                js_rows.append(
                    {
                        "idx": cur_idx,
                        "unit_key": uk,
                        "recording_id": rid_s,
                        "unit_id": str(row.unit_id),
                        "auto_tier": str(row.auto_tier),
                        "decision": "retain",
                        "note": "",
                        "high_isi": high_isi,
                        "quality_metrics_sha256": quality_sha,
                        "curation_policy_sha256": policy_sha,
                    }
                )
                row_idx += 1
                warn_html = (
                    '<div class="warn-badge">⚠ High ISI &gt; 2% — check refractory 0–2 ms bin!</div>'
                    if high_isi
                    else ""
                )
                cards.append(
                    f'<div class="card retain" data-idx="{cur_idx}" data-tier="{escape(str(row.auto_tier))}" '
                    f'data-high-isi="{1 if high_isi else 0}" onclick="toggleCard(this)">'
                    f'<div class="hdr"><b>{escape(rid_s)} / {escape(str(row.unit_id))}</b>'
                    f'<span class="tag">{escape(str(row.auto_tier))}</span></div>'
                    f"{warn_html}"
                    f'<div class="wf">{svg}</div>'
                    + (f'<div class="isi">{isi_svg}</div>' if isi_svg else "")
                    + f'<div class="meta">SNR={snr_v:.2f} · ISI&lt;2ms={isi_v*100:.2f}% · Pres={pres_v:.2f} · N={int(n_sp)}</div>'
                    f'<input class="note-input" type="text" placeholder="Optional note..." '
                    f'onclick="event.stopPropagation()" oninput="updateNote(this, {cur_idx})"/>'
                    f'<div class="state">RETAIN (Click to toggle EXCLUDED)</div>'
                    f"</div>"
                )
        sections_html.append(
            f'<section><h2>{escape(rid_s)} ({len(candidates)} candidate units)</h2>'
            f'<div class="grid">{"".join(cards)}</div></section>'
        )

    cohort_key_hash = canonical_json_sha256(
        {"policy_sha": policy_sha, "rows": [(r["recording_id"], r["unit_key"], r["quality_metrics_sha256"]) for r in js_rows]}
    )
    cohort_storage_key = f"ephysflow_cohort_review_v2::{cohort_key_hash[:24]}"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>EphysFlow Unified Cohort SUA Waveform Curation</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }}
.bar {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:14px 16px; margin-bottom:14px; position:sticky; top:8px; z-index:10; }}
.filters {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px; }}
.fbtn {{ padding:5px 12px; border:1px solid #cbd5e1; border-radius:999px; background:#fff; color:#334155; font-size:12.5px; font-weight:600; cursor:pointer; }}
.fbtn.active {{ background:#0f172a; color:#fff; border-color:#0f172a; }}
input {{ padding:7px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:14px; }}
.note-input {{ width:100%; box-sizing:border-box; margin-top:6px; padding:4px 8px; font-size:12px; border:1px solid #cbd5e1; border-radius:5px; background:#f8fafc; }}
button {{ padding:8px 16px; border:none; border-radius:6px; background:#2563eb; color:#fff; font-weight:600; cursor:pointer; }}
button.secondary {{ background:#64748b; }}
h2 {{ font-size:16px; margin:20px 0 10px 0; border-bottom:1px solid #cbd5e1; padding-bottom:4px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(275px, 1fr)); gap:14px; }}
.card {{ background:#fff; border:2px solid #22c55e; border-radius:10px; padding:12px; cursor:pointer; transition:0.15s; }}
.card.excluded {{ border-color:#ef4444; background:#fef2f2; opacity:0.85; }}
.card.empty-card {{ border-color:#94a3b8; cursor:default; }}
.hdr {{ display:flex; justify-content:space-between; font-size:13px; margin-bottom:6px; }}
.tag {{ background:#dbeafe; color:#1e40af; padding:1px 7px; border-radius:999px; font-size:11px; }}
.warn-badge {{ background:#fef3c7; color:#92400e; border:1px solid #f59e0b; border-radius:6px; padding:2px 7px; font-size:11px; font-weight:600; margin-bottom:5px; }}
.isi {{ margin-top:2px; }}
.meta {{ font-size:12px; color:#475569; margin-top:4px; }}
.state {{ margin-top:6px; font-size:12px; font-weight:700; color:#15803d; }}
.card.excluded .state {{ color:#b91c1c; }}
</style>
</head>
<body>
<h1>EphysFlow Unified Cohort SUA Waveform Curation</h1>
<p style="color:#475569;font-size:13.5px;">Review all {len(recording_ids)} recordings in one place. Click any artifactual card to toggle to <b>excluded</b> (autosaved in <code>localStorage</code>). Enter Reviewer name, export the combined <code>curation_overrides.csv</code>, and run <code>ephys resume &lt;project&gt; --review-csv curation_overrides.csv</code>.</p>
<div class="bar">
  <label>Reviewer: <input id="reviewer" placeholder="Required, e.g. J. Smith" oninput="saveDraft()"/></label>
  <button onclick="exportCsv()">Export Unified curation_overrides.csv</button>
  <button class="secondary" onclick="clearDraft()">Clear Local Draft</button>
  <span id="counts" style="font-size:13px;color:#334155;"></span>
</div>
<div class="filters">
  <button class="fbtn active" data-filter="all" onclick="applyFilter('all', this)">All</button>
  <button class="fbtn" data-filter="retain" onclick="applyFilter('retain', this)">Retain</button>
  <button class="fbtn" data-filter="excluded" onclick="applyFilter('excluded', this)">Excluded</button>
  <button class="fbtn" data-filter="strict_sua" onclick="applyFilter('strict_sua', this)">strict_sua</button>
  <button class="fbtn" data-filter="usable_responsive" onclick="applyFilter('usable_responsive', this)">usable_responsive</button>
  <button class="fbtn" data-filter="high_isi" onclick="applyFilter('high_isi', this)">⚠ High ISI (&gt;2%)</button>
</div>
{"".join(sections_html)}
<script>
const ROWS = {_safe_inline_json(js_rows)};
const STORAGE_KEY = {_safe_inline_json(cohort_storage_key)};
let ACTIVE_FILTER = 'all';
function saveDraft() {{
  try {{
    const payload = {{
      reviewer: document.getElementById('reviewer').value || '',
      decisions: Object.fromEntries(ROWS.map(r => [String(r.idx), r.decision])),
      notes: Object.fromEntries(ROWS.map(r => [String(r.idx), r.note || ''])),
    }};
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  }} catch (e) {{}}
}}
function loadDraft() {{
  try {{
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const data = JSON.parse(raw);
    if (data && typeof data.reviewer === 'string') document.getElementById('reviewer').value = data.reviewer;
    for (const row of ROWS) {{
      if (row.decision === 'confirm_empty') continue;
      const k = String(row.idx);
      if (data.decisions && (data.decisions[k] === 'retain' || data.decisions[k] === 'excluded')) {{
        row.decision = data.decisions[k];
      }}
      if (data.notes && typeof data.notes[k] === 'string') {{
        row.note = data.notes[k];
      }}
      const el = document.querySelector(`.card[data-idx="${{row.idx}}"]`);
      if (el) {{
        el.classList.toggle('excluded', row.decision === 'excluded');
        el.classList.toggle('retain', row.decision === 'retain');
        el.querySelector('.state').textContent = row.decision === 'retain' ? 'RETAIN (Click to toggle EXCLUDED)' : 'EXCLUDED (Click to restore RETAIN)';
        const inp = el.querySelector('.note-input');
        if (inp) inp.value = row.note || '';
      }}
    }}
  }} catch (e) {{}}
}}
function clearDraft() {{
  try {{ window.localStorage.removeItem(STORAGE_KEY); }} catch (e) {{}}
  location.reload();
}}
function updateCounts() {{
  const r = ROWS.filter(x => x.decision === 'retain').length;
  const e = ROWS.filter(x => x.decision === 'excluded').length;
  const c = ROWS.filter(x => x.decision === 'confirm_empty').length;
  const hi = ROWS.filter(x => x.high_isi).length;
  document.getElementById('counts').textContent = `Total rows: ${{ROWS.length}} | retain: ${{r}} | excluded: ${{e}} | confirm_empty: ${{c}} | High ISI: ${{hi}}`;
}}
function applyFilter(mode, btn) {{
  ACTIVE_FILTER = mode;
  document.querySelectorAll('.fbtn').forEach(b => b.classList.toggle('active', b.dataset.filter === mode));
  document.querySelectorAll('.card[data-idx]').forEach(el => {{
    const idx = Number(el.dataset.idx);
    const item = ROWS.find(x => x.idx === idx);
    if (!item) return;
    let show = true;
    if (mode === 'retain') show = item.decision === 'retain';
    else if (mode === 'excluded') show = item.decision === 'excluded';
    else if (mode === 'high_isi') show = Boolean(item.high_isi);
    else if (mode !== 'all') show = item.auto_tier === mode;
    el.style.display = show ? '' : 'none';
  }});
}}
function updateNote(inp, idx) {{
  const item = ROWS.find(x => x.idx === idx);
  if (!item) return;
  item.note = inp.value || '';
  saveDraft();
}}
function toggleCard(el) {{
  const idx = Number(el.dataset.idx);
  const item = ROWS.find(x => x.idx === idx);
  if (!item || item.decision === 'confirm_empty') return;
  item.decision = item.decision === 'retain' ? 'excluded' : 'retain';
  el.classList.toggle('excluded', item.decision === 'excluded');
  el.classList.toggle('retain', item.decision === 'retain');
  el.querySelector('.state').textContent = item.decision === 'retain' ? 'RETAIN (Click to toggle EXCLUDED)' : 'EXCLUDED (Click to restore RETAIN)';
  updateCounts();
  saveDraft();
  if (ACTIVE_FILTER === 'retain' || ACTIVE_FILTER === 'excluded') applyFilter(ACTIVE_FILTER);
}}
function exportCsv() {{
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
updateCounts();
</script>
</body>
</html>
"""
    out_path = deriv / "cohort_unit_review.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path
