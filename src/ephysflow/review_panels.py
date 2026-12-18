"""Self-contained evidence panels for explicit, group-blind waveform review."""

from __future__ import annotations
from html import escape
import json
import numpy as np

STYLE = """
.card.pending {border-color:#b6c4d2}
.card.pending.focused {border-color:#d97706; box-shadow:0 0 0 3px #ffbc52}
#nextPending {background:#92400e;color:white}
#nextPending:disabled {background:#e2e8f0;color:#475569;cursor:default}
#pendingStatus:not(:empty) {flex-basis:100%;font-size:13px;color:#85410e;font-weight:600}
.pending .state {color:#45576f}
.card .state {font-size:13px;letter-spacing:.04em}
.grade {padding:5px 8px;border-radius:6px;font-size:12px;background:#e7f2fa;color:#17436a;margin-bottom:6px}
.grade-A {background:#dbf4ed;color:#185951}
.grade-C {background:#ffedde;color:#8d380b}
.evidence {background:#f6f8fc;padding:6px;margin-top:8px;font-size:12px;color:#334155;cursor:default}
.evidence svg {width:100%;height:auto;display:block;background:white}
.evidence summary {cursor:pointer;font-weight:650}
.evidence p {margin:8px 0 3px}
.actions {display:flex;gap:8px;margin-top:8px}
.actions button {flex:1;font-size:12px;padding:7px}
.actions button:first-child {background:#116d5e}
.actions button:last-child {background:#a03936}
.card .hdr {gap:6px;overflow-wrap:anywhere;flex-wrap:wrap}
.grid {grid-template-columns:repeat(auto-fit,minmax(min(100%,355px),1fr))}
.card {max-width:530px}
.card .wf,.card .isi {text-align:center}
.filters {flex-wrap:wrap}
"""
INSTRUCTIONS = """<b>Pending until you choose Retain or Exclude for each candidate.</b>
Press P or use Next pending to find missed waveforms across all recordings and clear search filters.
Click to focus. Use J/K or arrows to navigate and R/E to decide. Expand evidence for spatial waveforms and stability.
A is primary, B is extended only, C is held for review only. Excluded or D units cannot enter SUA analyses.
The older strict_sua and usable_responsive labels describe screening only. A missing metric is inconclusive.
Enter your name and export the completed CSV. Drafts stay in this browser."""

PENDING_BUTTON = """<button id="nextPending" aria-keyshortcuts="p" onclick="jumpToPending()"
  title="Find a pending waveform across all recordings and clear search filters (P)">Next pending · P</button>"""
PENDING_STATUS = '<span id="pendingStatus" role="status" aria-live="polite"></span>'

# Shared by the single-recording and cohort pages. Use the current DOM sort order.
PENDING_NAVIGATION = """
function updatePendingCount(n) {
  const button = document.getElementById('nextPending');
  button.disabled = n === 0;
  button.textContent = n ? 'Next pending (' + n + ') · P' : 'Pending (0)';
  document.getElementById('pendingStatus').textContent = '';
}
function focusPending(el, blocked = false) {
  const status = document.getElementById('pendingStatus');
  if (!el) {
    setFocusCard(null);
    status.textContent = 'All candidates reviewed. Enter your reviewer name and export the CSV.';
    return;
  }
  const item = ROW_MAP.get(el.dataset.uk ?? Number(el.dataset.idx));
  status.textContent = (blocked ? 'Export paused. ' : '') +
    'Showing pending only · ' + item.recording_id + ' / Unit ' + item.unit_id +
    ' · R retain · E exclude · P next';
  setFocusCard(el, true);
}
function jumpToPending(blocked = false) {
  if (!ROWS.some(row => row.decision === 'pending')) return;
  document.getElementById('searchBox').value = '';
  const rec = document.getElementById('recFilter');
  if (rec) rec.value = '__ALL__';
  applyFilter('pending');
  const pending = ALL_CARD_ELS.filter(el => el.style.display !== 'none');
  const current = pending.findIndex(el => el.classList.contains('focused'));
  focusPending(pending[blocked ? 0 : (current + 1) % pending.length], blocked);
}
"""
FILTERS = (
    """<button class="fbtn" data-filter="pending" onclick="applyFilter('pending', this)">Pending</button>"""
    + "".join(
        f"""<button class="fbtn" data-filter="{k}" onclick="applyFilter('{k}', this)">Grade {k}</button>"""
        for k in "ABC"
    )
)


def buttons(cohort):
    key = "Number(this.closest('.card').dataset.idx)" if cohort else "this.closest('.card').dataset.uk"
    return f"""<div class="actions" onclick="event.stopPropagation()">
<button onclick="setDecision({key},'retain')">Retain · R</button>
<button onclick="setDecision({key},'excluded')">Exclude · E</button></div>"""


def _svg(body, height):
    return f'<svg viewBox="0 0 316 {height}" font-size="10" fill="#395369">{body}</svg>'


def _series(values, unit):
    vals = [x for x in values if x is not None]
    if not vals:
        return "Insufficient data"
    top = max(max(vals), 1.0e-9)
    bars = []
    for i, v in enumerate(values):
        if v is None:
            bars.append(f'<text x="{i * 31 + 10}" y="54">×</text>')
        else:
            h = 34 * v / top
            bars.append(
                f'<rect x="{i * 31 + 5}" y="{56 - h:.2f}" width="25" height="{h:.2f}" fill="#147b80"/>'
                f'<text x="{i * 31 + 17}" y="{51 - h:.2f}" text-anchor="middle">{v:.3g}</text>'
            )
    return _svg("".join(bars) + f'<text x="4" y="69">{unit} · earlier → later · × missing</text>', 73)


def _correlogram(values):
    peak = max(values)
    bars = "".join(f"M{8 + 3 * i} 51v{-44 * v / max(1, peak):.2f}" for i, v in enumerate(values) if v)
    return _svg(
        f'<rect x="146" width="24" height="51" fill="#ffe6ce"/>'
        f'<path d="{bars}" fill="none" stroke-width="2.4" stroke="#354f75"/>'
        '<path d="M158 0V51" stroke="#c15b23"/>'
        f'<text x="4" y="64">−25 ms</text><text x="60" y="64">max {peak} pairs</text>'
        '<text x="155" y="64">0</text><text x="274" y="64">+25 ms</text>',
        69,
    )


def _pca(points):
    x = np.array(points)
    xy = (x - x.min(axis=0)) / np.maximum(1.0e-10, np.ptp(x, axis=0))
    circles = []
    for i, (a, b) in enumerate(xy):
        color = "#1165c2" if i < len(x) // 2 else "#c75b21"
        circles.append(
            f'<circle cx="{10 + 296 * a:.1f}" cy="{113 - 106 * b:.1f}" r="1.9" fill="{color}" opacity=".63"/>'
        )
    return _svg("".join(circles) + '<text x="5" y="127">PC2 ↑</text><text x="265" y="127">PC1 →</text>', 132)


def _spatial(d, peak):
    x = np.array(d["wave"])
    max_abs = max(float(np.abs(x).max()), 1.0e-9)
    # Vertically stacked traces share one amplitude scale, with explicit channel IDs.
    rows = []
    for i, (cid, w) in enumerate(zip(d["channel_ids"], x)):
        y = 20 + 38 * i
        pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(np.linspace(64, 311, len(w)), y - w * 17 / max_abs))
        color = "#1165c2" if str(cid) == str(peak) else "#436a70"
        rows.append(
            f'<text x="2" y="{y + 4}">{escape(str(cid))}</text><path d="M64 {y}H311" stroke="#dbe3ec"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.5"/>'
        )
    lo, hi = d["t_ms"]
    rows.append(
        f'<text x="4" y="{38 * len(x) + 13}">±{max_abs:.3g} µV · {lo:.2f} to {hi:.2f} ms · blue = peak</text>'
    )
    return _svg("".join(rows), 38 * len(x) + 18)


def panels(row):
    if not hasattr(row, "quality_grade"):
        return ""
    d = json.loads(row.review_evidence_json)
    grade = escape(row.quality_grade)

    def num(key):
        v = getattr(row, key, np.nan)
        if v is None:
            return "n/a"
        return f"{v:.3g}" if np.isfinite(v) else "n/a"

    upper = (f"{row.rp_upper:.1%}" if row.rp_upper < 1 else "≥100%") if np.isfinite(row.rp_upper) else "n/a"
    parts = [
        f'<div class="grade grade-{grade}"><b>{grade} · {escape(row.quality_profile)}</b> · {escape(row.grade_reason)}</div>',
        f'<div class="meta">RP {escape(row.rp_status)} · Poisson model upper bound {upper} at {row.rp_confidence:.0%} confidence · target ≤{row.rp_limit:.0%}<br>'
        f"Local 5-NN purity {num('local_separation')} · active {num('active_fraction')} · amplitude fold {num('amplitude_fold')}</div>",
        '<details class="evidence" onclick="event.stopPropagation()"><summary>Spatial waveforms · ACG / CCG · time · PCA</summary>',
        f"<p>RP window {num('rp_window_ms')} ms · pairs {num('rp_pairs')} · amplitude cutoff {num('amplitude_cutoff')} · early–late similarity {num('footprint_similarity')}</p>",
    ]
    if getattr(row, "split_review_required", False):
        parts.insert(0, '<b>Pending split review · Complete split_review.html first.</b>')
    parents = json.loads(getattr(row, "merge_parents", "[]"))
    if parents:
        names = " + ".join(escape(k.rsplit("__", 1)[-1]) for k in parents)
        parts.insert(0, f'<b>Merged from {names} · re-extracted and regraded · new decision required</b>')
    if hasattr(row,"rp_min_spikes"):
        required = getattr(row, "rp_min_spikes")
        minimum = f"{int(required):,}" if required is not None and np.isfinite(required) else "n/a"
        parts.insert(2, f'<div class="meta">Clean {num("clean_duration_s")} s · '
                        f'RP minimum with zero pairs {minimum} spikes ({num("rp_min_rate_hz")} Hz) · '
                        f'censored {num("rp_censored_ms")} ms</div>')
    if "wave" in d:
        parts.extend(
            [
                _spatial(d, row.peak_channel_id),
                f"<p>Ten time bins from 0 to {d['duration']:.2f} s</p>",
                _series(d["rates"], "Rate, Hz"),
                _series(d["amplitudes"], "Sample median, µV"),
            ]
        )
    parts.extend(["<p>Autocorrelation · 0.5 ms bins · orange ±2 ms</p>", _correlogram(d["acg"])])
    if "ccg" in d:
        parts.append(f'<p>Local waveform competitor · coincidences ±0.5 ms · target {row.overlap_target:.1%} · neighbor {row.overlap_peer:.1%}</p>')
        parts.extend(
            [
                f"<p>Cross-correlation · cluster {escape(str(row.competing_unit))} minus target</p>",
                _correlogram(d["ccg"]),
                "<p>Joint PCA · blue target, orange competitor</p>",
                _pca(d["pc"]),
            ]
        )
    else:
        parts.append("<p>No comparable local cluster for CCG and PCA.</p>")
    return "".join(parts) + "</details>"


def review_fields(row):
    """Extra search/filter metadata. Never modify the grade or review decision."""
    fields = dict(peak=str(getattr(row, "peak_channel_id", "")))
    if hasattr(row, "wire_target_alert"):
        wire = json.loads(row.review_evidence_json)["wire"]
        fields.update(wire=True, overlap=bool(wire["overlaps"]), wire_peak=bool(wire["peaks"]),
                      wire_preview=bool(wire["preview"]))
    if hasattr(row, "grade_at_90"):
        fields.update(
            threshold=float(row.min_local_separation),
            overlap=bool(row.overlap_count),
            rp=str(row.rp_status),
            reasons=str(row.grade_reason),
            preview={str(k): str(getattr(row, f"grade_at_{k}")) for k in (90, 85, 80)},
        )
    return fields


def quality_controls(rows):
    if any(r.get("wire") for r in rows):
        return """
<div class="np-tools"><b>Microwire evidence</b> · Shared spectral peaks are recording-level warnings.
Expand the card to compare other contacts. Previews never replace original waveforms or decisions.
<div class="filters">
<button class="fbtn" data-filter="overlap" onclick="applyFilter('overlap')">Cross-contact matches</button>
<button class="fbtn" data-filter="wire_peak" onclick="applyFilter('wire_peak')">Shared peak</button>
<button class="fbtn" data-filter="wire_preview" onclick="applyFilter('wire_preview')">Phase preview</button>
</div></div>"""
    if not any("preview" in r for r in rows):
        return ""
    thresholds = sorted({r["threshold"] for r in rows if "preview" in r})
    current = ", ".join(f"{v:.2f}" if round(v,2)==v else str(v) for v in thresholds)
    return ("""
<div class="np-tools">
<div><b>Neuropixels evidence</b> · Configured local purity ≥ """ + current + """ · Previews leave grades, decisions and CSV unchanged.</div>
<div class="filters">
<button class="fbtn" data-filter="overlap" onclick="applyFilter('overlap')">Overlapping spikes</button>
<button class="fbtn" data-filter="insufficient" onclick="applyFilter('insufficient')">RP insufficient</button>
<button class="fbtn" data-filter="not_supported" onclick="applyFilter('not_supported')">RP not supported</button>
<button class="fbtn" data-filter="separation" onclick="applyFilter('separation')">Local purity</button>
<button class="fbtn" data-filter="stability" onclick="applyFilter('stability')">Stability</button>
<label>Preview local purity ≥ <select id="previewCutoff" onchange="applyFilter(ACTIVE_FILTER)">
<option value="90">0.90</option><option value="85">0.85</option><option value="80">0.80</option>
</select></label>
<button class="fbtn" data-filter="changed" onclick="applyFilter('changed')">Grade changes</button>
</div><span id="npCounts" role="status"></span>
</div>""")


STYLE += """
.np-tools {border:1px solid #bdd4de;background:#f0f8fa;padding:12px;border-radius:10px;
           font-size:13px;line-height:1.55;margin:10px 0}
.np-tools .filters {margin:7px 0}
.np-tools #npCounts {color:#14576b;font-weight:600}
.np-pair {background:#fff4e8;border:1px solid #fac89e;color:#783a15;border-radius:7px;
          padding:8px;margin:6px 0;font-size:12px;line-height:1.5}
.np-pair button {font-size:12px;margin-top:4px;padding:5px 9px;background:#8a401d}
.np-pair svg {width:100%;background:#fff;display:block;margin:5px 0}
.np-preview:not(:empty) {padding:4px 6px;background:#ede9fe;color:#553591;font-size:12px}
"""

PENDING_NAVIGATION += """
function previewChanged(row) {
  const threshold = document.getElementById('previewCutoff')?.value;
  return Boolean(row.preview && row.preview[threshold] !== row.grade);
}
function refreshPreviews() {
  const counter = document.getElementById('npCounts');
  if (!counter) return;
  const threshold = document.getElementById('previewCutoff').value;
  const rec = document.getElementById('recFilter')?.value || '__ALL__';
  const units = ROWS.filter(r => r.preview && (rec === '__ALL__' || r.recording_id === rec));
  const count = fn => units.filter(fn).length;
  counter.textContent = 'Before manual decisions · selected recordings · ' + units.length +
    ' candidates · ' + count(r => r.overlap) + ' with overlap · ' +
    count(r => r.rp === 'insufficient') + ' with insufficient RP evidence · A ' +
    count(r => r.grade === 'A') + ' → ' + count(r => r.preview[threshold] === 'A') +
    ' (' + count(previewChanged) + ' changed)';
  for (const el of ALL_CARD_ELS) {
    const item = ROW_MAP.get(el.dataset.uk ?? Number(el.dataset.idx));
    const box = el.querySelector('.np-preview');
    if (box && item?.preview) box.textContent = previewChanged(item) ?
      'Preview at ' + (Number(threshold)/100).toFixed(2) + ' only · ' + item.grade + ' → ' + item.preview[threshold] : '';
  }
}
function focusPeer(button) {
  const target = ALL_CARD_ELS.find(el => {
    const item = ROW_MAP.get(el.dataset.uk ?? Number(el.dataset.idx));
    return item && item.unit_key === button.dataset.peer && item.recording_id === button.dataset.recording;
  });
  if (!target) return;
  document.getElementById('searchBox').value = '';
  const rec = document.getElementById('recFilter');
  if (rec) rec.value = button.dataset.recording;
  applyFilter('overlap');
  setFocusCard(target, true);
}
"""


def _compare_waveforms(left, right):
    """Show the two peak-channel templates on identical axes without realignment."""
    if left is None or right is None or left.empty or right.empty:
        return "<p>Paired waveforms unavailable</p>"
    series = [(g.time_ms.to_numpy(float), g.mean_uV.to_numpy(float)) for g in (left, right)]
    if not all(np.isfinite(v).all() for pair in series for v in pair):
        return "<p>Paired waveforms unavailable</p>"
    lo = min(x.min() for x, _ in series)
    hi = max(x.max() for x, _ in series)
    limit = max(np.abs(y).max() for _, y in series)
    if hi <= lo or limit <= 0:
        return "<p>Paired waveforms unavailable</p>"
    paths = []
    for (t, y), offset, color in zip(series, (6, 166), ("#1165c2", "#b8501b")):
        x = offset + 144 * (t-lo)/(hi-lo)
        points = " ".join(f"{a:.1f},{b:.1f}" for a,b in zip(x, 35 - 31*y/limit))
        paths.append(f'<path d="M{offset} 35h144" stroke="#cfdae3"/>'
                     f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="1.6"/>')
    return _svg("".join(paths)+f'<text x="6" y="79">Target</text><text x="166" y="79">Peer</text>'
                f'<text x="6" y="93">Shared scale ±{limit:.3g} µV · {lo:.2f} to {hi:.2f} ms</text>',98)


def pair_panels(row, templates, candidate_keys):
    wire = hasattr(row, "wire_target_alert")
    if not wire and not hasattr(row, "grade_at_90"):
        return ""
    evidence = json.loads(row.review_evidence_json)
    source = evidence["wire"] if wire else evidence
    out = [_wire_panel(source) if wire else '<div class="np-preview"></div>']
    if not source.get("overlaps"):
        return out[0]
    if wire:
        out.append(f'<details class="evidence" onclick="event.stopPropagation()"><summary>'
                   f'Cross-contact matches · {len(source["overlaps"])} peers</summary>'
                   '<p>One-to-one on shared clean time. ≥50% of target and at least twice the largest '
                   'shift count limits the target to C and an asymmetric peer to B.</p>')
    for pair in source["overlaps"]:
        h, n, m = pair["hits"], pair["n"], pair["n_peer"]
        peer = str(pair["key"])
        action = (f'<button type="button" data-peer="{escape(peer)}" '
                  f'data-recording="{escape(str(row.recording_id))}" onclick="focusPeer(this)">View peer →</button>'
                  if peer in candidate_keys else "Peer outside review roster")
        timing = "±0.1 ms" if wire else "±0.5 ms"
        control = "8 circular shifts ±20.5–79.5 ms" if wire else "8 shifts ±20–80 ms"
        extra = ""
        if wire:
            verdict = "above controls" if pair["above_shifts"] else "also seen at control lags"
            extra = f'<br>{pair["duration"]:.2f} s shared · {verdict}'
        label = f'Overlap {timing} · peer #{escape(pair["unit_id"])} · {escape(pair["peak"])}'
        fractions = f'Target {h}/{n} ({h/n:.1%}) · peer {h}/{m} ({h/m:.1%})'
        caption = f"<b>{label}</b><br>{fractions}<br>"
        end = ""
        if wire:
            opened = " open" if pair is source["overlaps"][0] else ""
            caption = f"<details{opened}><summary>{label}<br>{fractions}</summary>"
            end = "</details>"
        out.append(
            '<div class="np-pair" onclick="event.stopPropagation()">' + caption
            + f'{control} · median {pair["shift_median"]:g} · max {pair["shift_max"]}{extra}'
            + _compare_waveforms(templates.get(str(row.unit_key)), templates.get(peer))
            + 'Review both trains. Coincidence alone cannot identify a neuron.<br>' + action + end + '</div>'
        )
    return "".join(out) + ("</details>" if wire else "")


def _wire_panel(d):
    """The diagnostic uses the same simultaneous snippets for all three curves."""
    title = escape(d["status"])
    if not d["peaks"]:
        return f'<div class="meta">Raw WB · {title} · {d["windows"]} clean windows</div>'
    top = d["peaks"][0]
    rows = [f'<details class="evidence" onclick="event.stopPropagation()"><summary>'
            f'Raw WB · shared peak {top["hz"]:.0f} Hz · {d["n_contacts"]} contacts</summary>',
            f'<p>Recording-wide · {d["windows"]} clean 1 s windows. '
            'Median prominence and pairwise magnitude-squared coherence</p>']
    time = np.asarray(d["sampled_s"])
    x = 10 + 294 * (time-time[0]) / max(time[-1]-time[0],1.)
    for i, peak in enumerate(d["peaks"]):
        opened = " open" if i == 0 else ""
        rows.append(f'<details{opened}><summary>{peak["hz"]:.1f} Hz · {peak["db"]:.1f} dB · '
                    f'{peak["coherence"]:.4f}</summary>')
        rms = np.asarray(peak["rms"])
        dots = "".join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="1.4" fill="#b65526"/>'
                       for a,b in zip(x,48-40*rms/max(max(rms),1e-9)))
        rows.append(_svg(f'{dots}<path d="M8 48H308" stroke="#8595a3"/>'
                         f'<text x="8" y="61">{time[0]:g} s</text>'
                         f'<text x="158" y="61" text-anchor="middle">0–{max(rms):.2f} µV RMS</text>'
                         f'<text x="308" y="61" text-anchor="end">{time[-1]:g} s</text>',66))
        rows.append("</details>")
    rows.append('<p>Each peak ±100 Hz · median across contacts · sampled windows. '
                'Shared energy can include neural signals.</p>')
    preview = d["preview"]
    if not preview:
        reason = "fewer than 20 matched snippets or weak transfer" if d["status"]=="shared peak" else title
        rows.append(f"<p>Preview unavailable · {reason}</p>")
    else:
        paths = []
        waves = [np.asarray(preview[k]) for k in ("original", "predicted", "residual")]
        limit = max(np.abs(waves).max(),1e-9)
        for v, color, dash in zip(waves, ("#17374d","#b65526","#007d70"), ("none","3 2","none")):
            points = " ".join(f"{a:.2f},{b:.2f}" for a,b in zip(np.linspace(8,308,len(v)),70-v*64/limit))
            paths.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                         f'stroke-width="1.5" stroke-dasharray="{dash}"/>')
        rows.append(_svg('<path d="M8 70H308" stroke="#d0d9e1"/>'+"".join(paths)
                         + f'<text x="8" y="147">{preview["start_ms"]:.2g} ms</text>'
                         f'<text x="158" y="147" text-anchor="middle">±{limit:.3g} µV</text>'
                         f'<text x="308" y="147" text-anchor="end">{preview["stop_ms"]:.2g} ms</text>',152))
        rows.append(f'<b style="color:#17374d">Original</b> · <b style="color:#b65526">Predicted</b> · '
                    f'<b style="color:#007d70">Residual</b> · {preview["n"]} matched snippets'
                    f'<p>Flank amplitude {preview["original_uV"]:.2f} → {preview["residual_uV"]:.2f} µV '
                    f'· shifted control {preview["shifted_uV"]:.2f} µV</p>'
                    '<p>Prediction uses other contacts and gains from the opposite half. '
                    'This subset may differ from the main template. Residuals cannot establish unit identity.</p>')
    return "".join(rows)+"</details>"
