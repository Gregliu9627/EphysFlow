"""Self-contained, offline human split review. Never includes stimuli or reference assignments."""

from html import escape
import json
import numpy as np
from .pair_review import FIELDS, pair_key, digest
from .review import _safe_inline_json
from .sua_quality import lag_histogram

COLORS = ("#106da1", "#c45126")


def waveforms(rows, ids):
    d = [json.loads(r.review_evidence_json) for r in rows]
    waves = [np.asarray([info["wave"][info["channel_ids"].index(k)] for k in ids]) for info in d]
    limit = max(np.abs(w).max() for w in waves)
    t0, t1 = d[0]["t_ms"]
    height = 26 * len(ids) + 28
    lines = []
    for i, k in enumerate(ids):
        y = 13 + 26 * i
        lines.append(f'<text x="2" y="{y + 4}">{escape(k)}</text><path d="M59 {y}H320" stroke="#d7e1e6"/>')
        for wave, color in zip(waves, COLORS):
            points = " ".join(
                f"{x:.1f},{z:.1f}"
                for x, z in zip(np.linspace(59, 320, wave.shape[1]), y - 12 * wave[i] / limit)
            )
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{points}"/>')
    return (
        f'<svg viewBox="0 0 323 {height}">'
        + "".join(lines)
        + f'<text x="59" y="{height - 6}">{t0:.2g} to {t1:.2g} ms · ±{limit:.3g} µV</text></svg>'
    )


def graph(data, window_ms=None, *, ink="#31576b"):
    high = max(1, max(max(v) for v in data))
    n = len(data[0])
    body = ['<svg viewBox="0 0 300 130">']
    if window_ms == 25:
        body.append('<rect x="153.6" y="4" width="20.8" height="101" fill="#fce5c7"/>')
    for j, values in enumerate(data):
        color = ink if window_ms else COLORS[j]
        for i, value in enumerate(values):
            if value < 0:
                continue
            h = 97 * value / high
            x = 34 + i * 260 / n + j * 260 / n / len(data)
            body.append(
                f'<rect x="{x:.2f}" y="{105 - h:.2f}" width="{0.88 * 260 / n / len(data):.2f}" height="{h:.2f}" fill="{color}"><title>{value:.3g}</title></rect>'
            )
    labels = [f"−{window_ms}", "0", f"+{window_ms} ms"] if window_ms else ["0", "50%", "100%"]
    body.append(
        f'<path d="M33 5V105H295" fill="none" stroke="#7992a0"/><text x="29" y="13" text-anchor="end">{high:.3g}</text>'
    )
    for x, k, anchor in zip((34, 164, 295), labels, ("start", "middle", "end")):
        body.append(f'<text x="{x}" y="122" text-anchor="{anchor}">{k}</text>')
    return "".join(body) + "</svg>"


def rhythm(source, p, rows):
    iv = source.intervals
    clean = iv.loc[iv.mask_key.eq(p["mask_key"])]
    spans = list(zip(clean.analysis_start_s, clean.analysis_stop_s))
    sp = source.spikes
    a, b = [np.sort(sp.loc[sp.unit_key.eq(k), "time_s"].to_numpy(float)) for k in pair_key(p)]
    plots = []
    for r, train, color in zip(rows, (a, b), COLORS):
        auto = lag_histogram(train, train, spans, autocorrelation=True, bin_s=0.002)
        plots.append(f"<div><h3>#{escape(str(r.unit_id))} Autocorrelation</h3>{graph([auto], 100, ink=color)}</div>")
    cross = lag_histogram(a, b, spans, bin_s=0.002)
    plots.append(f"<div><h3>Pair cross-correlogram</h3>{graph([cross], 100)}</div>")
    return f"""<details class="rhythm"><summary>Check rhythm and alternating firing · ±100 ms auto- and cross-correlograms</summary>
    <p>2 ms bins; vertical axis shows pair counts on independent scales. Self-pairs are excluded from autocorrelograms, and all counts are computed within the same clean intervals.</p>
    <div class="charts">{"".join(plots)}</div>
    <p>If both autocorrelograms show periodic peaks while cross-correlogram peaks fall halfway between them, consider two distinct units firing in alternation along a shared rhythm. A central trough alone cannot prove a single-neuron origin.</p></details>"""


def _card(i, source, p, rows):
    rows = [rows[k] for k in pair_key(p)]
    legends = ""
    rates = []
    for r, color in zip(rows, COLORS):
        legends += f'<div style="border-color:{color}"><b style="color:{color}">#{escape(str(r.unit_id))} {escape(str(r.peak_channel_id))}</b> · Grade {escape(str(r.quality_grade))}<br>{r.num_spikes:,} spikes · {r.firing_rate_hz:.2f} Hz · SNR {r.snr:.1f}</div>'
        rates.append([v if v is not None else -1 for v in json.loads(r.review_evidence_json)["rates"]])
    flag = "Weak flanks" if p["weak_flanks"] else "Central trough"
    warning = (
        "Low flank counts cannot reliably evaluate a narrow trough. Combine spatial waveforms and temporal stability; leave pending if evidence is insufficient."
        if p["weak_flanks"]
        else "Central count is below both local-rate and flank expectations. Shared inhibition or nonstationary rates can also produce a trough."
    )
    return f"""<article id="p{i}" data-state="">
    <div class="heading"><span>{escape(source.rid)} / {escape(str(p["mask_key"]))}</span><span class="flag">{flag}</span></div>
    <div class="legend">{legends}</div>
    <div class="charts"><div><h3>Shared-contact waveforms · µV</h3>{waveforms(rows, p["shared"])}</div>
    <div><h3>Cross-correlogram · 0.5 ms bins</h3>{graph([p["ccg"]], 25)}
    <p>Within ±2 ms: <b>{p["observed"]}</b> pairs<br>Local expected {p["expected_local"]:.1f} · Flank estimate {p["expected_flank"]:.1f}</p>
    <p class="hint">{warning}</p></div>
    <div><h3>Time-binned firing rate · Hz</h3>{graph(rates)}
    <p>Pooled ISI &lt; 2 ms: <b>{p["pooled_short"]} / {p["pooled_isi"]:,}</b></p>
    <p>Multi-contact waveform cosine: <b>{p["cosine"]:.3f}</b><br>P2P footprint cosine: <b>{p["footprint"]:.3f}</b><br>Template alignment shift: {p["alignment_ms"]:+.3f} ms</p></div></div>
    {rhythm(source, p, rows)}
    <div class="choice"><strong>Pending</strong><button data-v="separate">Separate</button>
    <button data-v="merge">Merge</button><button data-v="">Reset</button>
    <input class="note" aria-label="Note {i + 1}" placeholder="Note (optional)" maxlength="600"></div></article>"""


def render(sources, target):
    cards = []
    rows = []
    for source in sources:
        lookup = {str(r.unit_key): r for r in source.metrics.itertuples()}
        for pair in source.pairs:
            cards.append(_card(len(cards), source, pair, lookup))
            rows.append([source.rid, *pair_key(pair), digest([source.source, pair])])
    payload = _safe_inline_json(dict(rows=rows, headers=FIELDS, storage="ephys-pairs-" + digest(rows)))
    target.write_text(
        PAGE.replace("/*PAYLOAD*/", payload).replace("<!--CARDS-->", "".join(cards)), encoding="utf-8"
    )


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>EphysFlow · Split review</title><style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f6;font:15px/1.6 system-ui,sans-serif;color:#153648}main{max-width:1100px;margin:auto;padding:18px}
header,article,.tools{border-radius:13px;background:white;border:1px solid #d5e1e5;padding:20px;margin-bottom:16px}
header{background:#10364b;color:white;padding:22px 26px}small{color:#a9e9db;letter-spacing:2px}h1{font-size:26px;margin:4px 0}p{margin:6px 0}header p{font-size:14px}
.tools{position:sticky;top:0;z-index:3;padding:12px 16px;box-shadow:0 3px 10px #12384a0a}
.row,.heading,.choice{display:flex;flex-wrap:wrap;align-items:center;gap:10px}.heading,.row{justify-content:space-between}
button,input{border:1px solid #a8c1c9;border-radius:7px;padding:9px;font:inherit;font-size:14px;color:inherit;background:white}
button{cursor:pointer;font-weight:600}button:hover,button:focus-visible{border-color:#006d78;box-shadow:0 0 0 2px #76d4c4}
button[aria-pressed=true],#download{background:#096758;color:white;border-color:#096758}
#message{color:#994114;font-weight:600}#message:empty{display:none}article{scroll-margin-top:125px;border-left:5px solid #e1a548}
article[data-state=merge]{border-left-color:#126693}article[data-state=separate]{border-left-color:#168073}
.flag,.hint{background:#fff4df;color:#754613;padding:5px 10px;border-radius:5px;font-size:13px}
.legend,.charts{display:grid;gap:12px;margin:14px 0}.legend{grid-template-columns:repeat(2,1fr)}
.legend div{background:#f2f6f8;border-left:3px solid;padding:8px 14px;border-radius:5px;font-size:14px}
.charts{grid-template-columns:1.15fr 1fr 1fr}.charts>div{border:1px solid #e2eaee;padding:9px 12px;border-radius:8px;font-size:14px}
svg{width:100%;font:11px system-ui;fill:#435c6a}h3{margin:0 0 7px;font-size:15px}input.note{flex:1;min-width:150px}
.choice strong{min-width:70px}details{font-size:14px;padding:8px 0 0}summary{cursor:pointer}.rhythm{padding:10px 12px;background:#eef5f7;border-radius:8px;margin-bottom:14px} .rhythm summary{font-weight:600;color:#11536b}
@media(max-width:750px){main{padding:7px}.charts,.legend{grid-template-columns:1fr}article{scroll-margin-top:215px;padding:12px}.tools{padding:8px}input{max-width:100%}h1{font-size:21px}}
</style><main><header><small>EPHYSFLOW / SPLIT REVIEW</small><h1>Possible Split Units · Pair Review</h1>
<p>Each candidate pair may reflect an over-split single neuron. Inspect every pair individually. Merging only pools raw spike times for waveform re-extraction and re-grading, after which full manual waveform review is still required.</p>
<details><summary>How to read and decide</summary><p>Blue and orange denote the two clusters; raw templates on shared contacts are plotted on a common µV scale. Sub-sample alignment is used only for similarity scoring. Cross-correlogram lag is orange minus blue, with ±2 ms shaded. Expected central counts are estimated separately from 1 s local rates and from 4–24 ms flanks. Time-binned firing rates divide recording duration into equal bins; blank bins have zero clean exposure or zero spikes.</p>
<p>Leave uncertain pairs pending to resume later in this browser. A cluster can enter at most one merge per round. Export pair_decisions.csv once complete. This page never uses stimulus conditions, downstream outcomes, or reference sortings.</p></details></header>
<div class="tools"><div class="row"><input id="reviewer" placeholder="Reviewer name" aria-label="Reviewer" maxlength="120"><strong id="status"></strong>
<button id="next">Next pending ↓</button><button id="download">Export CSV</button></div><p id="message" role="status"></p></div>
<!--CARDS--></main><script>
"use strict";
const data=/*PAYLOAD*/, by=id=>document.getElementById(id), cards=[...document.querySelectorAll("article")];
const msg=by('message'), reviewer=by('reviewer'), pending=()=>cards.filter(c=>!c.dataset.state);
function update(save=true){
 by('status').textContent=cards.length?'Reviewed '+(cards.length-pending().length)+' / '+cards.length+' · Pending '+pending().length:'No pending pairs';
 by('download').disabled=!cards.length;
 cards.forEach(c=>{
 const v=c.dataset.state;
 c.querySelector('strong').textContent=v==='separate'?'Separate':v==='merge'?'Merge':'Pending';
 c.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(!!v&&v===b.dataset.v)));
 });
 if(save)try{localStorage.setItem(data.storage,JSON.stringify({reviewer:reviewer.value,items:cards.map(c=>[c.dataset.state,c.querySelector('input').value])}));}catch(e){msg.textContent='Browser could not save draft to localStorage; keep this tab open.'}
}
function focusCard(c){c.scrollIntoView({block:'start'});c.querySelector('button').focus({preventScroll:true});}
function conflict(i){
 const keys=data.rows[i].slice(1,3);
 return cards.findIndex((c,j)=>i!==j&&c.dataset.state==='merge'&&data.rows[j][0]===data.rows[i][0]&&data.rows[j].slice(1,3).some(k=>keys.includes(k)));
}
cards.forEach((c,i)=>{
 c.querySelectorAll('button').forEach(b=>b.onclick=()=>{
 if(b.dataset.v==='merge'&&conflict(i)>=0){msg.textContent='One of these units is already marked Merge in another pair. Reset the conflicting decision first.';focusCard(cards[conflict(i)]);return;}
 msg.textContent=''; c.dataset.state=b.dataset.v;update();
 });
 c.querySelector('input').oninput=()=>update();
});
let cursor=-1;
by('next').onclick=()=>{
 const todo=pending();
 if(!todo.length){msg.textContent='No pending pairs remaining.';return;}
 const c=todo.find(c=>cards.indexOf(c)>cursor)||todo[0];cursor=cards.indexOf(c);focusCard(c);
};
reviewer.oninput=()=>update();
by('download').onclick=()=>{
 if(pending().length){msg.textContent='Resolve all pending pairs before exporting.';focusCard(pending()[0]);return;}
 if(!reviewer.value.trim()){msg.textContent='Enter reviewer name before exporting.';reviewer.focus();return;}
 const quote=v=>'"'+v.replace(/"/g,'""')+'"';
 const lines=[data.headers,...cards.map((c,i)=>[...data.rows[i],c.dataset.state,reviewer.value.trim(),c.querySelector('input').value])];
 const csv='\ufeff'+lines.map(row=>row.map(quote).join(',')).join('\r\n')+'\r\n';
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));a.download='pair_decisions.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);msg.textContent='Exported pair_decisions.csv. Run ephys apply-pairs to re-grade in a new project.';
};
try{
 const draft=JSON.parse(localStorage.getItem(data.storage));
 if(draft&&draft.items.length===cards.length){
 reviewer.value=draft.reviewer||'';
 draft.items.forEach(([v,n],i)=>{if(v==='separate'||(v==='merge'&&conflict(i)<0))cards[i].dataset.state=v;cards[i].querySelector('input').value=n;});
 msg.textContent='Restored local draft. Verify decisions before exporting.';
 }
}catch(e){}
update(false);
</script></html>"""
