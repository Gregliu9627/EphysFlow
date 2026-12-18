"""Automatic sorter labels must remain evidence, never promotion or exclusion rules."""

import json
import re
import shutil
import subprocess

import pandas as pd
import pytest

from ephysflow.cli_human.reports import _retention_evidence
from ephysflow.paths import AUTOMATIC_METRICS_NAME, RecordingLayout
from ephysflow.review import export_unit_review, generate_cohort_review_html
from ephysflow.sorting import _kilosort_screening_labels


def test_sorter_evidence_noncontiguous_ids_and_missing_labels():
    class Extractor:
        def get_property_keys(self):
            return ["KSLabel"]

        def get_property(self, key):
            assert key == "KSLabel"
            return [" MUA ", None, "good"]

        def get_unit_ids(self):
            return [99, 51, 4]

    assert _kilosort_screening_labels(object()) == {}
    sorter = Extractor()
    assert _kilosort_screening_labels(sorter) == {"99": "mua", "4": "good"}
    sorter.get_unit_ids = lambda: [4, 4, 5]
    with pytest.raises(ValueError, match="unambiguously"):
        _kilosort_screening_labels(sorter)


def _quality():
    return pd.DataFrame({
        "unit_key": ["rec_g_99", "rec_g_4", "rec_g_6"], "recording_id": "rec", "unit_id": ["99", "4", "6"],
        "auto_tier": ["usable_responsive", "strict_sua", "excluded"], "kilosort_label": ["mua", "good", "good"],
        "isolation_distance": [17.6, 30, 40], "l_ratio": [.112, .003, .1],
        "isi_violation_fraction": [.01, .02, .1], "isi_violations_ratio": [.60, .50, 2.0],
    })


def test_review_cards_in_both_views_preserve_eligibility(tmp_path):
    opts = dict(sorting_mode="grouped", sorter="kilosort4")
    path = RecordingLayout(tmp_path, "rec", **opts).sorting / AUTOMATIC_METRICS_NAME
    path.parent.mkdir(parents=True)
    _quality().to_parquet(path)
    export_unit_review(review_dir=tmp_path, quality_metrics_path=path, waveform_templates_path=None, curation_cfg={})
    cohort = generate_cohort_review_html(tmp_path, ["rec"], **opts, curation_cfg={})
    for file in (tmp_path / "unit_review.html", cohort):
        html = file.read_text(encoding="utf-8")
        assert 'data-filter="ks_mua"' in html and "Kilosort automatic label · mua" in html
        assert "Isolation distance 17.6 · L-ratio 0.112" in html
        rows = json.loads(re.search(r"const ROWS = (.*);", html).group(1))
        assert {x["unit_id"]: (x["ks_mua"], x["high_isi"]) for x in rows} == {
            "99": (True, True), "4": (False, False)}
        assert all(x["decision"] == "pending" for x in rows)
        assert 'id="nextPending"' in html and 'id="pendingStatus"' in html
        assert "jumpToPending(true)" in html


def test_pending_shortcut_and_export_find_hidden_waveforms(tmp_path):
    """Exercise real DOM focus and filtering only on synthetic test cards."""
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        pytest.skip("Headless Chrome unavailable")
    opts = dict(sorting_mode="grouped", sorter="kilosort4")
    for rid in ["rec", "other", "empty"]:
        path = RecordingLayout(tmp_path, rid, **opts).sorting / AUTOMATIC_METRICS_NAME
        path.parent.mkdir(parents=True)
        q = _quality()
        q["recording_id"] = rid
        q["unit_key"] = rid + "_" + q.unit_id
        if rid == "empty":
            q["auto_tier"] = "excluded"
        q.to_parquet(path)
        if rid == "rec":
            export_unit_review(review_dir=tmp_path, quality_metrics_path=path,
                               waveform_templates_path=None, curation_cfg={})
    cohort = generate_cohort_review_html(tmp_path, ["rec", "empty", "other"], **opts, curation_cfg={})
    probe = """<script>
    const check = (ok, msg) => { if (!ok) throw new Error(msg); };
    const press = (key, target = document) =>
      target.dispatchEvent(new KeyboardEvent('keydown', {key, bubbles: true}));
    try {
      let downloads = 0;
      HTMLAnchorElement.prototype.click = () => downloads++;
      window.alert = msg => {throw new Error(msg)};
      const button = document.getElementById('nextPending');
      const search = document.getElementById('searchBox');
      const rec = document.getElementById('recFilter');
      const status = document.getElementById('pendingStatus');
      const original = JSON.stringify(ROWS);
      press('p', search);
      check(ACTIVE_FILTER === 'all', 'typing p');
      search.value = 'nothing';
      applyFilter('excluded');
      press('p');
      check(document.activeElement === ALL_CARD_ELS[0], 'keyboard reveal');
      button.click();
      check(document.activeElement === ALL_CARD_ELS[1], 'next button');
      check(JSON.stringify(ROWS) === original, 'navigation changed a decision');
      const note = ALL_CARD_ELS[0].querySelector('.note-input');
      note.value = 'saved';
      note.dispatchEvent(new Event('input'));
      press('e');
      check(document.activeElement === (ALL_CARD_ELS[2] || ALL_CARD_ELS[0]), 'auto advance');
      const missed = rec ? ALL_CARD_ELS.at(-1) : ALL_CARD_ELS[0];
      for (const el of ALL_CARD_ELS) {
        if (el !== missed && el.classList.contains('pending')) el.querySelector('.actions button').click();
      }
      if (rec) rec.value = 'rec';
      search.value = 'nothing';
      applyFilter('retain');
      const before = JSON.stringify(ROWS);
      exportCsv();
      check(!downloads && JSON.stringify(ROWS) === before, 'premature export');
      check(!search.value && (!rec || rec.value === '__ALL__'), 'reset filters');
      check(ALL_CARD_ELS.filter(el => el.getClientRects().length).length === 1, 'one visible');
      check(document.activeElement === missed && missed.matches('.focused.pending'), 'missed target');
      check(status.textContent.includes('Export paused') && note.value === 'saved', 'status and notes');
      check(JSON.parse(localStorage.getItem(STORAGE_KEY)).notes[rec ? 0 : 'rec_99'] === 'saved', 'draft');
      press('r');
      check(button.disabled && status.textContent.includes('All candidates reviewed'), 'completion');
      check(!downloads && ROWS.every(row => row.decision !== 'pending'), 'no auto export');
      if (rec) check(ROWS.some(row => row.decision === 'confirm_empty'), 'empty sentinel');
      document.body.dataset.test = 'passed';
    } catch (err) {document.body.dataset.test = err.message}
    </script>"""
    for view in (tmp_path / "unit_review.html", cohort):
        view.write_text(view.read_text().replace("</body>", probe + "</body>"))
        result = subprocess.run(
            [chrome, "--headless", "--disable-gpu", "--disable-background-networking",
             "--no-first-run", "--disable-sync", "--dump-dom",
             f"--user-data-dir={tmp_path / view.stem}", view.as_uri()],
            capture_output=True, text=True, timeout=60, check=True,
        )
        flag = re.search(r'<body data-test="([^"]*)"', result.stdout)
        assert flag and flag.group(1) == "passed", (view.name, flag and flag.group(1))


def test_locked_report_only_counts_available_evidence(tmp_path):
    q = _quality().iloc[:2].copy()
    recs = {"rec": {"artifacts": {"curated_units": {"relpath": "units.parquet"}}}}
    path = tmp_path / "units.parquet"
    q.to_parquet(path)
    table, text = _retention_evidence(tmp_path, recs, True)
    assert "strict_sua 1, usable_responsive 1, High ISI 1, Kilosort mua 1" in text
    assert "rec" in table
    q.drop(columns=["kilosort_label"]).to_parquet(path)
    assert "Kilosort mua unavailable" in _retention_evidence(tmp_path, recs, True)[1]
    assert _retention_evidence(tmp_path, recs, False)[0] == ""
