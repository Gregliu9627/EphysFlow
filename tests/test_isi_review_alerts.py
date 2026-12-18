from ephysflow.review import _isi_warning_html


def test_ratio_only_alert_does_not_claim_excess_refractory_fraction():
    warning = _isi_warning_html(0.01, 0.55)
    assert "ratio 0.55" in warning and "2%" not in warning
    assert _isi_warning_html(0.02, 0.5) == ""
    assert _isi_warning_html(float("nan"), float("nan")) == ""
    assert "fraction" in _isi_warning_html(0.03, float("nan"))
    assert "ratio" in _isi_warning_html(0.03, 2.0)


def test_isi_threshold_label_has_space_and_near_cutoff_does_not_round_down():
    from ephysflow.review import _inline_isi_svg

    svg = _inline_isi_svg(str([1] * 25))
    assert 'text-anchor="middle"' in svg and "Refractory threshold 2 ms" in svg
    assert "0.5 &gt; 0.5" not in _isi_warning_html(0.01, 0.5001)
