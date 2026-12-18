import numpy as np

from ephysflow.sorting import _compute_isolation_metrics_by_unit


def test_local_isolation_targets_keep_all_neighbor_waveforms_and_weights():
    rng = np.random.default_rng(117)
    snippets = {str(i): rng.normal(i / 3, 1, (50 + i, 18)) for i in range(10)}
    snippets["too_short"] = rng.normal(size=(2, 18))
    background = rng.normal(size=(42, 18))
    params = dict(unit_total_spikes={"0": 1200, "7": 208}, background_total_windows=300)
    all_scores = _compute_isolation_metrics_by_unit(snippets, background, **params)
    targets = ["2", "7", "too_short"]
    subset = _compute_isolation_metrics_by_unit(snippets, background, target_uids=targets, **params)
    assert set(subset) == set(targets)
    for uid in targets:
        np.testing.assert_array_equal(subset[uid], all_scores[uid])
    assert np.isfinite(subset["2"]).all()
    assert np.isnan(subset["too_short"]).all()


def test_dense_waveforms_match_direct_svd_with_sparse_units(monkeypatch):
    from ephysflow import sorting

    rng = np.random.default_rng(119)
    samples = {str(i): rng.normal(0.2 * i, 1, (75 + i, 84)) for i in range(6)}
    samples["sparse"] = rng.normal(size=(11, 84))
    bg = rng.normal(size=(70, 84))
    direct_svd = np.linalg.svd
    calls = []

    def traced(*args, **kwargs):
        calls.append(True)
        return direct_svd(*args, **kwargs)

    def basis(x, n):
        return x @ direct_svd(x, full_matrices=False)[2][:n].T

    monkeypatch.setattr(np.linalg, "svd", traced)
    actual = sorting._compute_isolation_metrics_by_unit(samples, bg)
    assert not calls
    monkeypatch.setattr(sorting, "_isolation_pca_projection", basis)
    expected = sorting._compute_isolation_metrics_by_unit(samples, bg)
    for uid in actual:
        np.testing.assert_allclose(actual[uid], expected[uid], rtol=1e-8, atol=1e-10)


def test_rank_deficient_or_tied_waveforms_keep_direct_svd(monkeypatch):
    from ephysflow.sorting import _isolation_pca_projection

    direct_svd = np.linalg.svd
    calls = []

    def traced(*args, **kwargs):
        calls.append(True)
        return direct_svd(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", traced)
    for data in (np.tile(np.eye(64), (5, 1)), np.zeros((320, 64))):
        data -= data.mean(axis=0)
        np.testing.assert_array_equal(
            _isolation_pca_projection(data, 12), data @ direct_svd(data, full_matrices=False)[2][:12].T
        )
    assert len(calls) == 2
