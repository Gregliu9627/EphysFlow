"""An odd-length FFT stops half a bin below the sample-rate Nyquist limit."""

import numpy as np
import pandas as pd
import pytest

from ephysflow.lfp import compute_epoch_lfp_band_power, compute_recording_lfp_products, fit_aperiodic_1f


def test_odd_welch_window_records_both_spectral_limits():
    fs = 2500.01 / 3
    n = round(2 * fs)
    assert n % 2
    data = np.random.default_rng(0).normal(size=(round(5 * fs), 1))
    inputs = dict(
        recording_id="r",
        clean_spans_by_channel={"a": [(0.0, 5.0)]},
        bands={"edge": (410, fs / 2), "low": (1, 10)},
    )
    bands, fit, _, _ = compute_recording_lfp_products(
        data, fs, ["a"], common_clean_spans=[(0.0, 5.0)], **inputs
    )
    epochs = pd.DataFrame([dict(recording_id="r", epoch_id="e", start_s=0.0, stop_s=5.0)])
    epoch = compute_epoch_lfp_band_power(data, fs, ["a"], epochs_df=epochs, **inputs)
    for frame in [bands, fit, epoch]:
        assert len(frame)
        np.testing.assert_allclose(frame.nyquist_hz, fs / 2)
        np.testing.assert_allclose(frame.spectrum_max_hz, (n // 2) * fs / n)
    for frame in [bands, epoch]:
        assert not frame.set_index("band").loc["edge", "band_fully_covered"]
        assert np.isnan(frame.set_index("band").loc["edge", "band_power"])
        assert frame.set_index("band").loc["low", "band_fully_covered"]
    sparse = fit_aperiodic_1f(np.arange(3), np.ones(3), sampling_rate_hz=5.0)
    assert sparse["nyquist_hz"] == pytest.approx(2.5)
    assert sparse["spectrum_max_hz"] == pytest.approx(2.0)


def test_locked_legacy_fft_metadata_read_only(tmp_path):
    from ephysflow.core.bundle import CanonicalEphysBundle

    bundle = object.__new__(CanonicalEphysBundle)
    bundle.derivatives = tmp_path
    tables = ["lfp_band_power", "lfp_epoch_band_power", "lfp_aperiodic"]
    paths = {k: {"relpath": k + ".parquet"} for k in tables}
    bundle._entries = {"r": {"artifacts": paths}}
    old = pd.DataFrame({"nyquist_hz": [2.], "band_power": [7.]})
    for key in tables:
        old.to_parquet(tmp_path / paths[key]["relpath"])
    pd.testing.assert_frame_equal(bundle.lfp_band_power("r"), old)
    paths["lfp_trace_1khz"] = {"relpath": "locked.npz"}
    np.savez(tmp_path / "locked.npz", fs_hz=5, raw_fs_hz=20)
    for key in tables:
        table = getattr(bundle, key)("r")
        assert table.iloc[0].to_dict() == dict(nyquist_hz=2.5, spectrum_max_hz=2., band_power=7.)
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / paths[key]["relpath"]), old)
    fresh = old.assign(nyquist_hz=2.5, spectrum_max_hz=2.)
    fresh.to_parquet(tmp_path / paths[tables[0]]["relpath"])
    pd.testing.assert_frame_equal(bundle.lfp_band_power("r"), fresh)
