"""Regression for SpikeInterface probe maps made from geometry-only recordings."""
import numpy as np
import pytest

from ephysflow.sorting import _ensure_kilosort_channel_groups


@pytest.mark.parametrize("supplied_groups", [None, [7, 7, 11, 11]])
def test_kilosort_group_metadata_survives_binary_cache(tmp_path, supplied_groups):
    si = pytest.importorskip("spikeinterface")
    recording = si.NumpyRecording(np.zeros((100, 4), dtype=np.float32), sampling_frequency=30000)
    coords = np.array([[0, 0], [0, 20], [250, 0], [250, 20]], dtype=float)
    recording.set_channel_locations(coords)
    if supplied_groups is not None:
        recording.set_channel_groups(supplied_groups)
    _ensure_kilosort_channel_groups(recording)
    saved = recording.save(format="binary", folder=tmp_path / "sort", n_jobs=1, progress_bar=False)
    np.testing.assert_array_equal(saved.get_channel_groups(), supplied_groups or [0] * 4)
    np.testing.assert_array_equal(saved.get_channel_locations(), coords)
