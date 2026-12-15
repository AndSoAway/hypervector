"""Run with the built src/python directory on PYTHONPATH."""
import tempfile
from pathlib import Path
import numpy as np
import swighypervec as hv


def test_diskann_build_search_roundtrip():
    xb = np.random.default_rng(42).normal(size=(100, 8)).astype('float32')
    options = hv.DiskAnnIndexOptions()
    options.search_width = 100
    index = hv.IndexDiskANNFlat(8, hv.kMetricL2, options)
    index.build(xb)
    distances, labels = map(np.asarray, index.search(xb[:5], 5))
    np.testing.assert_array_equal(labels[:, 0], np.arange(5))
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / 'index.hypervec')
        hv.write_index(index, path)
        restored = hv.read_index(path)
        actual_distances, actual_labels = restored.search(xb[:5], 5)
        np.testing.assert_array_equal(labels, actual_labels)
        np.testing.assert_allclose(distances, actual_distances)
