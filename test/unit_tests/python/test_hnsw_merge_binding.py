"""Keep the existing Python HNSW contracts while exposing the merged builder."""
import numpy as np
import pytest

hv = pytest.importorskip("hypervec")


@pytest.mark.parametrize("threads", [0, 1, 4])
@pytest.mark.parametrize("metric", [hv.kMetricL2, hv.kMetricInnerProduct])
def test_hnsw_append_and_legacy_scores(tmp_path, threads, metric):
    data = np.random.default_rng(19).normal(size=(128, 8)).astype(np.float32)
    index = hv.IndexHNSWFlat(8, 8, metric)
    assert index.build_threads == 0
    index.build_threads = threads
    index.add(data[:64])
    index.add(data[64:])
    assert index.n_total == 128
    exact = hv.IndexFlatL2(8) if metric == hv.kMetricL2 else hv.IndexFlatIP(8)
    exact.add(data)
    expected_distances, expected_ids = exact.search(data[:5], 7)
    distances, ids = index.search_with_params(data[:5], 7, {"ef_search": 256})
    np.testing.assert_array_equal(ids, expected_ids)
    expected_distances = np.asarray(expected_distances)
    if metric == hv.kMetricInnerProduct:
        expected_distances = -expected_distances
    np.testing.assert_allclose(distances, expected_distances, rtol=1e-5, atol=1e-6)
    path = str(tmp_path / "hnsw.index")
    hv.write_index(index, path)
    restored = hv.read_index(path)
    actual_distances, actual_ids = restored.search_with_params(data[:5], 7, {"ef_search": 256})
    np.testing.assert_array_equal(actual_ids, ids)
    np.testing.assert_allclose(actual_distances, distances, rtol=1e-6, atol=1e-6)
    restored.add(data[:1])
    assert restored.n_total == 129
