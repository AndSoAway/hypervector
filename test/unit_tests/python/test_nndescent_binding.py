"""NNDescent batch build, query scheduling, and persisted state."""
import numpy as np
import pytest

hv = pytest.importorskip("hypervec")


@pytest.mark.parametrize("metric", [hv.kMetricL2, hv.kMetricInnerProduct])
def test_nndescent_build_search_reload_and_rebuild(tmp_path, metric):
    data = np.random.default_rng(321).normal(size=(32, 4)).astype(np.float32)
    options = hv.NNDescentIndexOptions()
    options.max_degree = 31
    options.ef_search = 64
    options.nn_descent_iterations = 4
    options.build_threads = 2
    index = hv.IndexNNDescentFlat(4, metric, options)
    index.build(data)
    exact = hv.IndexFlatL2(4) if metric == hv.kMetricL2 else hv.IndexFlatIP(4)
    exact.add(data)
    expected_distances, expected_ids = exact.search(data[:7], 5)
    distances, ids = index.search_with_params(data[:7], 5, {"check_relative_distance": False})
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_allclose(distances, expected_distances, rtol=1e-5, atol=1e-6)
    with pytest.raises(RuntimeError):
        index.add(data[:1])
    path = str(tmp_path / "nndescent.index")
    hv.write_index(index, path)
    restored = hv.read_index(path)
    actual_distances, actual_ids = restored.search(data[:7], 5)
    np.testing.assert_array_equal(actual_ids, ids)
    np.testing.assert_allclose(actual_distances, distances, rtol=1e-6, atol=1e-6)
    restored.Reset()
    restored.build(data[:16])
    assert restored.n_total == 16
