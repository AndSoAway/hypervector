"""Exercise the migrated indexes through the compiled Python extension."""
import numpy as np
import pytest

hypervec = pytest.importorskip("hypervec")


def test_lsh_exhaustive_search_and_reload(tmp_path):
    data = np.random.default_rng(42).normal(size=(128, 32)).astype(np.float32)
    options = hypervec.LSHIndexOptions()
    options.table_count = 4
    options.bits_per_table = 1
    options.probe_count = 2
    index = hypervec.IndexLSH(32, hypervec.kMetricInnerProduct, options)
    index.add(data)
    exact = hypervec.IndexFlatIP(32)
    exact.add(data)
    expected_distances, expected_ids = exact.search(data[:5], 7)
    for hits in (1, 2, 4):
        distances, ids = index.search_with_params(
            data[:5], 7, {"min_table_hits": hits, "use_score_filter": True}
        )
        np.testing.assert_array_equal(ids, expected_ids)
        np.testing.assert_allclose(distances, expected_distances, rtol=1e-5)
    with pytest.raises(OverflowError):
        index.search_with_params(data[:5], 7, {"candidate_limit": -1})
    path = str(tmp_path / "lsh.index")
    hypervec.write_index(index, path)
    restored = hypervec.read_index(path)
    distances, ids = restored.search(data[:5], 7)
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_allclose(distances, expected_distances, rtol=1e-5)


def test_opq_training_search_and_reload(tmp_path):
    data = np.random.default_rng(7).normal(size=(128, 8)).astype(np.float32)
    index = hypervec.make_opq_index(8, 4, 2, 4, 2, 5)
    assert not index.is_trained
    index.train(data)
    index.add(data)
    assert index.n_total == 128
    expected_distances, expected_ids = index.search_with_params(data[:5], 5, {"nprobe": 4})
    assert np.all(np.asarray(expected_ids) >= 0)
    path = str(tmp_path / "opq.index")
    hypervec.write_index(index, path)
    restored = hypervec.read_index(path)
    distances, ids = restored.search_with_params(data[:5], 5, {"nprobe": 4})
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(distances, expected_distances)
    restored.add(data[:1])
    assert restored.n_total == 129
