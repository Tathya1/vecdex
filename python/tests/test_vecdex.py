import numpy as np
import pytest

import vecdex

rng = np.random.default_rng(0)
CENTERS = rng.normal(size=(20, 32)).astype(np.float32) * 3
BASE = (CENTERS[rng.integers(0, 20, 3000)] + rng.normal(size=(3000, 32))).astype(np.float32)
QUERIES = (CENTERS[rng.integers(0, 20, 100)] + rng.normal(size=(100, 32))).astype(np.float32)


def exact(base, queries, k, alive=None):
    d = ((queries[:, None, :] - base[None, :, :]) ** 2).sum(-1)
    if alive is not None:
        d[:, ~alive] = np.inf
    return np.argsort(d, axis=1)[:, :k]


def recall(got, truth):
    return np.mean([len(set(g) & set(t)) / len(t) for g, t in zip(got, truth)])


@pytest.fixture(scope="module")
def index():
    idx = vecdex.Index(dim=32, metric="l2", capacity=len(BASE), m=12, ef_construction=100)
    for row in BASE:
        idx.add(row)
    return idx


def test_batch_search_matches_exact(index):
    ids, dists = index.search_batch(QUERIES, k=10, ef=80)
    assert ids.shape == dists.shape == (100, 10) and ids.dtype == np.uint32
    assert recall(ids, exact(BASE, QUERIES, 10)) > 0.95
    assert np.all(np.diff(dists, axis=1) >= 0)
    one_ids, one_d = index.search(QUERIES[7], k=10, ef=80)
    np.testing.assert_array_equal(one_ids, ids[7])
    np.testing.assert_array_equal(one_d, dists[7])
    # The reported distance is squared L2 to the stored vector.
    np.testing.assert_allclose(one_d[0], ((BASE[one_ids[0]] - QUERIES[7]) ** 2).sum(), rtol=1e-4)


def test_add_batch_parallel_and_padding():
    idx = vecdex.Index(32, "l2", capacity=600)
    assert idx.add_batch(BASE[:500], threads=2) == 0
    assert len(idx) == 500 and idx.stats()["nodes"] == 500
    assert idx.add_batch(BASE[500:600], threads=1) == 500
    np.testing.assert_array_equal(idx.vector(550), BASE[550])  # threads=1 keeps row order
    small = vecdex.Index(32, "l2", capacity=3)
    small.add_batch(BASE[:3])
    ids, d = small.search_batch(QUERIES[:2], k=5)
    assert (ids[:, 3:] == vecdex.NO_ID).all() and np.isinf(d[:, 3:]).all()
    with pytest.raises(ValueError):
        small.add(BASE[0])  # full
    with pytest.raises(ValueError):
        idx.add(np.zeros(31, np.float32))
    with pytest.raises(ValueError):
        vecdex.Index(4, "manhattan", capacity=1)


def test_cosine_normalises_and_float64_is_converted():
    idx = vecdex.Index(32, "cosine", capacity=100)
    idx.add_batch(BASE[:100].astype(np.float64), threads=1)
    assert abs(np.linalg.norm(idx.vector(3)) - 1) < 1e-5
    ids, d = idx.search(BASE[3] * 5.0, k=1)
    assert ids[0] == 3 and abs(d[0]) < 1e-5


def test_quantized_and_deleted(tmp_path):
    idx = vecdex.Index(32, "l2", capacity=len(BASE), m=12, ef_construction=100)
    idx.add_batch(BASE, threads=2)
    idx.quantize()
    assert idx.quantized and idx.stats()["code_bytes"] == BASE.size
    ids, _ = idx.search_quantized_batch(QUERIES, k=10, ef=80, rerank=40)
    assert recall(ids, exact(BASE, QUERIES, 10)) > 0.9
    dead = np.arange(0, len(BASE), 4)
    for i in dead:
        idx.mark_deleted(int(i))
    assert idx.deleted_count == len(dead) and idx.is_deleted(4) and not idx.is_deleted(5)
    alive = np.ones(len(BASE), bool)
    alive[dead] = False
    ids, _ = idx.search_batch(QUERIES, k=10, ef=100)
    assert not np.isin(ids, dead).any()
    assert recall(ids, exact(BASE, QUERIES, 10, alive)) > 0.95
    with pytest.raises(IndexError):
        idx.mark_deleted(len(BASE))


def test_snapshots(index, tmp_path):
    path = str(tmp_path / "i.vdx")
    index.save(path)
    want = index.search_batch(QUERIES, k=10, ef=50)
    for other in (vecdex.Index.load(path), vecdex.Index.open_mmap(path)):
        got = other.search_batch(QUERIES, k=10, ef=50)
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])
    mapped = vecdex.Index.open_mmap(path)
    assert mapped.read_only
    with pytest.raises(RuntimeError, match="read-only"):
        mapped.add(BASE[0])
    grown = vecdex.Index.load(path, capacity=len(BASE) + 1)
    assert grown.add(BASE[0]) == len(BASE)
    (tmp_path / "bad.vdx").write_bytes(b"x" * 1000)
    with pytest.raises(RuntimeError, match="bad magic"):
        vecdex.Index.load(str(tmp_path / "bad.vdx"))


def test_durable_index(tmp_path):
    d = vecdex.DurableIndex(str(tmp_path / "db"), dim=32, capacity=1000, m=8, ef_construction=50)
    for row in BASE[:300]:
        d.add(row)
    d.checkpoint()
    for row in BASE[300:400]:
        d.add(row)
    assert d.remove(10)
    assert d.last_seq == 401
    del d
    d = vecdex.DurableIndex(str(tmp_path / "db"), dim=32, capacity=1000, m=8, ef_construction=50)
    assert len(d) == 400
    assert d.recovery == {"had_snapshot": True, "snapshot_seq": 300, "replayed": 101, "skipped": 0, "torn_tail_bytes": 0}
    ids, _ = d.search(BASE[10], k=3)
    assert 10 not in ids
