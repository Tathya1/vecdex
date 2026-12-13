"""vecdex: HNSW vector search in C++20 (SIMD kernels, int8 quantization, deletes, snapshots and a
write-ahead log), with NumPy in and out.

    import numpy as np, vecdex
    index = vecdex.Index(dim=128, metric="l2", capacity=100_000)
    index.add_batch(np.random.rand(100_000, 128).astype(np.float32))
    ids, distances = index.search(query, k=10, ef=64)
"""
from ._vecdex import DurableIndex, Index

NO_ID = 2**32 - 1  # id slot with no result in batch searches
__all__ = ["Index", "DurableIndex", "NO_ID"]
__version__ = "0.1.0"
