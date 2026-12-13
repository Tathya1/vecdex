#!/usr/bin/env python3
"""Converts an ANN-Benchmarks HDF5 file (e.g. glove-100-angular.hdf5, sift-128-euclidean.hdf5) into
base.fvecs, query.fvecs and gt.ivecs for `vecdex bench`, and prints the metric to pass.

    pip install h5py numpy
    python3 tools/hdf5_to_vecs.py glove-100-angular.hdf5 data/glove100
"""
import os
import sys

import h5py
import numpy as np


def write_vecs(path, m, dtype):
    m = np.ascontiguousarray(m, dtype=dtype)
    n, d = m.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = m.view(np.int32)
    out.tofile(path)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    with h5py.File(src, "r") as f:
        metric = {"euclidean": "l2", "angular": "cosine", "dot": "ip"}[f.attrs["distance"]]
        write_vecs(os.path.join(dst, "base.fvecs"), f["train"][:], np.float32)
        write_vecs(os.path.join(dst, "query.fvecs"), f["test"][:], np.float32)
        write_vecs(os.path.join(dst, "gt.ivecs"), f["neighbors"][:], np.int32)
        print(f"{src}: {f['train'].shape[0]} base x {f['train'].shape[1]} dims, "
              f"{f['test'].shape[0]} queries, metric={metric}")


if __name__ == "__main__":
    main()
