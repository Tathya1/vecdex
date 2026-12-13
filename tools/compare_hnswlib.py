#!/usr/bin/env python3
"""Recall of hnswlib on the same files and parameters as a vecdex run, as a reference point.

    pip install hnswlib numpy
    python3 tools/compare_hnswlib.py --base base.fvecs --queries q.fvecs --truth gt.ivecs \
        --metric l2 --m 16 --ef-construction 100 --ef 10 64 256

--threads sets the search threads; --build-threads (default: --threads) the threads for add_items.
--index-size-dir saves the index there, prints the file size (hnswlib's level-0 block, upper-level
links and header; the in-memory index also has a label map, per-element locks and visited lists) and
deletes the file.
"""
import argparse
import importlib.metadata
import os
import time

import hnswlib
import numpy as np


def read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    dim = raw[0]
    rows = raw.reshape(-1, dim + 1)[:, 1:]
    return rows.view(dtype).copy() if dtype == np.float32 else rows.copy()


def hnswlib_version():
    try:
        return importlib.metadata.version("hnswlib")
    except importlib.metadata.PackageNotFoundError:
        return "unknown version"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--metric", default="l2", choices=["l2", "ip", "cosine"])
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef", type=int, nargs="+", default=[10, 20, 40, 80, 160, 320])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--build-threads", type=int, default=None)
    ap.add_argument("--index-size-dir", default=None)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    base = read_vecs(a.base, np.float32)
    queries = read_vecs(a.queries, np.float32)
    truth = read_vecs(a.truth, np.int32)
    index = hnswlib.Index(space=a.metric, dim=base.shape[1])
    index.init_index(max_elements=len(base), M=a.m, ef_construction=a.ef_construction, random_seed=a.seed)
    build_threads = a.threads if a.build_threads is None else a.build_threads
    index.set_num_threads(build_threads)
    t0 = time.perf_counter()
    index.add_items(base)
    print(f"hnswlib build: {time.perf_counter() - t0:.2f} s ({build_threads} thread(s)), searches on "
          f"{a.threads} thread(s), {len(base)} vectors x {base.shape[1]} dims, M={a.m}, "
          f"ef_construction={a.ef_construction}, hnswlib {hnswlib_version()} from "
          f"{os.path.dirname(hnswlib.__file__)}")
    if a.index_size_dir:
        path = os.path.join(a.index_size_dir, f"hnswlib-{os.getpid()}.bin")
        index.save_index(path)
        print(f"hnswlib index file: {os.path.getsize(path) / 1048576:.1f} MiB")
        os.remove(path)
    index.set_num_threads(a.threads)
    for ef in a.ef:
        index.set_ef(max(ef, a.k))
        t0 = time.perf_counter()
        labels, _ = index.knn_query(queries, k=a.k)
        dt = time.perf_counter() - t0
        recall = np.mean([len(set(labels[i]) & set(truth[i][: a.k])) / a.k for i in range(len(queries))])
        print(f"ef={ef:<4} recall@{a.k}={recall:.4f} qps={len(queries) / dt:.0f}")


if __name__ == "__main__":
    main()
