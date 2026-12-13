# vecdex plan

An embeddable approximate-nearest-neighbour index in C++20: HNSW over SIMD distance kernels, int8
quantization with re-ranking, and crash-safe persistence. Every claim is measured against an exact
brute-force baseline (recall) and against hnswlib (speed) on standard ANN-Benchmarks datasets.

## Milestones

- [x] **M1: exact baseline.** Aligned vector storage, `.fvecs/.ivecs/.bvecs` I/O, scalar + AVX2 +
  AVX-512 distance kernels (L2, inner product, cosine) with runtime CPU dispatch, brute-force top-k
  (multi-threaded), ground-truth generation, recall harness, kernel microbenchmark, unit tests, CI
  (gcc, clang, ASan/UBSan).
- [x] **M2: HNSW, correct first.** Layered graph with the heuristic neighbour selection from the paper
  (Malkov & Yashunin, 2016), `M`, `ef_construction`, `ef_search`. Recall vs brute force on synthetic
  data in tests; recall/QPS curves on SIFT1M-style data in the harness.
- [ ] **M3: fast.** Flat level-0 adjacency next to the vector data (one cache-friendly block per node),
  prefetching of neighbour vectors, visited set with a generation counter (no clearing), arena
  allocation, parallel build with per-node locks, concurrent search during insert (TSan-clean).
  `perf stat` before/after for each change.
- [ ] **M4: int8 scalar quantization.** Per-dimension min/max quantizer, int8 distance kernels,
  two-phase search (quantized graph search, float re-rank). Memory and recall trade-off measured.
- [ ] **M5: persistence.** Write-ahead log for inserts and deletes (tombstones), snapshots to an
  immutable segment loaded with `mmap`, crash recovery, kill-and-recover tests.
- [ ] **M6: benchmarks and write-up.** Python bindings (pybind11) for the ANN-Benchmarks harness;
  recall@10 vs QPS on SIFT1M and GloVe-100 against hnswlib with the same parameters and threads;
  build time and memory; README with results and caveats.

Cut line if time runs short: keep M1–M4 and M6; PQ and filtered search are out of scope.

## Rules

- A number goes in the README only if a script in this repo produced it; the setup is stated next to it.
- Correctness before speed: every optimisation lands with recall unchanged on the same seed.
- Each commit builds and passes the tests on its own.

## Status log

- M1 done: kernels, exact search, recall harness, CI.
- M2 done: single-threaded HNSW (insert with the paper's neighbour-selection heuristic, layered
  search, epoch-tagged visited set). Cross-checked against hnswlib 0.8.0 on identical data and
  parameters, recall agrees within about 1 point at every ef. On 100k x 128 clustered synthetic data
  (M=16, ef_construction=200, 1 thread, the 2-vCPU dev VM), vecdex: build 18.7 s, 68.7k QPS at
  recall@10 0.928 (ef=10); hnswlib: build 25.2 s, 44.6k QPS at 0.934. One run each on easy synthetic
  data; real comparisons wait for SIFT1M/GloVe in M6.
