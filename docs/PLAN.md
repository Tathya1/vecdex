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
- [x] **M4: int8 scalar quantization.** Per-dimension min/max quantizer, int8 distance kernels,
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
- M3 (part 1) done: thread-safe inserts and searches. Readers take no locks (link lists read and
  written through std::atomic_ref with acquire/release); writers lock one node at a time from a
  striped mutex table; nodes above the top level are inserted under a global lock, as in hnswlib.
  `HnswIndex::build(data, threads)`. Parallel build on 100k x 128: 20.5 s (1 thread) -> 10.0 s
  (2 threads, the VM has 2 vCPUs), recall unchanged. ThreadSanitizer CI job added.
  - Bug found by the reachability test: a node could receive a back-link on a level before it had
    written its own list for that level (other inserters reach it through a higher level), and the
    write then erased the back-link. With 4 build threads up to 0.5% of nodes became unreachable
    on level 0 (0% single-threaded). The new node now merges such links into its list; reachability
    is 100% at 1, 2 and 4 threads.
  - Tried: prefetching the next neighbour's vector in the search loop. No measurable gain on this
    VM (100k x 128, within run-to-run noise), so it was reverted. To revisit with `perf stat` on a
    machine with performance counters.
  - Single-thread search QPS in the same run: 61.6k at ef=10 (M2 measured 68.7k once); the
    difference is within the run-to-run spread seen so far and needs repeated runs to call.
- M4 done: `ScalarQuantizer` (per-dimension min/max, one byte per component, asymmetric float-query
  distances with AVX2/AVX-512 kernels) and `HnswIndex::quantize()`, `search_quantized(k, ef, rerank)`,
  `drop_full_vectors()`. The graph is built on full-precision vectors; only search uses the codes.
  100k x 128 synthetic, 1 search thread, one run on the dev VM:
  - int8 + re-rank of the ef candidates: recall equal to float at every ef (0.918 vs 0.928 at
    ef=10, 0.9997 at ef=40), QPS about the same as float.
  - int8 only, full vectors dropped: vector memory 48.8 -> 12.2 MiB (links: 13.0 MiB), recall
    plateaus at 0.98 (quantization error), QPS 0-18% higher than float.
  - No speed claim yet: these 100k vectors are small enough that the float index also runs from
    cache. The memory-bound case is SIFT1M and larger, to be measured on Ada (M6).
