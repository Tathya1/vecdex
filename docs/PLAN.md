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
  `perf stat` before/after for each change. *Done except arena allocation; `perf` is not available on
  Ada, so the prefetching change was measured with paired timings instead.*
- [x] **M4: int8 scalar quantization.** Per-dimension min/max quantizer, int8 distance kernels,
  two-phase search (quantized graph search, float re-rank). Memory and recall trade-off measured.
- [x] **M5: persistence.** Write-ahead log for inserts and deletes (tombstones), snapshots to an
  immutable segment loaded with `mmap`, crash recovery, kill-and-recover tests.
- [ ] **M6: benchmarks and write-up.** Python bindings (pybind11) for the ANN-Benchmarks harness;
  recall@10 vs QPS on SIFT1M and GloVe-100 against hnswlib with the same parameters and threads;
  build time and memory; README with results and caveats. *SIFT1M and GloVe-100 against hnswlib
  done on Ada through the CLI (results/); pybind11 bindings done; an ANN-Benchmarks adapter is not.*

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
- M3 (part 2) and first M6 benchmarks, on Ada (IIIT Hyderabad), 2026-12-13/14. 2 x Xeon E5-2640 v4
  (Broadwell, AVX2, no AVX-512), shared nodes, 1 search thread, M=16, ef_construction=200, k=10, 3
  interleaved runs per configuration, medians. hnswlib 0.8.0 built on the node with -O3 -march=native;
  vecdex portable (-DVECDEX_NATIVE=OFF, runtime-dispatched AVX2 kernels). Details and every run:
  results/ and the README.
  - `perf stat` is not possible on Ada (perf not installed, perf_event_paranoid=4).
  - Prefetching retried on 1M-vector indexes: prefetch the next neighbour's visited tag and its whole
    vector (mode 2) during level-0 search. Same index, 15 paired rounds per case, median speedup:
    sift float +5.2..+10.2%, sift int8-only +28.5..+33.3%, glove float +13.1..+17.1%, glove int8-only
    +41.0..+43.6% (ef 10..400); faster in every round. Made the default (27bfb0e). The 2-vCPU VM's
    100k set fit in cache, which is likely why it showed nothing there.
  - vecdex vs hnswlib, 1-thread builds, with prefetching: SIFT1M +2.5% (ef=800) to +16.9% (ef=10)
    QPS at equal recall; build 343.4 vs 388.8 s. GloVe-100: -3.9% to +5.1% QPS, and at ef <= 120
    vecdex's recall is 0.0019 to 0.0068 lower, so about even or behind; build 693.6 vs 684.4 s.
    Before prefetching vecdex was 7.9% to 20.0% slower than hnswlib on GloVe at 8 of 9 ef values.
  - int8 with prefetching: int8-only 7.2..12.8% faster than float on SIFT (recall cap 0.9888) and
    4.7..9.5% on GloVe; before prefetching it was slower than float on SIFT.
  - Finding: indexes built with 16 threads searched ~10% slower when the threads spanned both
    sockets, with identical work per query (distance evaluations within 0.2%) and recall; confined to
    one socket the gap was 2-3% (results/threads-ab.md). Likely cause, not verified: automatic NUMA
    balancing (on, on Ada) moves the index's pages toward the build threads' sockets.
  - Next: place index memory deliberately after a parallel build (or interleave it) and recheck the
    remaining 2-3%; find what is left of the GloVe gap to hnswlib (try -DVECDEX_NATIVE=ON, and the
    AVX2 kernels' tail handling for dim 100); avoid the full copy of the vectors in quantize() (554 MiB higher peak RSS
    for int8 runs on SIFT; *removed 2026-12-14, peak RSS to be re-measured on Ada*); arena allocation; the pybind11 bindings for the ANN-Benchmarks harness.
- M5 (part 1) done: snapshots. One file per index, sections 64-byte aligned and CRC32C-checked
  (SSE4.2 when available), written to a temporary file, fsynced, renamed and the directory fsynced.
  `load()` copies into a growable index; `open_mmap()` uses the vectors, level-0 links and codes in
  place (storage now sits behind pointers that point at owned arrays or at the mapping), copying only
  levels and upper links; mutating calls on a mapped index throw. Tests: identical searches after
  load and mmap for float, int8 and codes-only cosine indexes; growing after load equals building
  in one go; empty index; corrupted section, header, truncated, foreign and missing files rejected;
  atomic replace. 200k x 96 timings in results/persistence.md.
- M5 (part 2) done: deletes as tombstones (filtered level-0 search only while something is deleted;
  persisted in snapshots), and `DurableIndex`: write-ahead log of CRC32C-framed insert/delete records
  with sequence numbers, fdatasync before applying (optional), checkpoint = snapshot tagged with the
  last sequence number + empty log, recovery = load snapshot, skip covered records, replay, cut a
  torn/corrupt tail. Kill-9 test with a forked writer. `vecdex durable` timings in
  results/persistence.md.
- M6: pybind11 bindings. `pip install .` (scikit-build-core) builds `vecdex._vecdex`; `Index` and
  `DurableIndex` take NumPy arrays; batch insert/search release the GIL and use C++ threads. pytest
  checks recall against NumPy brute force, int8, deletes, snapshots/mmap and the durable index. CI
  job builds the wheel and runs them.
