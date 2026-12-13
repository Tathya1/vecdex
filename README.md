# vecdex

**A vector search engine in C++20.** HNSW approximate nearest-neighbour search on SIMD distance kernels,
with int8 quantization and crash-safe persistence on the way. Accuracy is always measured against exact
brute-force search, and speed against [hnswlib](https://github.com/nmslib/hnswlib).

> Status: **Milestones 1, 2 and 4 done, Milestone 3 half done** (exact baseline, HNSW, concurrent inserts and searches, int8 quantization). See [docs/PLAN.md](docs/PLAN.md) for the roadmap.

## What works today

- **Distance kernels** for squared L2, inner product and cosine, in scalar, **AVX2+FMA** and **AVX-512**
  versions, picked at run time from CPUID. Each wide kernel lives in its own translation unit compiled for
  that ISA, so one binary runs on any x86-64 CPU. The AVX-512 tail uses a masked load instead of a scalar loop.
- **Exact k-NN** (brute force with a bounded max-heap) and multi-threaded **ground-truth** generation.
- **recall@k** scoring, `.fvecs` / `.ivecs` / `.bvecs` I/O (the SIFT1M / ANN-Benchmarks formats), and a
  deterministic clustered-Gaussian data generator that gives the same data with gcc and clang.
- **HNSW** index (Malkov & Yashunin): exponential level assignment, the paper's neighbour-selection
  heuristic, greedy descent through upper levels, best-first beam search on level 0. Level-0 links sit in
  one flat array with a fixed slot per node; the visited set is tagged with an epoch counter, so starting
  a search costs O(1) instead of clearing an array.
- **Concurrent inserts and searches.** Readers take no locks: link lists are read and written through
  `std::atomic_ref` with acquire/release ordering, and a node's data is written before its id is
  published. Writers lock one node at a time from a striped mutex table. Parallel build on 100k × 128
  took 20.5 s with 1 thread and 10.0 s with 2 (the VM has 2 vCPUs), with the same recall. A CI job runs
  the tests under ThreadSanitizer, including searches running during inserts.
- **int8 scalar quantization.** Each component is stored as one byte using per-dimension ranges. Queries
  stay in float and are compared with the codes directly (asymmetric distance, AVX2/AVX-512 kernels that
  widen bytes to floats). `search_quantized` walks the graph on the codes, then re-scores the best
  candidates with the full vectors. Alternatively, `drop_full_vectors()` keeps only the codes: 4× less
  vector memory, with recall capped by the quantization error (0.98 on the test data below).
- `vecdex bench`: builds an index and prints recall@k and queries per second for a list of `ef` values.
  `tools/compare_hnswlib.py` runs hnswlib on the same files and parameters.
- 30 unit tests. Every kernel is checked against the scalar reference for every length 0–300 at unaligned
  offsets. CI runs gcc, clang, gcc with ASan + UBSan, and clang with TSan, with `-Wall -Wextra -Wconversion -Werror`.

## Kernel speed

`bench/bench_distance` (ns per distance, vectors resident in cache), on the 2-vCPU cloud VM this was
developed on ("Intel Xeon Processor @ 2.10GHz" with AVX-512), gcc 13 `-O3`, one run:

| dim | kernel | scalar | AVX2 | AVX-512 |
|---|---|---|---|---|
| 128 | L2 | 65.6 ns | 11.0 ns (6.0×) | 7.2 ns (9.1×) |
| 768 | dot | 502.0 ns | 61.7 ns (8.1×) | 44.7 ns (11.2×) |
| 960 | L2 | 663.3 ns | 91.1 ns (7.3×) | 65.7 ns (10.0×) |

The scalar baseline is what the compiler produces without `-ffast-math`. Without that flag it may not
reorder a floating-point sum, so it cannot vectorise the reduction. In graph search these numbers matter
less than they look, because HNSW traversal is bound by cache misses, not arithmetic; that is what
Milestone 3 addresses.

## HNSW: first comparison with hnswlib

Same files, same parameters (M=16, ef_construction=200, k=10), one thread each. The data is 100k × 128
clustered Gaussian vectors (1,000 clusters) with 1,000 perturbed queries, on the 2-vCPU development VM,
in one run. It is easy, synthetic data, so treat this as a sanity check, not a result; SIFT1M and
GloVe-100 come in Milestone 6.

| ef | vecdex recall@10 | vecdex QPS | hnswlib recall@10 | hnswlib QPS |
|---|---|---|---|---|
| 10 | 0.928 | 68,660 | 0.934 | 44,639 |
| 20 | 0.987 | 47,487 | 0.986 | 33,043 |
| 40 | 1.000 | 29,176 | 1.000 | 22,107 |
| 160 | 1.000 | 7,818 | 1.000 | 6,942 |

Build time: vecdex 18.7 s, hnswlib 25.2 s. The recall columns agree within about one point, which
is the check that the graph construction is faithful. hnswlib was installed from PyPI (0.8.0) and queried
through its Python batch API with one thread. vecdex used its AVX-512 kernels; how hnswlib's PyPI build
was compiled was not checked, which may explain part of the speed gap.

### int8 on the same data

Same 100k × 128 set, M=16, ef_construction=200, 2 build threads, 1 search thread, one run:

| ef | float recall | float QPS | int8 + re-rank recall | QPS | int8 only recall | QPS |
|---|---|---|---|---|---|---|
| 10 | 0.928 | 49,807 | 0.918 | 50,775 | 0.918 | 51,282 |
| 20 | 0.987 | 35,524 | 0.984 | 38,593 | 0.967 | 40,606 |
| 40 | 1.000 | 21,816 | 1.000 | 21,122 | 0.980 | 25,774 |
| 80 | 1.000 | 13,303 | 1.000 | 12,129 | 0.980 | 15,351 |

Vector memory: 48.8 MiB as float, 12.2 MiB as int8 codes (graph links: 13.0 MiB either way). On this
small set the float index already runs from cache, so int8 buys memory, not speed. The memory-bound case
(SIFT1M and up) is still to be measured. The float QPS here are lower than in the first table because
these were different runs on a shared VM.

## Build and use

```bash
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build

build/vecdex gen --rows 100000 --dim 128 --seed 1 --out base.fvecs
build/vecdex gen --rows 1000 --dim 128 --seed 2 --out query.fvecs
build/vecdex gt  --base base.fvecs --queries query.fvecs --k 100 --out gt.ivecs
build/vecdex bench --base base.fvecs --queries query.fvecs --truth gt.ivecs --ef 10,20,40,80
build/bench_distance
```

## Layout

| Path | What |
|---|---|
| `include/vecdex/` | public headers: distance kernels, matrix, I/O, top-k, brute force, HNSW, synthetic data |
| `src/` | implementations; `distance_avx2.cpp` / `distance_avx512.cpp` are compiled with ISA flags |
| `tools/vecdex_cli.cpp` | `vecdex gen / gt / recall / bench / info` |
| `tools/compare_hnswlib.py` | the same benchmark run through hnswlib |
| `bench/` | microbenchmarks |
| `tests/` | unit tests (dependency-free harness) |

## License

MIT
