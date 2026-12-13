# vecdex

**A vector search engine in C++20.** HNSW approximate nearest-neighbour search on SIMD distance kernels,
with int8 quantization, deletes, and crash-safe persistence (write-ahead log plus checksummed snapshots that can be memory-mapped). Accuracy is always measured against exact
brute-force search, and speed against [hnswlib](https://github.com/nmslib/hnswlib).

> Status: **Milestones 1, 2 and 4 done, Milestone 3 done except arena allocation** (exact baseline, HNSW, concurrent inserts and searches, prefetching, int8 quantization), Milestone 5 (snapshots, write-ahead log, deletes, crash recovery), and the first SIFT1M / GloVe-100 benchmarks against hnswlib from Milestone 6. See [docs/PLAN.md](docs/PLAN.md) for the roadmap.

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
- **Prefetching** in the search loop: while one neighbour is scored, the next one's visited tag and
  vector (or int8 code) are prefetched. +5.2% to +17.1% QPS for float and +28.5% to +43.6% for int8-only
  search on SIFT1M and GloVe-100 (below); `set_search_prefetch(0)` turns it off.
- **Snapshots.** `save()` writes vectors, graph, quantizer and codes to one file, each section 64-byte
  aligned and CRC32C-checked (SSE4.2 `crc32` instruction when available), via write-to-temp, `fsync`,
  `rename` and a directory `fsync`, so a crash leaves the old snapshot or the new one, never a torn file.
  `load()` reads it back (and the index can keep growing); `open_mmap()` maps it read-only and searches
  the vectors, level-0 links and codes in place. Truncated, corrupted or foreign files are rejected with
  the failing section named. On a 100 MiB snapshot (200k x 96, int8) a verified mmap open took 0.019 s
  and a load into memory 0.090 s, warm cache, with identical results ([results/persistence.md](results/persistence.md)).
- **Deletes** (`mark_deleted`): tombstones, as in hnswlib. Deleted nodes stay in the graph as waypoints
  but never enter the results; recall@10 over the remaining nodes stayed above 0.95 with a third deleted.
- **Write-ahead log** (`DurableIndex`): every insert and delete is appended as a CRC32C-checked record and
  made durable with `fdatasync` before it is applied and acknowledged; `checkpoint()` writes a snapshot
  and empties the log. Recovery loads the snapshot, skips records it already holds, replays the rest,
  and cuts a torn or corrupt tail. Tested by SIGKILLing a writer process mid-run: every acknowledged
  operation came back. 50k x 96 on the VM: 5.3k durable inserts/s (10.1k/s without per-insert sync);
  recovery 4.8 s from the log alone, 0.007 s from a checkpoint ([results/persistence.md](results/persistence.md)).
- **Python bindings** (pybind11, `pip install .`): `vecdex.Index` and `vecdex.DurableIndex` over NumPy
  arrays: single and batch insert/search (batches run on C++ threads with the GIL released), int8,
  deletes, snapshots and mmap. Tested with pytest against NumPy brute force.
- `vecdex bench`: builds an index and prints recall@k and queries per second for a list of `ef` values;
  `--prefetch-ab` and `--threads-ab` compare prefetch modes or 1- and N-thread-built graphs on the same
  index or in the same process. `tools/compare_hnswlib.py` runs hnswlib on the same files and parameters.
- 49 unit tests. Every kernel is checked against the scalar reference for every length 0–300 at unaligned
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

## Benchmarks: SIFT1M and GloVe-100 against hnswlib

ANN-Benchmarks' `sift-128-euclidean` (1M × 128, L2) and `glove-100-angular` (1.18M × 100, cosine), 10,000
queries each, on the IIIT Hyderabad Ada cluster, December 2026. Scripts: [`bench/ada/`](bench/ada/); every
run, with its log and node, is in [`results/`](results/).

**Setup.** 2 × Intel Xeon E5-2640 v4 (Broadwell, 2.4 GHz, 10 cores each, AVX2 + FMA, no AVX-512), Ubuntu
22.04, GCC 11.4. The nodes were shared with other users' jobs. vecdex: Release, `-DVECDEX_NATIVE=OFF`
(portable build), distance kernels picked at run time from CPUID (AVX2 + FMA here). hnswlib 0.8.0:
compiled from PyPI's source by pip on the benchmark node with `-O3 -march=native` (its `setup.py`),
queried through its Python batch API. Same parameters for both: M=16, ef_construction=200, k=10. Every
search on 1 thread. Each configuration ran 3 times, interleaved; the tables show medians (with 3 runs the
median is one of the measured values). vecdex searches with prefetching (code `cfa1937`).

**vecdex vs hnswlib**, both indexes built with 1 thread, recall@10 and queries per second:

| ef | SIFT vecdex | SIFT hnswlib | GloVe vecdex | GloVe hnswlib |
|---|---|---|---|---|
| 10 | 0.7089, 30,162 | 0.7072, 25,798 | 0.4690, 21,595 | 0.4732, 20,554 |
| 20 | 0.8379, 19,284 | 0.8382, 16,631 | 0.5922, 13,104 | 0.5990, 12,888 |
| 40 | 0.9270, 11,330 | 0.9266, 10,152 | 0.7018, 7,738 | 0.7052, 7,700 |
| 80 | 0.9747, 6,339 | 0.9746, 5,627 | 0.7865, 4,388 | 0.7884, 4,390 |
| 120 | 0.9878, 4,426 | 0.9880, 4,077 | 0.8249, 3,234 | 0.8275, 3,192 |
| 200 | 0.9956, 2,810 | 0.9955, 2,599 | 0.8665, 1,980 | 0.8672, 2,060 |
| 400 | 0.9987, 1,486 | 0.9987, 1,410 | 0.9119, 1,081 | 0.9121, 1,091 |
| 600 | 0.9992, 1,022 | 0.9991, 989 | 0.9331, 728 | 0.9330, 749 |
| 800 | 0.9993, 784 | 0.9992, 765 | 0.9462, 556 | 0.9460, 574 |

The SIFT columns come from one job (129607, one node), the GloVe columns from another (129722, another
node), so compare within a dataset, not across. On SIFT vecdex is faster at every ef (+2.5% at ef=800 to
+16.9% at ef=10) at the same recall. **On GloVe vecdex is not ahead**: it is 0.9% to 3.9% slower at
ef ≥ 200, and at ef ≤ 120, where it is between 0.0% slower and 5.1% faster, its recall is lower by
0.0019 to 0.0068, so at equal recall it is about even or behind.

**int8** (vecdex only; indexes built with 16 threads, recall@10 and QPS):

| ef | SIFT float | SIFT int8 + re-rank | SIFT int8 only | GloVe float | GloVe int8 + re-rank | GloVe int8 only |
|---|---|---|---|---|---|---|
| 10 | 0.7083, 29,857 | 0.7066, 30,714 | 0.7065, 31,997 | 0.4676, 24,229 | 0.4668, 24,618 | 0.4669, 25,495 |
| 40 | 0.9264, 11,484 | 0.9264, 11,699 | 0.9208, 12,444 | 0.6999, 9,075 | 0.7009, 9,097 | 0.6941, 9,501 |
| 120 | 0.9877, 4,450 | 0.9877, 4,576 | 0.9784, 4,911 | 0.8239, 3,694 | 0.8247, 3,695 | 0.8140, 3,914 |
| 400 | 0.9986, 1,502 | 0.9987, 1,545 | 0.9883, 1,672 | 0.9116, 1,240 | 0.9115, 1,247 | 0.8970, 1,345 |
| 800 | 0.9992, 797 | 0.9992, 816 | 0.9888, 899 | 0.9458, 643 | 0.9457, 649 | 0.9293, 704 |

(SIFT: job 129607; GloVe: job 129723.) Re-ranking keeps float's recall at about float's speed (+1.9% to
+2.9% on SIFT, -2.3% to +2.9% on GloVe). Searching the codes alone is 7.2% to 12.8% faster than float on
SIFT and 4.7% to 9.5% on GloVe, and caps recall: 0.9888 on SIFT, and on GloVe 0.0165 below float at ef=800.

**Build time and memory** (build time: median [min–max] of 3 runs):

| | SIFT vecdex | SIFT hnswlib | GloVe vecdex | GloVe hnswlib |
|---|---|---|---|---|
| build, 1 thread | 343.4 s [340.6–344.0] | 388.8 s [386.4–391.2] | 693.6 s [689.0–695.7] | 684.4 s [683.6–686.7] |
| build, 16 threads | 51.9 s [51.8–52.0] | 58.8 s [58.6–58.9] | 78.3 s [78.0–78.5] | 78.3 s [78.2–78.5] |
| index, float | 618.5 MiB | 629.9 MiB | 605.6 MiB | 619.1 MiB |
| index, int8 only | 252.3 MiB | – | 267.0 MiB | – |
| peak RSS, 1-thread-build run | 1,155 MiB | 1,251 MiB | 1,111 MiB | 1,217 MiB |

Index size: for vecdex its own accounting of vectors + links (int8 only: codes 122.1 / 112.9 MiB + links
130.2 / 154.1 MiB); for hnswlib the size of its `save_index` file. Peak RSS is the whole process and
includes the loaded dataset (and, for hnswlib, Python and numpy). The two 16-thread GloVe builds ran in
job 129723, the 1-thread ones in job 129722; the SIFT builds all in job 129607.

**Prefetching** (Milestone 3): while one neighbour is scored, the search loop now prefetches the next
neighbour's visited tag and every cache line of its vector (or int8 code). On the same index, in 15
paired rounds per case (3 builds × 5 rounds), the median speedup over no prefetching was 5.2% to 10.2%
(float) and 28.5% to 33.3% (int8 only) on SIFT, and 13.1% to 17.1% (float) and 41.0% to 43.6% (int8 only)
on GloVe, at ef 10 to 400; it was faster in every one of the paired rounds, recall unchanged
([`results/prefetch.md`](results/prefetch.md)). On the 2-vCPU VM it had shown no gain; the 1M-vector
indexes here do not fit in cache. Before prefetching (code `9d477df`, [`results/ada-before-prefetch.md`](results/ada-before-prefetch.md)),
vecdex was 0.4% to 9.9% faster than hnswlib on SIFT but 7.9% to 20.0% slower on GloVe at 8 of the 9 ef
values (2.8% faster at ef=20; 1-thread builds), and int8 search was 3.6% to 15.0% *slower* than float on
SIFT.

**Caveats.**

- Shared nodes: 16 to 40 of each node's 40 CPUs were allocated while these ran
  ([`results/node-load.tsv`](results/node-load.tsv)). On a busy node a single search sweep moved by up to
  ~30% between rounds; medians of 3 interleaved runs reduce but do not remove that. The SIFT and GloVe
  runs, and the before/after-prefetch runs, were on different nodes.
- Compiler flags differ: hnswlib was built with `-march=native` for this CPU; vecdex was a portable build
  with only its distance kernels using AVX2. vecdex with `-DVECDEX_NATIVE=ON` was not measured.
- hnswlib was driven from Python (one `knn_query` call per ef for all 10,000 queries, 1 thread) and vecdex
  from its C++ CLI. The per-call overhead is small next to 10,000 searches but is not zero.
- Indexes built with 16 threads searched ~10% slower than 1-thread-built ones when the job's threads
  spanned both sockets (NUMA placement, with the same graph quality); on one socket the gap was 2–3%
  ([`results/threads-ab.md`](results/threads-ab.md)). The comparison above uses 1-thread builds; the
  jobs behind the tables above each ran on one socket.
- The int8 runs' peak RSS is 554 MiB higher than float's (1,762 vs 1,208 MiB on SIFT): the codes are
  122 MiB of that, and `quantize()` copies all vectors (488 MiB) to train the quantizer. The CLI also
  keeps the loaded dataset, so dropping the full vectors does not lower its RSS; the int8-only index
  sizes above are vecdex's own accounting.
- No hardware counters: `perf` is not installed on Ada's compute nodes and `perf_event_paranoid` is 4,
  so the prefetching result is from timings only.
- One CPU model (Broadwell, no AVX-512). The datasets were downloaded outside Ada (ann-benchmarks.com
  throttles Ada to a few KB/s) and checked against the server's ETag and a recorded SHA-256; the
  published ground truth matched vecdex's exact search on 200 queries (recall@10 0.9995 SIFT, 1.0000 GloVe).

## Earlier sanity check: synthetic data on the development VM

Same files, same parameters (M=16, ef_construction=200, k=10), one thread each. The data is 100k × 128
clustered Gaussian vectors (1,000 clusters) with 1,000 perturbed queries, on the 2-vCPU development VM,
in one run, before prefetching. It is easy, synthetic data, so treat this as a sanity check; the SIFT1M
and GloVe-100 results above are the real comparison.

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

### int8 on the same synthetic data

Same 100k × 128 set, M=16, ef_construction=200, 2 build threads, 1 search thread, one run:

| ef | float recall | float QPS | int8 + re-rank recall | QPS | int8 only recall | QPS |
|---|---|---|---|---|---|---|
| 10 | 0.928 | 49,807 | 0.918 | 50,775 | 0.918 | 51,282 |
| 20 | 0.987 | 35,524 | 0.984 | 38,593 | 0.967 | 40,606 |
| 40 | 1.000 | 21,816 | 1.000 | 21,122 | 0.980 | 25,774 |
| 80 | 1.000 | 13,303 | 1.000 | 12,129 | 0.980 | 15,351 |

Vector memory: 48.8 MiB as float, 12.2 MiB as int8 codes (graph links: 13.0 MiB either way). On this
small set the float index already runs from cache, so int8 buys memory, not speed. On SIFT1M and
GloVe-100 with prefetching, int8-only search is 4.7% to 12.8% faster than float (above). The float QPS here are lower than in the first table because
these were different runs on a shared VM.

## Build and use

```bash
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build

build/vecdex gen --rows 100000 --dim 128 --seed 1 --out base.fvecs
build/vecdex gen --rows 1000 --dim 128 --seed 2 --out query.fvecs
build/vecdex gt  --base base.fvecs --queries query.fvecs --k 100 --out gt.ivecs
build/vecdex bench --base base.fvecs --queries query.fvecs --truth gt.ivecs --ef 10,20,40,80 --save index.vdx
build/vecdex bench --index index.vdx --mmap 1 --queries query.fvecs --truth gt.ivecs --ef 10,20,40,80
build/bench_distance
```

From Python:

```python
import numpy as np, vecdex   # pip install .   (builds the C++ extension)

index = vecdex.Index(dim=128, metric="l2", capacity=100_000)
index.add_batch(vectors)                          # float32 (n, 128); threads=0 uses all cores
ids, distances = index.search_batch(queries, k=10, ef=64)
index.save("index.vdx"); mapped = vecdex.Index.open_mmap("index.vdx")

db = vecdex.DurableIndex("db/", dim=128, capacity=100_000)   # write-ahead log + snapshots
db.add(vector); db.remove(3); db.checkpoint()
```

## Layout

| Path | What |
|---|---|
| `include/vecdex/` | public headers: distance kernels, matrix, I/O, top-k, brute force, HNSW, durable index, CRC32C, synthetic data |
| `src/` | implementations; `persist.cpp` holds snapshots and `durable.cpp` the write-ahead log; `distance_avx2.cpp`, `distance_avx512.cpp` and `crc32c_sse42.cpp` are compiled with ISA flags |
| `python/` | pybind11 module (`bindings.cpp`), package and pytest tests |
| `tools/vecdex_cli.cpp` | `vecdex gen / gt / recall / bench / durable / info` |
| `tools/compare_hnswlib.py` | the same benchmark run through hnswlib |
| `tools/summarize_*.py`, `tools/hdf5_to_vecs.py` | medians and tables from benchmark runs; ANN-Benchmarks HDF5 to `.fvecs`/`.ivecs` |
| `bench/ada/` | Slurm jobs for the Ada cluster (build + ctest gate, datasets, benchmarks, experiments) and what they rely on |
| `results/` | benchmark results: summaries (`.md`, `.json`) and every run's raw log |
| `bench/` | microbenchmarks |
| `tests/` | unit tests (dependency-free harness) |

## License

MIT
