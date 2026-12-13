# vecdex

**A vector search engine in C++20.** HNSW approximate nearest-neighbour search on SIMD distance kernels,
with int8 quantization and crash-safe persistence on the way. Accuracy is always measured against exact
brute-force search, and speed against [hnswlib](https://github.com/nmslib/hnswlib).

> Status: **Milestone 1 of 6** (exact baseline). See [docs/PLAN.md](docs/PLAN.md) for the roadmap.

## What works today

- **Distance kernels** for squared L2, inner product and cosine, in scalar, **AVX2+FMA** and **AVX-512**
  versions, picked at run time from CPUID. Each wide kernel lives in its own translation unit compiled for
  that ISA, so one binary runs on any x86-64 CPU. The AVX-512 tail uses a masked load instead of a scalar loop.
- **Exact k-NN** (brute force with a bounded max-heap) and multi-threaded **ground-truth** generation.
- **recall@k** scoring, `.fvecs` / `.ivecs` / `.bvecs` I/O (the SIFT1M / ANN-Benchmarks formats), and a
  deterministic clustered-Gaussian data generator that gives the same data with gcc and clang.
- 14 unit tests. Every kernel is checked against the scalar reference for every length 0–300 at unaligned
  offsets. CI runs gcc, clang, and gcc with ASan + UBSan, with `-Wall -Wextra -Wconversion -Werror`.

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

## Build and use

```bash
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build

build/vecdex gen --rows 100000 --dim 128 --seed 1 --out base.fvecs
build/vecdex gen --rows 1000 --dim 128 --seed 2 --out query.fvecs
build/vecdex gt  --base base.fvecs --queries query.fvecs --k 100 --out gt.ivecs
build/bench_distance
```

## Layout

| Path | What |
|---|---|
| `include/vecdex/` | public headers: distance kernels, matrix, I/O, top-k, brute force, synthetic data |
| `src/` | implementations; `distance_avx2.cpp` / `distance_avx512.cpp` are compiled with ISA flags |
| `tools/vecdex_cli.cpp` | `vecdex gen / gt / recall / info` |
| `bench/` | microbenchmarks |
| `tests/` | unit tests (dependency-free harness) |

## License

MIT
