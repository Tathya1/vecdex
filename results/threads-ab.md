# Do 16-thread builds make worse graphs? (GloVe-100, Ada)

In the before-prefetch GloVe run (job 129559), vecdex indexes built with 16 threads searched slower
than the 1-thread-built index (medians at ef=800: 465 vs 552 QPS, same recall). Two follow-up jobs
held everything but the build constant: both indexes were built in **one process** and searched in
**alternating rounds** (`vecdex bench --threads-ab 1,16 --rounds 5`), 1 search thread, prefetch off
(the search loop of the before-prefetch code), M=16, ef_construction=200, k=10, 10,000 queries.

## Findings

1. **The parallel build does not make a worse graph.** Distance evaluations per query
   (`HnswIndex::search_cost`, the same traversal, untimed) are within ±0.2% between the two graphs
   at every ef, recall@10 is within 0.002, and level-0 edge counts and reachability are almost the same
   (27,180,502 vs 27,179,187 edges; 0.999982 vs 0.999929 of nodes reachable on level 0).
2. **Most of the remaining slowdown is NUMA placement.** In a job whose CPUs span both sockets
   (job 129622, A), the 16-thread-built index searched 9.5% to 12.1% slower (median per ef), steady in
   every round. With every thread confined to one socket's CPUs (B: `taskset`, same job), the gap
   fell to 2.0% to 3.0%. The kernel's automatic NUMA balancing is on (`kernel.numa_balancing=1`), and
   while job 129582 ran (CPUs on both sockets), `/proc/<pid>/numa_maps` showed its large memory
   region split 26% / 74% between the two nodes.
   The cause of the last 2-3% was not found.
3. **In the first follow-up (job 129582, gnode082) the node's load dominated.** The same two graphs
   swapped places from round to round (per-round differences from -30% to +57%); at the end of
   that job all 40 of the node's CPUs were allocated. Single runs on these shared nodes can be off by
   ~30%.

hnswlib shows the same pattern, though it was not tested in isolation: in job 129559 (CPUs on both
sockets) its 16-thread-built GloVe index also searched slower than its 1-thread-built one (medians:
5,581 vs 8,681 QPS at ef=40, 597 vs 612 at ef=800). So the tables of 16-thread-built indexes in
[`ada-before-prefetch.md`](ada-before-prefetch.md) and [`ada-after-prefetch.md`](ada-after-prefetch.md)
likely carry this effect for both libraries, by an amount that depends on how each job's CPUs fell
across the sockets. The main vecdex-vs-hnswlib comparison uses indexes built with 1 thread.

## Job 129582 (gnode082): one process, CPUs 8, 9, 14-19 (+ siblings), both sockets

Code `856ed1f` (no prefetching).


```
vecdex build: 579.36 s, 1 build thread(s), 1183514 vectors x 100 dims, M=16, ef_construction=200, avx2 kernels, max level 5, level-0 edges 27180502, level-0 reachable 0.999982
vecdex build: 90.45 s, 16 build thread(s), 1183514 vectors x 100 dims, M=16, ef_construction=200, avx2 kernels, max level 5, level-0 edges 27179083, level-0 reachable 0.999941
```

| ef | recall@10 (1 / 16) | QPS 1-thread graph, rounds 1-5 | QPS 16-thread graph | 16-thread vs 1-thread, per round | median |
|---|---|---|---|---|---|
| 10 | 0.4690 / 0.4688 | 14,548, 13,502, 12,511, 18,909, 20,442 | 10,171, 9,830, 19,665, 20,077, 18,656 | -30.1%, -27.2%, +57.2%, +6.2%, -8.7% | -8.7% |
| 20 | 0.5922 / 0.5917 | 12,063, 8,750, 12,523, 12,053, 12,430 | 9,555, 11,646, 12,271, 12,286, 11,477 | -20.8%, +33.1%, -2.0%, +1.9%, -7.7% | -2.0% |
| 40 | 0.7018 / 0.7000 | 7,120, 5,202, 7,363, 7,109, 7,399 | 5,686, 6,909, 7,177, 7,181, 6,783 | -20.1%, +32.8%, -2.5%, +1.0%, -8.3% | -2.5% |
| 80 | 0.7865 / 0.7857 | 4,073, 2,917, 4,223, 4,095, 4,240 | 3,258, 3,730, 4,076, 4,146, 3,873 | -20.0%, +27.9%, -3.5%, +1.2%, -8.7% | -3.5% |
| 120 | 0.8249 / 0.8246 | 2,879, 2,132, 3,004, 2,894, 3,054 | 2,323, 2,812, 2,776, 2,862, 2,741 | -19.3%, +31.9%, -7.6%, -1.1%, -10.2% | -7.6% |
| 200 | 0.8665 / 0.8665 | 1,853, 1,390, 1,964, 1,828, 1,964 | 1,478, 1,671, 1,765, 1,898, 1,769 | -20.2%, +20.2%, -10.1%, +3.8%, -9.9% | -9.9% |
| 400 | 0.9119 / 0.9118 | 1,001, 759, 1,051, 1,028, 1,038 | 844, 975, 948, 1,017, 949 | -15.7%, +28.5%, -9.8%, -1.1%, -8.6% | -8.6% |
| 600 | 0.9331 / 0.9333 | 691, 522, 727, 725, 727 | 589, 703, 663, 702, 648 | -14.8%, +34.7%, -8.8%, -3.2%, -10.9% | -8.8% |
| 800 | 0.9462 / 0.9461 | 532, 400, 559, 559, 539 | 439, 535, 507, 537, 518 | -17.5%, +33.7%, -9.3%, -3.9%, -3.9% | -3.9% |

## Job 129622 (gnode035): A on all 24 CPUs (8-19 + siblings, both sockets), B on one socket (10-19 + siblings)

Code `5b57968`, run with `--prefetch 0` (the search loop of the before-prefetch code).

`results/raw/numa-ab-glove-100-angular-129622/A-all-cpus.log`

```
vecdex build: 563.45 s, 1 build thread(s), 1183514 vectors x 100 dims, M=16, ef_construction=200, avx2 kernels, max level 5, level-0 edges 27180502, level-0 reachable 0.999982
vecdex build: 66.25 s, 16 build thread(s), 1183514 vectors x 100 dims, M=16, ef_construction=200, avx2 kernels, max level 5, level-0 edges 27179187, level-0 reachable 0.999929
```

| ef | distance evals/query, 1-thread graph | 16-thread graph | difference |
|---|---|---|---|
| 10 | 493.9 | 492.9 | -0.20% |
| 40 | 1,176.4 | 1,176.9 | +0.04% |
| 120 | 2,664.8 | 2,665.3 | +0.02% |
| 400 | 7,219.3 | 7,221.4 | +0.03% |
| 800 | 13,177.1 | 13,178.6 | +0.01% |

| ef | recall@10 (1 / 16) | QPS 1-thread graph, rounds 1-5 | QPS 16-thread graph | 16-thread vs 1-thread, per round | median |
|---|---|---|---|---|---|
| 10 | 0.4690 / 0.4671 | 22,569, 22,708, 22,667, 22,139, 22,674 | 19,831, 19,856, 19,810, 20,279, 20,308 | -12.1%, -12.6%, -12.6%, -8.4%, -10.4% | -12.1% |
| 40 | 0.7018 / 0.7004 | 7,989, 7,993, 7,993, 8,062, 7,938 | 7,160, 7,168, 7,137, 7,146, 7,154 | -10.4%, -10.3%, -10.7%, -11.4%, -9.9% | -10.4% |
| 120 | 0.8249 / 0.8239 | 3,264, 3,251, 3,251, 3,248, 3,249 | 2,926, 2,927, 2,916, 2,923, 2,926 | -10.4%, -10.0%, -10.3%, -10.0%, -9.9% | -10.0% |
| 400 | 0.9119 / 0.9118 | 1,133, 1,127, 1,134, 1,134, 1,129 | 1,021, 1,022, 1,019, 1,022, 1,021 | -9.9%, -9.3%, -10.1%, -9.9%, -9.6% | -9.9% |
| 800 | 0.9462 / 0.9462 | 600, 597, 600, 600, 598 | 543, 542, 542, 543, 542 | -9.5%, -9.2%, -9.7%, -9.5%, -9.4% | -9.5% |

`results/raw/numa-ab-glove-100-angular-129622/B-one-socket.log`

```
vecdex build: 562.45 s, 1 build thread(s), 1183514 vectors x 100 dims, M=16, ef_construction=200, avx2 kernels, max level 5, level-0 edges 27180502, level-0 reachable 0.999982
vecdex build: 69.20 s, 16 build thread(s), 1183514 vectors x 100 dims, M=16, ef_construction=200, avx2 kernels, max level 5, level-0 edges 27179285, level-0 reachable 0.999929
```

| ef | distance evals/query, 1-thread graph | 16-thread graph | difference |
|---|---|---|---|
| 10 | 493.9 | 493.9 | +0.00% |
| 40 | 1,176.4 | 1,175.3 | -0.09% |
| 120 | 2,664.8 | 2,664.1 | -0.03% |
| 400 | 7,219.3 | 7,221.3 | +0.03% |
| 800 | 13,177.1 | 13,177.5 | +0.00% |

| ef | recall@10 (1 / 16) | QPS 1-thread graph, rounds 1-5 | QPS 16-thread graph | 16-thread vs 1-thread, per round | median |
|---|---|---|---|---|---|
| 10 | 0.4690 / 0.4688 | 22,659, 22,752, 22,756, 22,765, 22,648 | 22,085, 22,070, 22,082, 21,557, 22,078 | -2.5%, -3.0%, -3.0%, -5.3%, -2.5% | -3.0% |
| 40 | 0.7018 / 0.7007 | 8,147, 8,064, 8,146, 8,148, 8,147 | 7,930, 7,935, 7,935, 7,938, 7,868 | -2.7%, -1.6%, -2.6%, -2.6%, -3.4% | -2.6% |
| 120 | 0.8249 / 0.8244 | 3,315, 3,316, 3,301, 3,303, 3,315 | 3,225, 3,236, 3,235, 3,236, 3,236 | -2.7%, -2.4%, -2.0%, -2.0%, -2.4% | -2.4% |
| 400 | 0.9119 / 0.9115 | 1,148, 1,148, 1,147, 1,148, 1,147 | 1,123, 1,123, 1,123, 1,123, 1,123 | -2.2%, -2.2%, -2.1%, -2.2%, -2.1% | -2.2% |
| 800 | 0.9462 / 0.9459 | 608, 608, 608, 609, 608 | 596, 596, 596, 596, 596 | -2.0%, -2.0%, -2.0%, -2.1%, -2.0% | -2.0% |

