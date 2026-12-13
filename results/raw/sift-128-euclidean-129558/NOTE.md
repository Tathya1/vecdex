# sift-128-euclidean, before prefetching: job 129558 (gnode011), 2026-12-13

Code: `9d477df` (search code from `4faa040`, no prefetching). Every run: 1 search thread, M=16,
ef_construction=200, k=10, 10,000 queries. Medians: [`../../ada-before-prefetch.md`](../../ada-before-prefetch.md).

Corrections to `env.txt`:
- "other jobs on this node: 0 jobs, 0 CPUs" is wrong. Ada sets `PrivateData=jobs`, so `squeue` does
  not show other users' jobs. `sinfo`, sampled every 5 minutes from 23:19 to 00:14 (12 samples, in
  [`../../node-load.tsv`](../../node-load.tsv)), showed 36 of the node's 40 CPUs allocated
  throughout: 16 to this job and 20 to other users' jobs, which also held the node's 4 GPUs.

This job's CPUs (10-17 and their hyper-thread siblings 30-37) are all on socket 1.
