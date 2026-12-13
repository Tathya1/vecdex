# glove-100-angular, after prefetching: job 129723, 2026-12-14

Code: `cfa1937` (search code from `27bfb0e`: prefetch mode 2 by default; every vecdex run logged
"search prefetch mode 2"). Every run: 1 search thread, M=16, ef_construction=200, k=10, 10,000
queries, cosine. Medians: [`../../ada-after-prefetch.md`](../../ada-after-prefetch.md).

This job ran the indexes built with 16 threads (vecdex float, int8 + re-rank, int8 only; hnswlib), account `irel`, CPUs 10-17 and siblings 30-37 (socket 1). The full GloVe job (129617) waited on the `irel` account's CPU limit, so it was
cancelled and split into job 129722 (1-thread builds) and 129723 (16-thread builds), each with
`VX_ONLY` selecting its configurations. Each recall/QPS table uses runs of one job only.

The node's CPU allocation from `sinfo` is in `env.txt` (start and end) and in
[`../../node-load.tsv`](../../node-load.tsv) (every 5 minutes).
