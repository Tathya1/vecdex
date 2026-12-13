# sift-128-euclidean, after prefetching: job 129607 (gnode088), 2026-12-14

Code: `cfa1937` (search code from `27bfb0e`: prefetch mode 2 by default; every vecdex run logged
"search prefetch mode 2"). Every run: 1 search thread, M=16, ef_construction=200, k=10, 10,000
queries. Medians: [`../../ada-after-prefetch.md`](../../ada-after-prefetch.md).

This job's CPUs (0-7 and their siblings 20-27) are all on socket 0. `env.txt` records the node's
CPU allocation from `sinfo` at the start (0/40 listed, sampled as the job started) and at the end
(36/40). The 5-minute samples in [`../../node-load.tsv`](../../node-load.tsv): only this job's 16
CPUs were allocated from 00:19 to 00:45 (repetition 1 and most of 2), then 18 to 36 from 00:50 to
the end (one sample at 01:00 showed 16).

This is a different node, with a different load, from the before-prefetch run (job 129558 on gnode011,
36/40 CPUs allocated throughout), so the difference between the two tables mixes the code change
with the node. The effect of prefetching alone is measured on the same index in
[`../../prefetch.md`](../../prefetch.md).
