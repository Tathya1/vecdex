# glove-100-angular, before prefetching: job 129559 (gnode056), 2026-12-13/14

Code: `9d477df` (search code from `4faa040`, no prefetching). Every run: 1 search thread, M=16,
ef_construction=200, k=10, 10,000 queries, cosine. Medians: [`../../ada-before-prefetch.md`](../../ada-before-prefetch.md).

Corrections and context:
- "other jobs on this node: 0 jobs, 0 CPUs" in `env.txt` is wrong (Ada sets `PrivateData=jobs`, so
  `squeue` hides other users' jobs). `sinfo` samples every 5 minutes from 23:19 to 00:45
  ([`../../node-load.tsv`](../../node-load.tsv)) showed 28 to 40 of the node's 40 CPUs allocated (16 to
  this job), mean 36.
- This job's CPUs (1-6, 10, 11 and their siblings 21-26, 30, 31) span both sockets.
- The vecdex indexes built with 16 threads searched slower than the 1-thread-built one in this job
  (465 vs 552 QPS at ef=800, medians). [`../../threads-ab.md`](../../threads-ab.md) has the follow-up:
  with both graphs in one process, searched in alternating rounds, most of that gap changed sign
  and size from round to round (so it was not a property of the graph); a smaller gap stayed.
  Slurm's CPU allocation (above) does not show actual CPU or memory-bandwidth use, so individual
  slow runs cannot be attributed to a particular cause.
