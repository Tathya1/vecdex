# Prefetch experiment, job 129561 (gnode060), 2026-12-13

Code: branch `m3-prefetch` at `0b71c52` (search code from `de307d7`), built and tested by job 129560
(ctest exit code 0). Summary: [`../../prefetch.md`](../../prefetch.md), made by
`tools/summarize_prefetch.py`.

The line "other jobs on this node: 0 jobs, 0 CPUs" in `env.txt` is wrong: Ada sets
`PrivateData=jobs`, so `squeue` does not show other users' jobs. `sinfo` at 23:2x showed 36 of the
node's 40 CPUs allocated (16 to this job; the rest to other users' jobs, with 2 GPUs in use).
Because every prefetch mode was searched in the same rounds on the same index, node load affects
all modes alike; one slow round in `sift-128-euclidean.float.rep2.log` (mode 0 at 16,879 QPS at
ef=10 against ~24,000 in the other rounds) is why some SIFT float maxima are high.
