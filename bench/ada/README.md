# CPU benchmarks on Ada (IIIT Hyderabad HPC)

Scripts for the vecdex vs hnswlib benchmarks in [`results/`](../../results). Settings and the facts
they rely on are in [`env.sh`](env.sh). No GPU is requested.

```bash
# on the login node
git clone https://github.com/Tathya1/vecdex ~/vecdex && cd ~/vecdex
sbatch bench/ada/build.sbatch        # build (Release, -DVECDEX_NATIVE=OFF), ctest gate, pip install --user hnswlib h5py numpy
sbatch bench/ada/data.sbatch         # download + convert sift-128-euclidean and glove-100-angular into /scratch, check them
sbatch --export=ALL,VX_DATASET=sift-128-euclidean bench/ada/bench.sbatch
sbatch --export=ALL,VX_DATASET=glove-100-angular  bench/ada/bench.sbatch
python3 tools/summarize_bench.py results/raw/<dataset>-<job> ... --json results/X.json --md results/X.md
```

Experiments that must not disturb a running benchmark use their own checkout and build directory
(`git worktree add --detach ~/vecdex-<name> <commit>`, then `VX_SRC=~/vecdex-<name> VX_SKIP_PIP=1
sbatch --export=ALL bench/ada/build.sbatch`): [`prefetch.sbatch`](prefetch.sbatch) (prefetch modes on
one index), [`threads_ab.sbatch`](threads_ab.sbatch) and [`numa_ab.sbatch`](numa_ab.sbatch) (1- vs
16-thread-built graphs in one process).

What these scripts rely on. All of it was checked on the cluster on 2026-12-13; the
[wiki](https://hpc.iiit.ac.in/wiki/) still describes the old `u18` modules and partitions.

- Slurm account `irel` (QoS `normal`), partition `u22`. `u22-cpu` only admits another account. The
  `u22` nodes seen so far are 2 x Xeon E5-2640 v4 (Broadwell, 10 cores each, hyper-threading, AVX2 + FMA,
  no AVX-512), 128 GB, with GPUs that these jobs do not request. Other users' jobs share the node.
- Slurm allocates whole cores (`CR_CORE_MEMORY`), so `--cpus-per-task=16` is 8 physical cores and
  their hyper-thread siblings; at most 3000 MB per CPU.
- The login node is Rocky Linux 9; compute nodes are Ubuntu 22.04 with GCC 11.4, CMake 3.22 and
  Python 3.10 (`/usr/bin/python3`, used for `pip install --user`). The `module` command does not work in
  non-login job shells, and nothing here needs a module.
- Compute nodes have direct internet. `/scratch` is node-local (purged after 7 days), so the benchmark
  job fetches the datasets onto its own node and checks them against [`datasets.sha256`](datasets.sha256).
- ann-benchmarks.com (behind Cloudflare) throttles downloads to Ada: about 50 KB/s per connection in a
  first test, then about 14 KB/s in total over 16 connections, against about 4 MB/s from outside. It
  also answers 403 to Python's default User-Agent. Its files are S3 multipart uploads (8 MiB parts),
  so the ETag identifies the content: [`fetch_ranged.py`](fetch_ranged.py) downloads in parallel ranges
  and checks the ETag, or with `--verify-only` checks a copy made elsewhere. The copies used here were
  downloaded outside Ada, copied to `~/vecdex-hdf5/`, and accepted on the node only after matching the
  server's ETag and the SHA-256 in `datasets.sha256`.
- hnswlib 0.8.0 is published on PyPI only as source, so pip compiles it on the node that installs it.
  `bench.sbatch` recompiles it on the benchmark node into a job-private directory and records the
  compiler commands in `env.txt`.
- `perf` is not installed on the compute nodes and `kernel.perf_event_paranoid` is 4, so hardware
  counters are not available to user jobs.
- Ada sets `PrivateData=jobs`: `squeue` shows only your own jobs, so it cannot tell whether a node is
  shared. `sinfo -n <node> -o %C` (allocated/idle/other/total CPUs) can; the nodes used here had 16 to
  40 of their 40 CPUs allocated while the benchmarks ran. `kernel.numa_balancing` is 1.
- Accounts: `irel` (QoS `normal`) has a group limit of 120 CPUs shared by everyone in it; jobs wait
  with `AssocGrpCpuLimit` when it is full. `research` (QoS `low`) allows 10 CPUs and 32 GB per user
  and 5 jobs, and was free when `irel` was full.

## Log

- 2026-12-13, build job 129423 (gnode006, Ubuntu 22.04, GCC 11.4.0, CMake 3.22.1): `ctest` 1/1 passed
  (exit code 0) at code revision `4faa040`; Release build with `-DVECDEX_NATIVE=OFF`. `pip install --user`
  installed hnswlib 0.8.0 (built from source), h5py 3.16.0; numpy 2.2.6 was already installed.
- 2026-12-13, data jobs 129433 and 129449 cancelled: the download from ann-benchmarks.com stalled (24 MiB
  of 525 MiB in 30 min). Job 129447 failed within 2 s on HTTP 403 (Python's default User-Agent), and
  its dataset function carried on and recorded an empty SHA-256, because errexit does not apply inside
  `$(...)`; every step of `vx_fetch_dataset` now checks its own status.
- 2026-12-13, data job 129554 (gnode006): both HDF5 files matched ann-benchmarks.com's ETags
  (sift `2bf1ef4c...-63`, glove `9ef1a69a...-58`) and `datasets.sha256`. sift-128-euclidean: 1,000,000 x
  128 base, 10,000 queries, L2. glove-100-angular: 1,183,514 x 100 base, 10,000 queries, cosine. Published
  ground truth vs vecdex's exact search on the first 200 queries, recall@10: sift 0.9995 (1 of 2,000
  neighbours differs; not investigated, distance ties are the likely cause), glove 1.0000.
- 2026-12-13, benchmark jobs 129558 (sift, gnode011) and 129559 (glove, gnode056), code `9d477df`
  (no prefetching): 18 runs each, all exit code 0. Results: `results/ada-before-prefetch.*`.
- 2026-12-13, prefetch experiment job 129561 (gnode060, code `0b71c52`, built by 129560): 3 builds x
  5 rounds per dataset and search mode. Prefetch mode 2 made the default in `27bfb0e`. Results:
  `results/prefetch.*`.
- 2026-12-14, diagnosis jobs 129582 (gnode082, code `856ed1f`) and 129622 (gnode035, code `5b57968`):
  1- vs 16-thread-built GloVe graphs in one process. Results: `results/threads-ab.md`.
- 2026-12-14, benchmark jobs with prefetching (code `cfa1937`, built by 129606): 129607 (sift,
  gnode088); glove split into 129722 (1-thread builds, account `research`, gnode006) and 129723
  (16-thread builds, gnode011) after the full job 129617 waited on `irel`'s CPU limit and was
  cancelled. Results: `results/ada-after-prefetch.*`.
