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
python3 tools/summarize_bench.py results/raw/* --json results/ada.json --md results/ada.md
```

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
