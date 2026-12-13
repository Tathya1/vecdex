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
- hnswlib 0.8.0 is published on PyPI only as source, so pip compiles it on the node that installs it.
  `bench.sbatch` recompiles it on the benchmark node into a job-private directory and records the
  compiler commands in `env.txt`.
- `perf` is not installed on the compute nodes and `kernel.perf_event_paranoid` is 4, so hardware
  counters are not available to user jobs.

## Log

- 2026-12-13, build job 129423 (gnode006, Ubuntu 22.04, GCC 11.4.0, CMake 3.22.1): `ctest` 1/1 passed
  (exit code 0) at code revision `4faa040`; Release build with `-DVECDEX_NATIVE=OFF`. `pip install --user`
  installed hnswlib 0.8.0 (built from source), h5py 3.16.0; numpy 2.2.6 was already installed.
