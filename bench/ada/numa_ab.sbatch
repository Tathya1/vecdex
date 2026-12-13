#!/bin/bash
# Follow-up to threads_ab.sbatch: is the slower search on a 16-thread-built GloVe index the graph or
# where its memory sits? 24 CPUs are requested, more than one socket's 20 hardware threads, so the
# job spans both sockets. The same --threads-ab comparison runs twice: (A) on all the job's CPUs,
# (B) confined with taskset to the job's CPUs on one socket, where every thread, and so every page
# the kernel's NUMA balancing places, is on one node. Each run also prints distance evaluations per
# query for each graph (untimed), which depends only on the graph.
#   VX_SRC=<checkout> VX_DATASET=glove-100-angular sbatch --export=ALL bench/ada/numa_ab.sbatch
#SBATCH --job-name=vdx-numa-ab
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=06:00:00
#SBATCH --output=vdx-numa-ab-%j.log
set -euo pipefail
source "${VX_SRC:?set VX_SRC}/bench/ada/env.sh"
: "${VX_DATASET:?set VX_DATASET}"
OUT=$VX_SRC/results/raw/numa-ab-$VX_DATASET-$SLURM_JOB_ID
mkdir -p "$OUT"
node_load() { echo "node CPUs allocated/idle/other/total: $(sinfo -h -n "$(hostname)" -o %C); $(scontrol show node "$(hostname)" | grep -o -E 'AllocTRES=[^ ]*') (includes this job; squeue hides other users' jobs)"; }
# The job's CPUs on the socket that holds most of them.
mine=$(taskset -pc $$ | sed 's/.*: //')
one_socket=$(lscpu -p=CPU,SOCKET | grep -v '^#' | "$VX_PY" -c '
import sys
mine = set()
for part in sys.argv[1].split(","):
    a, _, b = part.partition("-")
    mine.update(range(int(a), int(b or a) + 1))
by = {}
for line in sys.stdin:
    cpu, sock = map(int, line.split(","))
    if cpu in mine:
        by.setdefault(sock, []).append(cpu)
best = max(by.values(), key=len)
print(",".join(map(str, sorted(best))))' "$mine")
{
  vx_node_info
  echo "vecdex commit: $(git -C "$VX_SRC" rev-parse HEAD) (last code change: $(vx_code_rev))"
  echo "slurm job: $SLURM_JOB_ID on $SLURM_JOB_NODELIST, ${SLURM_CPUS_PER_TASK} CPUs: $mine; one socket: $one_socket"
  echo "kernel.numa_balancing=$(cat /proc/sys/kernel/numa_balancing)"
  node_load
} | tee "$OUT/env.txt"
vx_require_tested_build
metric=$(vx_fetch_dataset "$VX_DATASET")
d=$VX_DATA/$VX_DATASET
args=(bench --base "$d/base.fvecs" --queries "$d/query.fvecs" --truth "$d/gt.ivecs" --metric "$metric"
      --m 16 --ef-construction 200 --k 10 --ef 10,40,120,400,800 --threads-ab 1,16 --rounds 5 --prefetch 0)
echo "[$(date +%T)] A: all job CPUs ($mine)"
"$VX_BUILD/vecdex" "${args[@]}" | tee "$OUT/A-all-cpus.log"
node_load | tee -a "$OUT/env.txt"
echo "[$(date +%T)] B: one socket ($one_socket)"
taskset -c "$one_socket" "$VX_BUILD/vecdex" "${args[@]}" | tee "$OUT/B-one-socket.log"
node_load | sed 's/^/at the end, /' | tee -a "$OUT/env.txt"
echo "numa-ab OK: $OUT"
