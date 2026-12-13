#!/bin/bash
# Graph quality vs node load: builds the same dataset's index with 1 and with N threads in ONE process,
# then searches the two indexes in alternating rounds (vecdex bench --threads-ab). A QPS gap that holds
# in every round comes from the graphs; one that moves with time comes from the node's load.
# Runs from its own checkout so the main benchmark's binary is untouched:
#   git -C ~/vecdex worktree add --detach ~/vecdex-diag <commit>
#   VX_SRC=~/vecdex-diag VX_SKIP_PIP=1 sbatch --export=ALL bench/ada/build.sbatch
#   VX_SRC=~/vecdex-diag VX_DATASET=glove-100-angular sbatch --export=ALL bench/ada/threads_ab.sbatch
#SBATCH --job-name=vdx-threads-ab
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=06:00:00
#SBATCH --output=vdx-threads-ab-%j.log
set -euo pipefail
source "${VX_SRC:?set VX_SRC to the diagnostic checkout}/bench/ada/env.sh"
: "${VX_DATASET:?set VX_DATASET}"
OUT=$VX_SRC/results/raw/threads-ab-$VX_DATASET-$SLURM_JOB_ID
mkdir -p "$OUT"
node_load() { echo "node CPUs allocated/idle/other/total: $(sinfo -h -n "$(hostname)" -o %C); $(scontrol show node "$(hostname)" | grep -o -E 'AllocTRES=[^ ]*') (includes this job; squeue hides other users' jobs)"; }
{
  vx_node_info
  echo "vecdex commit: $(git -C "$VX_SRC" rev-parse HEAD) (last code change: $(vx_code_rev))"
  echo "slurm job: $SLURM_JOB_ID on $SLURM_JOB_NODELIST, ${SLURM_CPUS_PER_TASK} CPUs"
  node_load
} | tee "$OUT/env.txt"
vx_require_tested_build
metric=$(vx_fetch_dataset "$VX_DATASET")
d=$VX_DATA/$VX_DATASET
"$VX_BUILD/vecdex" bench --base "$d/base.fvecs" --queries "$d/query.fvecs" --truth "$d/gt.ivecs" --metric "$metric" \
  --m 16 --ef-construction 200 --k 10 --ef 10,20,40,80,120,200,400,600,800 \
  --threads-ab "1,$SLURM_CPUS_PER_TASK" --rounds "${VX_ROUNDS:-5}" | tee "$OUT/threads-ab.log"
node_load | sed 's/^/at the end, /' | tee -a "$OUT/env.txt"
echo "threads-ab OK: $OUT"
