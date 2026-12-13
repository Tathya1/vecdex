#!/bin/bash
# M3 experiment: does prefetching the next neighbour in the level-0 search loop help on a 1M-vector
# index? Runs on its own checkout and build directory so the main benchmark's binary is untouched:
#   git -C ~/vecdex worktree add ~/vecdex-m3 m3-prefetch
#   VX_SRC=~/vecdex-m3 sbatch --export=ALL bench/ada/build.sbatch      # build + ctest gate
#   VX_SRC=~/vecdex-m3 sbatch --export=ALL bench/ada/prefetch.sbatch
# Each repetition builds one index, then searches it with prefetch modes 0, 1, 2 in interleaved rounds
# (vecdex bench --prefetch-ab), so all modes walk the same graph. Float and int8-only search.
#SBATCH --job-name=vdx-prefetch
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=12:00:00
#SBATCH --output=vdx-prefetch-%j.log
set -euo pipefail
source "${VX_SRC:?set VX_SRC to the experiment checkout}/bench/ada/env.sh"
OUT=$VX_SRC/results/raw/prefetch-$SLURM_JOB_ID
mkdir -p "$OUT"
{
  vx_node_info
  echo "vecdex commit: $(git -C "$VX_SRC" rev-parse HEAD) (last code change: $(vx_code_rev))"
  echo "slurm job: $SLURM_JOB_ID on $SLURM_JOB_NODELIST, ${SLURM_CPUS_PER_TASK} CPUs"
  echo "perf: $(command -v perf || echo 'not installed'); kernel.perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid)"
  echo "node CPUs allocated/idle/other/total: $(sinfo -h -n "$(hostname)" -o %C); $(scontrol show node "$(hostname)" | grep -o -E 'AllocTRES=[^ ]*') (includes this job; squeue hides other users' jobs)"
} | tee "$OUT/env.txt"
vx_require_tested_build
for name in ${VX_PREFETCH_DATASETS:-sift-128-euclidean glove-100-angular}; do
  metric=$(vx_fetch_dataset "$name")
  d=$VX_DATA/$name
  for rep in 1 2 3; do
    for variant in float int8-only; do
      extra=()
      [[ $variant == int8-only ]] && extra=(--quantize int8 --drop-full 1)
      log=$OUT/$name.$variant.rep$rep.log
      echo "[$(date +%T)] $name $variant rep $rep"
      "$VX_BUILD/vecdex" bench --base "$d/base.fvecs" --queries "$d/query.fvecs" --truth "$d/gt.ivecs" --metric "$metric" \
        --m 16 --ef-construction 200 --k 10 --threads "$SLURM_CPUS_PER_TASK" --ef 10,40,120,400 \
        --prefetch-ab 0,1,2 --rounds 5 "${extra[@]}" > "$log"
      grep -c '^round=' "$log"
    done
  done
done
echo "prefetch OK: $OUT"
