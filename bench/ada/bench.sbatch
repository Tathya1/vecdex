#!/bin/bash
# vecdex vs hnswlib on one ANN-Benchmarks dataset, on one Ada CPU node (no GPU requested).
#   cd ~/vecdex && sbatch --export=ALL,VX_DATASET=sift-128-euclidean bench/ada/bench.sbatch
# Needs a passing build.sbatch for the current code revision. Fetches the dataset into this node's
# /scratch, compiles hnswlib on this node, then runs bench/ada/run_bench.py (3 interleaved reps of
# every configuration). Results go to results/raw/<dataset>-<job id>/ in the repo.
#SBATCH --job-name=vdx-bench
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=24:00:00
#SBATCH --output=vdx-bench-%j.log
set -euo pipefail
source "${VX_SRC:-$HOME/vecdex}/bench/ada/env.sh"
: "${VX_DATASET:?set VX_DATASET, e.g. sift-128-euclidean}"
OUT=$VX_SRC/results/raw/$VX_DATASET-$SLURM_JOB_ID
mkdir -p "$OUT"
{
  vx_node_info
  echo "vecdex commit: $(git -C "$VX_SRC" rev-parse HEAD) (last code change: $(vx_code_rev))"
  echo "slurm job: $SLURM_JOB_ID on $SLURM_JOB_NODELIST, ${SLURM_CPUS_PER_TASK} CPUs"
  echo "other jobs on this node: $(squeue -h -w "$(hostname)" -o '%i %C' | grep -v "^$SLURM_JOB_ID " | awk '{n++; c+=$2} END {print n+0 " jobs, " c+0 " CPUs"}')"
} | tee "$OUT/env.txt"
vx_require_tested_build
metric=$(vx_fetch_dataset "$VX_DATASET")
echo "dataset: $VX_DATASET metric=$metric sha256=$(grep " $VX_DATASET.hdf5\$" "$VX_SUMS" | cut -d' ' -f1)" | tee -a "$OUT/env.txt"

# hnswlib is compiled on this node into a job-private directory (put first on PYTHONPATH), so the
# extension is built for this CPU and two jobs on different nodes cannot overwrite each other's copy.
PYLIB=/scratch/$USER/vdx-pylib-$SLURM_JOB_ID
rm -rf "$PYLIB"
"$VX_PY" -m pip install --target "$PYLIB" --no-deps --no-cache-dir --no-binary hnswlib -v hnswlib==0.8.0 \
  > "$OUT/hnswlib-build.log" 2>&1
export PYTHONPATH=$PYLIB
{
  echo "hnswlib: pip install --target (no binary, no cache) hnswlib==0.8.0, compiled on this node; compile commands:"
  grep -E '^\s*(x86_64-linux-gnu-)?(gcc|g\+\+|c\+\+)' "$OUT/hnswlib-build.log" | sed 's/^ */  /' | sort -u
  "$VX_PY" -c 'import hnswlib, numpy; print("python modules: hnswlib", hnswlib.__file__, "numpy", numpy.__version__, numpy.__file__)'
} | tee -a "$OUT/env.txt"

"$VX_PY" "$VX_SRC/bench/ada/run_bench.py" --vecdex "$VX_BUILD/vecdex" --compare "$VX_SRC/tools/compare_hnswlib.py" \
  --python "$VX_PY" --data "$VX_DATA/$VX_DATASET" --name "$VX_DATASET" --metric "$metric" \
  --threads "$SLURM_CPUS_PER_TASK" --reps "${VX_REPS:-3}" --out "$OUT" --scratch "$VX_DATA" ${VX_ONLY:+--only $VX_ONLY}
echo "other jobs on this node at the end: $(squeue -h -w "$(hostname)" -o '%i %C' | grep -v "^$SLURM_JOB_ID " | awk '{n++; c+=$2} END {print n+0 " jobs, " c+0 " CPUs"}')" | tee -a "$OUT/env.txt"
rm -rf "$PYLIB"
echo "bench OK: $OUT"
