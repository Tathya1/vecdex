#!/bin/bash
# Downloads and converts the ANN-Benchmarks datasets into this node's /scratch, then checks the
# published ground truth against vecdex's exact search on the first 200 queries.
#   cd ~/vecdex && sbatch bench/ada/data.sbatch
#SBATCH --job-name=vdx-data
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=01:00:00
#SBATCH --output=vdx-data-%j.log
set -euo pipefail
source "${VX_SRC:-$HOME/vecdex}/bench/ada/env.sh"
vx_node_info
vx_require_tested_build
for name in $VX_DATASETS; do
  metric=$(vx_fetch_dataset "$name")
  d=$VX_DATA/$name
  ls -l "$VX_DATA/$name.hdf5" "$d"
  for f in base.fvecs query.fvecs gt.ivecs; do "$VX_BUILD/vecdex" info "$d/$f" | head -1; done
  # Exact top-10 for the first 200 queries with vecdex's brute force; recall@10 of the published
  # neighbours against it should be ~1 (ties can make it slightly lower).
  "$VX_PY" - "$d" <<'PY'
import sys, numpy as np
d = sys.argv[1]
raw = np.fromfile(f"{d}/query.fvecs", dtype=np.int32)
raw.reshape(-1, raw[0] + 1)[:200].tofile(f"{d}/query200.fvecs")
raw = np.fromfile(f"{d}/gt.ivecs", dtype=np.int32)
raw.reshape(-1, raw[0] + 1)[:200].tofile(f"{d}/gt200_published.ivecs")
PY
  "$VX_BUILD/vecdex" gt --base "$d/base.fvecs" --queries "$d/query200.fvecs" --k 10 --metric "$metric" \
    --threads "${SLURM_CPUS_PER_TASK:-8}" --out "$d/gt200_vecdex.ivecs"
  echo -n "$name ($metric): published ground truth vs vecdex exact search, first 200 queries: "
  "$VX_BUILD/vecdex" recall --result "$d/gt200_published.ivecs" --truth "$d/gt200_vecdex.ivecs" --k 10
done
echo "--- datasets.sha256"
cat "$VX_SUMS"
echo "data OK"
