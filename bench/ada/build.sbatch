#!/bin/bash
# Builds vecdex on an Ada compute node, runs the tests (gated on ctest's exit code), and installs the
# Python packages the benchmark needs. No GPU is requested.
#   cd ~/vecdex && sbatch bench/ada/build.sbatch
#SBATCH --job-name=vdx-build
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=00:30:00
#SBATCH --output=vdx-build-%j.log
set -euo pipefail
source "${VX_SRC:-$HOME/vecdex}/bench/ada/env.sh"
vx_node_info
NJ=${SLURM_CPUS_PER_TASK:-8}

CODE_REV=$(vx_code_rev)
echo "vecdex commit: $(git -C "$VX_SRC" rev-parse HEAD) (last code change: $CODE_REV)"
if [[ -n $(git -C "$VX_SRC" status --porcelain -- $VX_CODE_PATHS) ]]; then
  echo "uncommitted changes in $VX_CODE_PATHS; refusing to mark a dirty tree as tested" >&2
  exit 1
fi
rm -f "$VX_BUILD/CTEST_PASSED"
# Portable build: the wide distance kernels are picked at run time from CPUID; nothing else is tuned
# for the node.
cmake -S "$VX_SRC" -B "$VX_BUILD" -DCMAKE_BUILD_TYPE=Release -DVECDEX_NATIVE=OFF
cmake --build "$VX_BUILD" -j "$NJ"
ntests=$(cd "$VX_BUILD" && ctest -N | sed -n 's/^Total Tests: //p')
if [[ $ntests != 1 ]]; then
  echo "expected 1 ctest test (unit), found '$ntests'" >&2
  exit 1
fi
set +e
(cd "$VX_BUILD" && ctest --output-on-failure --no-tests=error)
rc=$?
set -e
echo "ctest exit code: $rc"
if [[ $rc -ne 0 ]]; then
  echo "ctest failed; not marking the build as usable" >&2
  exit "$rc"
fi
echo "$CODE_REV" > "$VX_BUILD/CTEST_PASSED"

# Python packages for the converter and the hnswlib comparison. hnswlib is only published as source,
# so pip compiles it here; bench.sbatch recompiles it on the benchmark node (its setup.py adds
# -march=native, which must match the CPU it runs on).
# VX_SKIP_PIP=1 skips this, e.g. while benchmark jobs are using the installed packages.
if [[ -n ${VX_SKIP_PIP:-} ]]; then echo "build OK (pip skipped)"; exit 0; fi
"$VX_PY" -m pip install --user --upgrade hnswlib h5py numpy
"$VX_PY" -c 'import hnswlib, h5py, numpy; print("hnswlib", getattr(hnswlib, "__version__", "?"), "h5py", h5py.__version__, "numpy", numpy.__version__)'
"$VX_PY" -m pip show hnswlib | grep -E '^(Name|Version|Location)'
echo "build OK"
