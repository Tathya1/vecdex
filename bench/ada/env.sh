# Shared settings for the vecdex CPU benchmarks on Ada (IIIT Hyderabad HPC). Sourced by the other scripts.
# Checked on the live cluster on 2026-12-13 (the wiki still lists the old u18 modules and partitions).
#
# - Slurm account irel (QoS normal). u22-cpu only admits another account, so jobs run on u22 nodes
#   (Ubuntu 22.04, 2 x 10-core Xeon, 40 hardware threads, GPUs) without requesting a GPU.
# - Slurm allocates whole cores (CR_CORE_MEMORY): --cpus-per-task=16 gives 8 physical cores and their
#   hyper-thread siblings. At most 3000 MB per CPU.
# - The login node is Rocky Linux 9, so everything is built on a compute node. Compute nodes have
#   direct internet. /scratch is node-local (purged after 7 days); $HOME is NFS and visible everywhere.
# - perf is not installed on the compute nodes and kernel.perf_event_paranoid=4, so hardware counters
#   are not available to unprivileged jobs.

VX_ACCOUNT=${VX_ACCOUNT:-irel}
VX_PARTITION=${VX_PARTITION:-u22}
VX_SRC=${VX_SRC:-$HOME/vecdex}
VX_BUILD=${VX_BUILD:-$VX_SRC/build-ada}
# The system Python of the Ubuntu 22.04 compute nodes (3.10); `pip install --user` puts packages in
# ~/.local/lib/python3.10, which no other Python on the cluster uses.
VX_PY=${VX_PY:-/usr/bin/python3}
VX_DATA=${VX_DATA:-/scratch/$USER/vecdex-data}

# The ctest gate is tied to the last commit that changed compiled code, so doc/script-only commits
# keep a tested build.
VX_CODE_PATHS="CMakeLists.txt src include tests tools/vecdex_cli.cpp bench/bench_distance.cpp"
vx_code_rev() { (cd "$VX_SRC" && git log -1 --format=%H -- $VX_CODE_PATHS); }

# Fails unless build.sbatch recorded a passing ctest for the current code revision on a clean tree.
vx_require_tested_build() {
  if [[ -n $(git -C "$VX_SRC" status --porcelain -- $VX_CODE_PATHS) ]]; then
    echo "uncommitted changes in $VX_CODE_PATHS" >&2; return 1
  fi
  local want; want=$(vx_code_rev)
  if [[ ! -f $VX_BUILD/CTEST_PASSED || $(cat "$VX_BUILD/CTEST_PASSED") != "$want" ]]; then
    echo "no passing ctest recorded for code revision $want; run build.sbatch first" >&2; return 1
  fi
}

vx_node_info() {
  echo "node: $(hostname)  $(grep PRETTY_NAME /etc/os-release | cut -d= -f2)  kernel $(uname -r)"
  echo "cpu: $(lscpu | sed -n 's/^Model name: *//p'), $(lscpu | sed -n 's/^Socket(s): *//p') sockets x $(lscpu | sed -n 's/^Core(s) per socket: *//p') cores x $(lscpu | sed -n 's/^Thread(s) per core: *//p') threads, L3 $(lscpu | sed -n 's/^L3 cache: *//p')"
  echo "simd: $(grep -o -w -E 'avx2|fma|avx512f' /proc/cpuinfo | sort -u | tr '\n' ' ')"
  echo "job cpus: $(taskset -pc $$ | sed 's/.*: //') (SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset})"
  echo "gcc: $(gcc --version | head -1)"
  echo "cmake: $(cmake --version | head -1)"
  echo "python: $VX_PY $($VX_PY --version 2>&1)"
}

# ANN-Benchmarks datasets (http://ann-benchmarks.com). The site publishes no checksums; each download is
# checked against the server's S3 multipart ETag, and the SHA-256 of the first download is recorded in
# datasets.sha256, which every later copy must match.
VX_DATASETS="sift-128-euclidean glove-100-angular"
VX_DATA_URL=${VX_DATA_URL:-http://ann-benchmarks.com}
VX_SUMS=$VX_SRC/bench/ada/datasets.sha256
# Downloading on Ada fell to ~14 KB/s (2026-12-13), so the HDF5 files can be copied into this NFS
# directory instead; vx_fetch_dataset checks them against the server's ETag before use.
VX_HDF5_DIR=${VX_HDF5_DIR:-$HOME/vecdex-hdf5}

# Downloads $1.hdf5 into $VX_DATA (unless a verified copy is there) and converts it to
# $VX_DATA/$1/{base.fvecs,query.fvecs,gt.ivecs}. Prints the metric for vecdex/hnswlib on the last line.
vx_fetch_dataset() {
  local name=$1 h5=$VX_DATA/$1.hdf5 out=$VX_DATA/$1 sum expected
  mkdir -p "$VX_DATA" || return 1
  # Every step checks its status: errexit does not apply inside $(vx_fetch_dataset ...).
  if [[ ! -f $h5 && -f $VX_HDF5_DIR/$name.hdf5 ]]; then
    # A copy downloaded elsewhere: accepted only if it matches the server's ETag.
    cp "$VX_HDF5_DIR/$name.hdf5" "$h5.part" || return 1
    "$VX_PY" -I "$VX_SRC/bench/ada/fetch_ranged.py" --verify-only "$VX_DATA_URL/$name.hdf5" "$h5.part" >&2 || return 1
    mv "$h5.part" "$h5" || return 1
  elif [[ ! -f $h5 ]]; then
    # Parallel ranges, verified against the server's multipart ETag (see fetch_ranged.py).
    "$VX_PY" -I "$VX_SRC/bench/ada/fetch_ranged.py" "$VX_DATA_URL/$name.hdf5" "$h5" >&2 || return 1
  fi
  sum=$(sha256sum "$h5" | cut -d' ' -f1) && [[ ${#sum} == 64 ]] || { echo "cannot hash $h5" >&2; return 1; }
  expected=$(sed -n "s/^\([0-9a-f]\{64\}\)  $name\.hdf5\$/\1/p" "$VX_SUMS" 2>/dev/null)
  if [[ -n $expected ]]; then
    [[ $sum == "$expected" ]] || { echo "SHA-256 mismatch for $h5: $sum, expected $expected" >&2; return 1; }
  else
    echo "$sum  $name.hdf5" >> "$VX_SUMS" || return 1
    echo "recorded SHA-256 of $name.hdf5 (first download): $sum" >&2
  fi
  if [[ ! -f $out/gt.ivecs || $out/gt.ivecs -ot $h5 ]]; then
    "$VX_PY" "$VX_SRC/tools/hdf5_to_vecs.py" "$h5" "$out" >&2 || return 1
  fi
  case $name in *-euclidean) echo l2 ;; *-angular) echo cosine ;; *) echo "unknown metric for $name" >&2; return 1 ;; esac
}
