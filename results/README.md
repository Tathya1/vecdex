# Results

Benchmarks of vecdex against hnswlib on ANN-Benchmarks' `sift-128-euclidean` and `glove-100-angular`,
run on the Ada cluster (IIIT Hyderabad) with the jobs in [`../bench/ada/`](../bench/ada/). The README's
benchmark section summarizes them; the setup is stated at the top of each file.

| File | What |
|---|---|
| [`ada-after-prefetch.md`](ada-after-prefetch.md) / `.json` | vecdex (current code, prefetching on) vs hnswlib: recall@10 vs QPS, int8, build time, memory |
| [`ada-before-prefetch.md`](ada-before-prefetch.md) / `.json` | the same before prefetching (code `9d477df`) |
| [`prefetch.md`](prefetch.md) / `.json` | prefetch modes on the same index, 15 paired rounds per case |
| [`threads-ab.md`](threads-ab.md) | 1- vs 16-thread-built graphs in one process: graph quality vs node load vs NUMA |
| [`node-load.tsv`](node-load.tsv) | each benchmark node's CPU allocation (`sinfo`), sampled every 5 minutes |
| `raw/<dataset>-<job>/` | every run: `runs.jsonl` (parsed numbers, peak RSS, command), `logs/`, `env.txt`, hnswlib's build log, `NOTE.md` |
| `raw/prefetch-129561/`, `raw/threads-ab-*/`, `raw/numa-ab-*/` | the experiments' logs |
| `intro/` | the headers of the two summary pages |

Regenerate the summaries with:

```bash
python3 tools/summarize_bench.py results/raw/sift-128-euclidean-129558 results/raw/glove-100-angular-129559 \
  --json results/ada-before-prefetch.json --md results/ada-before-prefetch.md --intro results/intro/before-prefetch.md
python3 tools/summarize_bench.py results/raw/sift-128-euclidean-129607 results/raw/glove-100-angular-129722 \
  results/raw/glove-100-angular-129723 --json results/ada-after-prefetch.json --md results/ada-after-prefetch.md \
  --intro results/intro/after-prefetch.md
python3 tools/summarize_prefetch.py results/raw/prefetch-129561 --md results/prefetch.md --json results/prefetch.json
python3 tools/summarize_threads_ab.py results/raw/numa-ab-glove-100-angular-129622/*.log
```
