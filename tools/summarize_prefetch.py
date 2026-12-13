#!/usr/bin/env python3
"""Summarizes the logs of `vecdex bench --prefetch-ab` (bench/ada/prefetch.sbatch).

    python3 tools/summarize_prefetch.py results/raw/prefetch-123 --md out.md --json out.json

Logs are named <dataset>.<variant>.rep<N>.log; each holds one index build and R rounds in which every
prefetch mode searched the same index. For each (dataset, variant, ef, mode) this reports the median
QPS over all rounds of all builds, and the speedup over mode 0 computed per round (mode m's QPS in
round r divided by mode 0's QPS in the same round of the same build): its median, min and max, and
in how many of the paired rounds it was above 1. Recall must be identical across modes; it is checked.
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics

LINE = re.compile(r"round=(\d+) prefetch=(\d+) ef=(\d+)\s+recall@\d+=([\d.]+) qps=(\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--md", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    qps = collections.defaultdict(dict)    # (ds, variant, ef, mode) -> {(rep, round): qps}
    recall = collections.defaultdict(set)  # (ds, variant, rep, ef) -> {recall}
    builds = collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(a.dir, "*.rep*.log"))):
        ds, variant, rep = re.match(r"(.+)\.(float|int8-only)\.rep(\d+)\.log", os.path.basename(path)).groups()
        for line in open(path):
            if line.startswith("vecdex build:"):
                builds[(ds, variant)].append(float(line.split()[2]))
            m = LINE.match(line)
            if m:
                rnd, mode, ef = int(m[1]), int(m[2]), int(m[3])
                qps[(ds, variant, ef, mode)][(int(rep), rnd)] = int(m[5])
                recall[(ds, variant, int(rep), ef)].add(m[4])
    bad = {k: v for k, v in recall.items() if len(v) != 1}
    if bad:
        raise SystemExit(f"recall differs between prefetch modes: {bad}")
    rows = []
    for (ds, variant, ef, mode) in sorted(qps):
        if mode == 0:
            continue
        base, cur = qps[(ds, variant, ef, 0)], qps[(ds, variant, ef, mode)]
        ratios = [cur[k] / base[k] for k in sorted(cur)]
        rows.append({"dataset": ds, "variant": variant, "ef": ef, "mode": mode,
                     "qps_mode0_median": statistics.median(base.values()), "qps_median": statistics.median(cur.values()),
                     "speedup_median": statistics.median(ratios), "speedup_min": min(ratios), "speedup_max": max(ratios),
                     "rounds_faster": sum(r > 1 for r in ratios), "rounds": len(ratios),
                     "recall": sorted({next(iter(recall[(ds, variant, rep, ef)])) for rep, _ in cur})})
    with open(a.json, "w") as f:
        json.dump({"builds_s": {f"{k[0]}/{k[1]}": v for k, v in builds.items()}, "rows": rows}, f, indent=1)
    out = ["| dataset | search | ef | recall@10 | QPS, no prefetch | mode 1: QPS, speedup median [min-max], rounds faster | "
           "mode 2: QPS, speedup median [min-max], rounds faster |", "|---|---|---|---|---|---|---|"]
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["dataset"], r["variant"], r["ef"])][r["mode"]] = r
    for (ds, variant, ef), modes in sorted(by.items()):
        cells = []
        for m in (1, 2):
            r = modes[m]
            cells.append(f"{r['qps_median']:,.0f}, {r['speedup_median'] - 1:+.1%} [{r['speedup_min'] - 1:+.1%} to "
                         f"{r['speedup_max'] - 1:+.1%}], {r['rounds_faster']}/{r['rounds']}")
        rec = "/".join(modes[1]["recall"])
        out.append(f"| {ds} | {variant} | {ef} | {rec} | {modes[1]['qps_mode0_median']:,.0f} | {cells[0]} | {cells[1]} |")
    with open(a.md, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
