#!/usr/bin/env python3
"""Summarizes `vecdex bench --threads-ab` logs (bench/ada/threads_ab.sbatch, numa_ab.sbatch).

    python3 tools/summarize_threads_ab.py LOG [LOG ...]    # markdown on stdout

For each log: the build line of every index, distance evaluations per query (if logged), and per ef
the QPS of each index in every round and the per-round ratio of the N-thread-built index to the
1-thread-built one (both searched in the same round of the same process), with its median.
"""
import collections
import re
import statistics
import sys

ROUND = re.compile(r"round=(\d+) build_threads=(\d+) ef=(\d+)\s+recall@\d+=([\d.]+) qps=(\d+)")
COST = re.compile(r"cost build_threads=(\d+) ef=(\d+)\s+distance_evals_per_query=([\d.]+)")


def summarize(path):
    qps = collections.defaultdict(dict)
    recall = collections.defaultdict(set)
    cost = {}
    builds = []
    for line in open(path):
        if line.startswith("vecdex build:"):
            builds.append(line.strip())
        m = ROUND.match(line)
        if m:
            rnd, t, ef = int(m[1]), int(m[2]), int(m[3])
            qps[ef][(rnd, t)] = int(m[5])
            recall[(ef, t)].add(m[4])
        m = COST.match(line)
        if m:
            cost[(int(m[1]), int(m[2]))] = float(m[3])
    threads = sorted({t for ef in qps for _, t in qps[ef]})
    one, many = threads[0], threads[-1]
    rounds = sorted({r for ef in qps for r, _ in qps[ef]})
    out = [f"`{path}`", "", "```"] + builds + ["```", ""]
    if cost:
        out += [f"| ef | distance evals/query, {one}-thread graph | {many}-thread graph | difference |", "|---|---|---|---|"]
        for ef in sorted({e for _, e in cost}):
            a, b = cost[(one, ef)], cost[(many, ef)]
            out.append(f"| {ef} | {a:,.1f} | {b:,.1f} | {b / a - 1:+.2%} |")
        out.append("")
    out += [f"| ef | recall@10 ({one} / {many}) | QPS {one}-thread graph, rounds {rounds[0]}-{rounds[-1]} | "
            f"QPS {many}-thread graph | {many}-thread vs {one}-thread, per round | median |", "|---|---|---|---|---|---|"]
    for ef in sorted(qps):
        a = [qps[ef][(r, one)] for r in rounds]
        b = [qps[ef][(r, many)] for r in rounds]
        ratios = [y / x - 1 for x, y in zip(a, b)]
        rec = f"{'/'.join(sorted(recall[(ef, one)]))} / {'/'.join(sorted(recall[(ef, many)]))}"
        out.append(f"| {ef} | {rec} | {', '.join(f'{x:,}' for x in a)} | {', '.join(f'{x:,}' for x in b)} | "
                   f"{', '.join(f'{x:+.1%}' for x in ratios)} | {statistics.median(ratios):+.1%} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print("\n".join(summarize(p) for p in sys.argv[1:]))
