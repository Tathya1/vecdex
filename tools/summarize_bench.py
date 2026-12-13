#!/usr/bin/env python3
"""Medians of the runs recorded by bench/ada/run_bench.py, as JSON and markdown tables.

    python3 tools/summarize_bench.py results/raw/sift-128-euclidean-123 ... --json results/ada.json --md results/ada.md

Each input directory holds runs.jsonl and env.txt. For every configuration (dataset, library, mode,
build threads) the median, min and max over the repetitions are reported for build time, peak RSS
and, per ef, recall@k and QPS. With an odd number of runs the median is one of the measured values.
"""
import argparse
import json
import os
import statistics


def stats(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs)}


def load(dirs):
    runs, envs = [], {}
    for d in dirs:
        with open(os.path.join(d, "runs.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                r["source"] = os.path.basename(os.path.normpath(d))
                runs.append(r)
        with open(os.path.join(d, "env.txt")) as f:
            envs[os.path.basename(os.path.normpath(d))] = f.read()
    return runs, envs


def summarize(runs):
    groups = {}
    for r in runs:
        if r["exit_code"] != 0:
            continue
        groups.setdefault((r["dataset"], r["library"], r["mode"], r["build_threads"]), []).append(r)
    out = []
    for (ds, lib, mode, bt), rs in sorted(groups.items()):
        s = {"dataset": ds, "library": lib, "mode": mode, "build_threads": bt, "search_threads": 1,
             "sources": sorted({r["source"] for r in rs}), "reps": len(rs),
             "build_s": stats([r["build_s"] for r in rs]), "peak_rss_mib": stats([r["peak_rss_mib"] for r in rs])}
        for key in ("vecdex_index_mib", "int8_vectors_mib", "int8_codes_mib", "int8_links_mib", "hnswlib_index_file_mib"):
            vals = [r[key] for r in rs if key in r]
            if vals:
                s[key] = stats(vals)
        kernels = {r.get("kernels") for r in rs if r.get("kernels")}
        if kernels:
            s["kernels"] = sorted(kernels)
        efs = sorted({e["ef"] for r in rs for e in r["ef"]})
        s["ef"] = []
        for ef in efs:
            pts = [e for r in rs for e in r["ef"] if e["ef"] == ef]
            s["ef"].append({"ef": ef, "recall": stats([p["recall"] for p in pts]), "qps": stats([p["qps"] for p in pts])})
        out.append(s)
    return out


def label(s):
    name = {"float": "float", "int8+rerank": "int8 + re-rank", "int8-only": "int8 only"}[s["mode"]]
    return f"{s['library']} {name}"


def find(summary, ds, lib, mode, bt):
    for s in summary:
        if (s["dataset"], s["library"], s["mode"], s["build_threads"]) == (ds, lib, mode, bt):
            return s
    return None


def ef_table(summary, ds, cols):
    present = [(title, s) for title, s in ((t, find(summary, ds, *c)) for t, c in cols) if s]
    if not present:
        return ""
    jobs = sorted({src.rsplit("-", 1)[-1] for _, s in present for src in s["sources"]})
    if len(jobs) > 1:
        raise SystemExit(f"table for {ds} would mix jobs {jobs}")
    head = "| ef | " + " | ".join(f"{t} recall@10 | {t} QPS" for t, _ in present) + " |"
    rows = [f"(job {jobs[0]})", "", head, "|---" * (1 + 2 * len(present)) + "|"]
    for i, ef in enumerate(e["ef"] for e in present[0][1]["ef"]):
        cells = []
        for _, s in present:
            p = s["ef"][i]
            assert p["ef"] == ef
            cells += [f"{p['recall']['median']:.4f}", f"{p['qps']['median']:,.0f}"]
        rows.append(f"| {ef} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def markdown(summary, envs, threads):
    lines = []
    for ds in sorted({s["dataset"] for s in summary}):
        lines += [f"### {ds}", ""]
        lines += ["Search: 1 thread. Median of the runs (n per column below); QPS rounded to the nearest whole query.", ""]
        lines += [f"**vecdex vs hnswlib, both indexes built with 1 thread:**", ""]
        lines += [ef_table(summary, ds, [("vecdex", ("vecdex", "float", 1)), ("hnswlib", ("hnswlib", "float", 1))]), ""]
        lines += [f"**vecdex float vs int8, indexes built with {threads} threads:**", ""]
        lines += [ef_table(summary, ds, [("float", ("vecdex", "float", threads)), ("int8 + re-rank", ("vecdex", "int8+rerank", threads)),
                                         ("int8 only", ("vecdex", "int8-only", threads))]), ""]
        lines += [f"**hnswlib vs vecdex, indexes built with {threads} threads:**", ""]
        lines += [ef_table(summary, ds, [("vecdex", ("vecdex", "float", threads)), ("hnswlib", ("hnswlib", "float", threads))]), ""]
        lines += ["**Build time and memory** (build time: median [min-max] in seconds; peak RSS of the whole process, "
                  "which includes the loaded dataset):", ""]
        lines += ["| configuration | build threads | runs | build time (s) | peak RSS (MiB) | index size (MiB) | job |", "|---|---|---|---|---|---|---|"]
        for s in summary:
            if s["dataset"] != ds:
                continue
            b = s["build_s"]
            if "int8_codes_mib" in s:
                idx = (f"vectors {s['int8_vectors_mib']['median']:.1f} + codes {s['int8_codes_mib']['median']:.1f} + "
                       f"links {s['int8_links_mib']['median']:.1f}")
            elif "vecdex_index_mib" in s:
                idx = f"{s['vecdex_index_mib']['median']:.1f} (vectors + links)"
            elif "hnswlib_index_file_mib" in s:
                idx = f"{s['hnswlib_index_file_mib']['median']:.1f} (saved file)"
            else:
                idx = "-"
            lines.append(f"| {label(s)} | {s['build_threads']} | {s['reps']} | {b['median']:.1f} [{b['min']:.1f}-{b['max']:.1f}] | "
                         f"{s['peak_rss_mib']['median']:.0f} | {idx} | {', '.join(x.rsplit('-', 1)[-1] for x in s['sources'])} |")
        lines.append("")
    lines += ["### Setup", ""]
    for src, env in sorted(envs.items()):
        lines += [f"`{src}`:", "", "```", env.strip(), "```", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--threads", type=int, default=16, help="the N of the N-thread builds")
    ap.add_argument("--intro", default="", help="markdown file to put before the tables")
    a = ap.parse_args()
    runs, envs = load(a.dirs)
    summary = summarize(runs)
    with open(a.json, "w") as f:
        json.dump({"note": "medians/min/max over repeated runs; see results/raw/*/runs.jsonl for every run",
                   "configs": summary, "env": envs}, f, indent=1)
    with open(a.md, "w") as f:
        if a.intro:
            f.write(open(a.intro).read().rstrip("\n") + "\n\n")
        f.write(markdown(summary, envs, a.threads))


if __name__ == "__main__":
    main()
