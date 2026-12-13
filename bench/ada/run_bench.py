#!/usr/bin/env python3
"""Runs the vecdex and hnswlib benchmark configurations on one dataset and records every run.

    run_bench.py --vecdex BUILD/vecdex --data DIR --metric l2 --name sift-128-euclidean \
        --threads 16 --reps 3 --out RESULTS_DIR

Every configuration runs --reps times; the repetitions are interleaved (rep 1 of every config, then
rep 2, ...) so slow drift in the node's load spreads over all of them. Each run's stdout goes to
OUT/logs/, and one JSON object per run is appended to OUT/runs.jsonl with the parsed numbers and the
child's peak RSS (from wait4). Nothing is averaged here; tools/summarize_bench.py takes the medians.
Standard library only.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

FLOAT = r"([0-9]+(?:\.[0-9]+)?)"


def configs(a):
    ef = ",".join(str(e) for e in a.ef)
    common = ["--base", f"{a.data}/base.fvecs", "--queries", f"{a.data}/query.fvecs", "--truth", f"{a.data}/gt.ivecs",
              "--metric", a.metric, "--m", str(a.m), "--ef-construction", str(a.ef_construction), "--k", str(a.k)]
    vx = [a.vecdex, "bench", *common, "--ef", ef]
    hn = [a.python, a.compare, *common, "--ef", *map(str, a.ef), "--threads", "1",
          "--index-size-dir", a.scratch]
    out = [
        ("vecdex", "float", 1, vx + ["--threads", "1"]),
        ("vecdex", "float", a.threads, vx + ["--threads", str(a.threads)]),
        ("vecdex", "int8+rerank", a.threads, vx + ["--threads", str(a.threads), "--quantize", "int8"]),
        ("vecdex", "int8-only", a.threads, vx + ["--threads", str(a.threads), "--quantize", "int8", "--drop-full", "1"]),
        ("hnswlib", "float", 1, hn + ["--build-threads", "1"]),
        ("hnswlib", "float", a.threads, hn + ["--build-threads", str(a.threads)]),
    ]
    return [c for c in out if not a.only or f"{c[0]}:{c[1]}:{c[2]}" in a.only]


def parse(text):
    r = {"ef": []}
    m = re.search(r"(?:vecdex|hnswlib) build: " + FLOAT + " s", text)
    r["build_s"] = float(m.group(1)) if m else None
    m = re.search(r"kernels, max level (\d+), " + FLOAT + " MiB", text)
    if m:
        r["vecdex_index_mib"] = float(m.group(2))
    m = re.search(r"int8: vectors " + FLOAT + " MiB, codes " + FLOAT + " MiB, links " + FLOAT + " MiB", text)
    if m:
        r["int8_vectors_mib"], r["int8_codes_mib"], r["int8_links_mib"] = map(float, m.groups())
    m = re.search(r"hnswlib index file: " + FLOAT + " MiB", text)
    if m:
        r["hnswlib_index_file_mib"] = float(m.group(1))
    m = re.search(r"search prefetch mode (\d+)", text)
    if m:
        r["prefetch_mode"] = int(m.group(1))
    m = re.search(r", (\w+) kernels", text)
    if m:
        r["kernels"] = m.group(1)
    for m in re.finditer(r"ef=(\d+)\s+recall@(\d+)=" + FLOAT + " qps=" + FLOAT, text):
        r["ef"].append({"ef": int(m.group(1)), "recall": float(m.group(3)), "qps": float(m.group(4))})
    return r


def run(cmd, log_path):
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        t0 = time.monotonic()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        text = p.stdout.read()
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.monotonic() - t0
        log.write(text)
    return p.returncode, text, usage.ru_maxrss, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vecdex", required=True)
    ap.add_argument("--compare", required=True, help="tools/compare_hnswlib.py")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--metric", required=True)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--ef", type=int, nargs="+", default=[10, 20, 40, 80, 120, 200, 400, 600, 800])
    ap.add_argument("--threads", type=int, required=True, help="build threads for the N-thread configs")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="library:mode:threads filters, e.g. vecdex:float:1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", required=True, help="where hnswlib's index file is saved to measure it")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    plan = configs(a)
    with open(os.path.join(a.out, "runs.jsonl"), "a") as jl:
        for rep in range(1, a.reps + 1):
            for lib, mode, threads, cmd in plan:
                tag = f"{a.name}.{lib}.{mode}.b{threads}.rep{rep}"
                print(f"[{time.strftime('%H:%M:%S')}] {tag}", flush=True)
                rc, text, maxrss_kib, elapsed = run(cmd, os.path.join(a.out, "logs", tag + ".log"))
                rec = {"dataset": a.name, "library": lib, "mode": mode, "build_threads": threads,
                       "search_threads": 1, "rep": rep, "exit_code": rc, "peak_rss_mib": maxrss_kib / 1024,
                       "wall_s": elapsed, "m": a.m, "ef_construction": a.ef_construction, "k": a.k,
                       "cmd": cmd, **parse(text)}
                jl.write(json.dumps(rec) + "\n")
                jl.flush()
                last = rec["ef"][-1] if rec["ef"] else None
                print(f"    exit {rc}, build {rec['build_s']} s, peak RSS {rec['peak_rss_mib']:.0f} MiB, "
                      f"last {last}", flush=True)
                if rc != 0 or len(rec["ef"]) != len(a.ef):
                    print(text[-2000:], file=sys.stderr)
                    sys.exit(f"run {tag} failed (exit {rc}, {len(rec['ef'])}/{len(a.ef)} ef values)")


if __name__ == "__main__":
    main()
