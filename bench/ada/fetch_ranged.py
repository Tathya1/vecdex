#!/usr/bin/env python3
"""Downloads a file over HTTP in parallel byte ranges and checks it against the server's S3 ETag.

    fetch_ranged.py URL OUT [--workers 16] [--part-mib 8]
    fetch_ranged.py URL FILE --verify-only     # check an existing copy against URL's ETag

ann-benchmarks.com throttles each connection (about 50 KB/s from Ada on 2026-12-13) but not the
total, so the file is fetched as 8 MiB ranges over several connections. Its files are S3 multipart
uploads with 8 MiB parts: the ETag is md5(md5(part 1) + md5(part 2) + ...) followed by "-<parts>".
The ranges are those parts, so the download is verified against the ETag before it is renamed to OUT.
From Ada the throttling later fell to about 14 KB/s in total, so the files were downloaded elsewhere and
copied in; --verify-only then checks such a copy against the server's ETag (one HEAD request).
Cloudflare answers 403 to Python's default User-Agent, so a generic client name is sent.
Standard library only.
"""
import argparse
import concurrent.futures as cf
import hashlib
import os
import sys
import time
import urllib.request

UA = {"User-Agent": "vecdex-bench-fetch/1.0"}


def head(url):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"]), r.headers.get("ETag", "").strip('"')


def fetch_part(url, path, start, end, tries=8):
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise IOError(f"HTTP {r.status} for a range request")
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} of {end - start + 1}")
            with open(path, "r+b") as f:
                f.seek(start)
                f.write(data)
            return hashlib.md5(data).digest()
        except Exception as e:  # retried: the throttled connections drop now and then
            if attempt == tries:
                raise
            print(f"  range {start}-{end}: {e}; retry {attempt}", file=sys.stderr, flush=True)
            time.sleep(5 * attempt)


def file_etag(path, part):
    digests = []
    with open(path, "rb") as f:
        while chunk := f.read(part):
            digests.append(hashlib.md5(chunk).digest())
    return hashlib.md5(b"".join(digests)).hexdigest() + f"-{len(digests)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--part-mib", type=int, default=8)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    size, etag = head(a.url)
    part = a.part_mib << 20
    nparts = (size + part - 1) // part
    if "-" not in etag or int(etag.split("-")[1]) != nparts:
        sys.exit(f"ETag {etag!r} is not a multipart ETag with {nparts} parts of {a.part_mib} MiB; cannot verify")
    if a.verify_only:
        got = file_etag(a.out, part)
        if os.path.getsize(a.out) != size or got != etag:
            sys.exit(f"{a.out}: size {os.path.getsize(a.out)}, ETag {got}; server: size {size}, ETag {etag}")
        print(f"{a.out}: matches {a.url} (size {size}, ETag {etag})", file=sys.stderr)
        return
    tmp = a.out + ".part"
    with open(tmp, "wb") as f:
        f.truncate(size)
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch_part, a.url, tmp, i * part, min(size, (i + 1) * part) - 1) for i in range(nparts)]
        digests = [f.result() for f in futs]
    got = hashlib.md5(b"".join(digests)).hexdigest() + f"-{nparts}"
    if got != etag:
        sys.exit(f"ETag mismatch: computed {got}, server {etag}")
    os.replace(tmp, a.out)
    dt = time.monotonic() - t0
    print(f"{a.url}: {size} bytes in {dt:.0f} s ({size / dt / 1e6:.2f} MB/s), ETag {etag} verified", file=sys.stderr)


if __name__ == "__main__":
    main()
