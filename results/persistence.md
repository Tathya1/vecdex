# Snapshots: save, load and mmap open (development VM)

Synthetic data, 200,000 x 96 float vectors (`vecdex gen --clusters 200 --spread 0.5`), M=16,
ef_construction=200, built with 2 threads and quantized to int8, on the 2-vCPU development VM
(AVX-512 kernels). The snapshot holds vectors, graph, quantizer and codes: 100 MiB on disk.
Searches use the int8 codes with re-ranking, 1,000 queries, 1 thread.

```
vecdex bench --base b.fvecs --queries q.fvecs --truth gt.ivecs --threads 2 --ef 20,80 --quantize int8 --save idx.vdx
vecdex bench --index idx.vdx [--mmap 1 [--verify 0]] --queries q.fvecs --truth gt.ivecs --ef 20,80 --quantize int8
```

| Step | Time | recall@10 at ef=20 / ef=80 |
|---|---|---|
| save (write, fsync, rename) | 0.19 s | |
| load into memory (checksums verified) | 0.090 s | 0.3019 / 0.5910 |
| open with mmap (checksums verified) | 0.019 s | 0.3019 / 0.5910 |
| open with mmap (checksums skipped) | 0.003 s | 0.3019 / 0.5910 |
| index as built, before saving | | 0.3019 / 0.5910 |

Recall is identical in every case: the opened index returns the same neighbours as the one that was
saved (the unit tests also check this distance by distance). The recall level itself is low because
this synthetic data is hard for these parameters; it is not a quality result (see the SIFT1M and
GloVe-100 sections of the README for those).

Caveats: the file had just been written, so every open read from a warm page cache; a cold open
of the verified paths would be bounded by disk read speed. With `--verify 0`, opening reads only
the header and the per-node levels, and the rest is paged in by the searches themselves. Search QPS
differed by up to 20% between the three runs, which is within the run-to-run noise of this shared
VM, so no speed difference between mapped and in-memory searches is claimed.
