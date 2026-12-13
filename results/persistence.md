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

# Write-ahead log (development VM)

`vecdex durable` inserts through `DurableIndex` (every insert appended to the log, then applied),
reopens the directory to replay the log, checkpoints, and reopens again. First 50,000 rows of the
same data, M=16, ef_construction=200, one thread, on the VM's virtio disk (ext4):

```
vecdex durable --base b.fvecs --rows 50000 --dir dur1 --sync 1
vecdex durable --base b.fvecs --rows 50000 --dir dur0 --sync 0
```

| | fdatasync per insert | no per-insert sync |
|---|---|---|
| inserts per second | 5,309 | 10,085 |
| log size | 19.5 MiB | 19.5 MiB |
| recovery by replaying the whole log | 4.77 s | 4.79 s |
| checkpoint (snapshot + empty the log) | 0.04 s | 0.03 s |
| recovery from the checkpoint | 0.007 s | 0.007 s |

The sync roughly halves insert throughput here (about 95 us per fdatasync on this disk; graph
insertion itself takes about 100 us). Replaying the log means rebuilding the graph insert by insert,
which is why recovery from a checkpoint is three orders of magnitude faster than from the log
alone: checkpoints bound the recovery time.

What the tests check (tests/test_durable.cpp): reopen after inserts and deletes reproduces the
same index (same searches as building it directly); checkpoint then more writes; a crash between
writing the snapshot and emptying the log (records already in the snapshot are skipped, not
applied twice); a record cut short at the end of the log and a corrupted record (replay stops
there and the tail is cut before new appends); and a child process that inserts in a loop is
killed with SIGKILL at three different points, after which every insert and delete it had
acknowledged is recovered with its exact vector. In those runs the recovered index always held
exactly one more insert than was acknowledged: the one in flight had been logged but not yet
reported. A process kill cannot tear a record (the kernel finishes the write() call), so torn
records, which a power loss can leave, are tested by truncating the log instead.
