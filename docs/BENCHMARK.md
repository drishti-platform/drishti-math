---
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved. Drishti Math. Proprietary: see LICENSE.
title: "Benchmarks: layout, how to run, and the baseline"
covers: math-bench
---

<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Benchmarks

The one benchmark document of drishti-math. The harness is written; **no baseline has been measured yet: the result table below is empty and `docs/benchmark-baseline.json` does not exist** until the harness is run on a quiet machine (nothing else running: no build, no drill, no browser).

## How to run

```
python tools/math.py bench --quiet-machine           # builds with -Pbench and runs the JMH classes; the results print to the console, to be recorded below
python tools/math.py bench --quiet-machine --large   # also the large-data suite (200,000 x 509 store and a 2.1 GiB chunked span, -Xmx256m)
```

The data of the large suite lives under `~/drishti-bench-scratch/math` (the folder `MATH_BENCH_DIR` names, if set; never `/tmp`) and is deleted at the end; check `df` first. Sizes above the local limits are extrapolated and labelled so.

## What is measured

| Class | Case | Parameters | Question |
|---|---|---|---|
| `ReduceBench` | `sumSerial`, `sumSpanSerial`, `sumParallel`, `dotSerial`, `dotParallel` | n = 1M, 16M; threads = 1, 2, 8, 24 | speedup of `ParallelReduce` (package `parallel`) over the serial functions; one thread must be no slower than serial; setup checks equal bits |
| `ElementwiseBench` | `add`, `axpy`, `div`, `sqrt`, `exp` | n = 4,096 (in cache), 1,048,576 (memory) | what the JIT's auto-vectorisation gives: run once as is, once with `-XX:-UseSuperWord`; the Vector API is considered only at 1.5x or more |
| `LargeDataSuite` | sum of a 2.1 GiB chunked mapped span; `gemvRows` of a 200,000 x 509 store | threads = 1, 2, 8, 24; `-Xmx256m` | larger than the heap, time, heap used, peak RSS (VmHWM), same bits as serial |

## Result tables (pending: filled from a quiet run)

Machine: (CPU, cores, RAM, JDK, date, load average before the run). One table per class, one row per case and parameter set, same columns as the large suite:

| case | values | threads | seconds (or ms/op) | heap used MB | peak RSS MB | same bits as serial |
|---|---|---|---|---|---|---|
| (pending: not yet measured) | | | | | | |

## Baseline and regression check

`docs/benchmark-baseline.json` (to be written by the first quiet run, one record per case: time, heap, RSS) will be the reference of the next release. A case that is slower than the baseline by more than 15 percent,
or whose heap or peak RSS grew by more than 10 percent, fails the release gate. Reference comparisons for migrated code: the timings of the code that was moved, so a migration shows "no slower".
