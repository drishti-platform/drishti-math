---
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved. Drishti Math. Proprietary: see LICENSE.
title: "Benchmarks: layout, how to run, and the baseline"
covers: math-bench
---

<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Benchmarks

The one benchmark document of drishti-math. The harness is written; **no baseline has been measured yet: the result table below is empty and `docs/benchmark-baseline.json` does not exist** until the harness is run on a quiet machine (nothing else running: no build, no test run, no browser).

## How to run

```
python tools/math.py bench --quiet-machine           # builds with -Pbench and runs the JMH classes; the results print to the console, to be recorded below
python tools/math.py bench --quiet-machine --large --data-dir DIR   # also the large-data suite (200,000 x 509 store and a 2.1 GiB chunked span, -Xmx256m)
python tools/math.py bench --quiet-machine --preview --data-dir DIR # also the preview suites: WidenedSumsSuite (Vector API) and NativeBlasSuite (FFM against JNI)
```

The large and preview suites write their data under the folder given with `--data-dir DIR` (or named by `MATH_BENCH_DIR`; there is no default, and the command refuses without one; never `/tmp`), and delete it at the end; check `df` first. Sizes above the local limits are extrapolated and labelled so.

## What is measured

| Class | Case | Parameters | Question |
|---|---|---|---|
| `ReduceBench` | `sumSerial`, `sumSpanSerial`, `sumParallel`, `dotSerial`, `dotParallel` | n = 1M, 16M; threads = 1, 2, 8, 24 | speedup of `ParallelReduce` (package `parallel`) over the serial functions; one thread must be no slower than serial; setup checks equal bits |
| `ElementwiseBench` | `add`, `axpy`, `div`, `sqrt`, `exp` | n = 4,096 (in cache), 1,048,576 (memory) | what the JIT's auto-vectorisation gives: run once as is, once with `-XX:-UseSuperWord`; the Vector API is considered only at 1.5x or more |
| `LargeDataSuite` | sum of a 2.1 GiB chunked mapped span; `gemvRows` of a 200,000 x 509 store | threads = 1, 2, 8, 24; `-Xmx256m` | larger than the heap, time, heap used, peak RSS (VmHWM), same bits as serial |
| `WidenedSumsSuite` (preview) | a mapped float32 file of rows x 509 summed by column into float64: the host's loop, the scalar twin, the Vector API | rows = 10,000, 200,000, 1,000,000; best of 40 / 12 / 5 | gain of `math-simd-vector` over the host's loop; same bits |
| `NativeBlasSuite` (preview) | `ddot` n = 509 and `dgemm` 64 x 2000 by 2000 x 509 through the guarded kernels of each provider | JavaCPP (JNI), FFM, Java | gain of `math-native-ffm` over the JavaCPP provider on the same library; same bits |

## Result tables (pending: filled from a quiet run)

Machine: (CPU, cores, RAM, JDK, date, load average before the run). One table per class, one row per case and parameter set, same columns as the large suite:

| case | values | threads | seconds (or ms/op) | heap used MB | peak RSS MB | same bits as serial |
|---|---|---|---|---|---|---|
| (pending: not yet measured) | | | | | | |

### Preview suites, first measurement (not a baseline: busy machine)

2026-12-19; Java 25, 24 threads, AVX-512 (`8 x float64 (512 bits)`); **load average 27 to 30 from other jobs**, so the figures are indicative only; to be measured again on a quiet machine.

| rows x 509 float32 | host loop ms | scalar twin ms | Vector API ms | vector vs host | same bits |
|---|---|---|---|---|---|
| 10,000 | 1.35 | 1.68 | 1.03 | 1.31x | true |
| 200,000 | 26.64 | 34.24 | 18.43 | 1.45x | true |
| 1,000,000 | 166.03 | 251.63 | 109.60 | 1.51x | true |

| kernel | JNI (JavaCPP) | FFM | FFM vs JNI | same bits |
|---|---|---|---|---|
| `ddot` n = 509, ns per call, guarded | 379 / 705 | 222 / 324 | 1.71x / 2.17x | true |
| `dgemm` 64 x 2000 by 2000 x 509, ms, guarded | 4.59 / 7.18 | 3.65 / 4.25 | 1.26x / 1.69x | true |

(Two runs, minutes apart. The guards cost the same on both paths; the FFM gain on small calls is the JNI transition and array pinning it saves.)

## Baseline and regression check

`docs/benchmark-baseline.json` (to be written by the first quiet run, one record per case: time, heap, RSS) will be the reference of the next release. A case that is slower than the baseline by more than 15 percent,
or whose heap or peak RSS grew by more than 10 percent, fails the release gate. Reference comparisons for migrated code: the timings of the code that was moved, so a migration shows "no slower".
