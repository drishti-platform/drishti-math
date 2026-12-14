---
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved. Drishti Math. Proprietary: see LICENSE.
product: Drishti Math
summary: One home for the maths, statistics and quant maths of Drishti, on views over host-owned buffers, with pure-Java kernels and optional natives.
language: Java 21
status: 0.1.0, released as a preview (tag v0.1.0)
licence: proprietary (LICENSE)
author: Ashutosh Sinha
---

<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Drishti Math

Drishti Math is a standalone Drishti product: the maths, statistics and quant maths of Drishti in one place, working on **views over
buffers the host owns** (heap arrays, direct and memory-mapped buffers), with pure-Java kernels that always work and, as designed, native libraries
behind the same functions (not built). It takes numbers and returns numbers; it never takes a trade, an instrument or a payoff, and it has no Drishti
dependency. It is not published to any registry: consumers build it from source.

## What works today

| Part | What |
|---|---|
| Views | `Vec`, `Mat` (strides: row-major, column-major, transpose, diagonal, slices) and the writable `MutableVec`, `MutableMat`, over heap, direct and mapped storage |
| One summation order | fixed-block pairwise (`PairwiseSum`): the same bits on every view kind and machine |
| Reductions | sum, asum, dot, norm2, argmin, argmax, min, max |
| Sorting | sorted, argsort, select (k-th), topK under the IEEE total order, ties by lower index |
| BLAS | axpy, scal, gemv, ger, gemm (tiled; each cell equals the dot product bit for bit) |
| Decompositions | Cholesky, LU with partial pivoting, solve |
| Memory | `Span` (chunks addressed by `long`), `MappedFile`, `Workspace` (cap, pooled off-heap slabs, spill), `Lease`, chunked reductions `SpanReduce`; `math-arrow` views over Arrow float64 columns |
| Quant maths | historical, weighted and filtered value-at-risk and expected shortfall, components, normal / Student / Cornish-Fisher forms, backtests with the traffic light, correlation aggregation; interpolation of curves and surfaces on supplied nodes (linear, log-linear, natural and not-a-knot splines, monotone PCHIP, bilinear, bicubic); optimisation (Brent, Nelder-Mead, L-BFGS, Levenberg-Marquardt, linear and quadratic programs); simulation (factor draws, resampling, Brownian bridge, exact GBM and mean-reverting paths) |
| Frames | `math-frame`: `Frame`, `Column` (float64 as a `Vec` view), `Expr`, a lazy plan (`LazyFrame`) that checks every step and writes as canonical JSON, and the Java frame engine (select, filter, with-columns, group-by, inner and left joins, as-of join, sort, concat, pivot, unpivot, rolling and cumulative windows); the parity fixture every frame engine must meet |
| Native | `math-native-openblas`: BLAS and LAPACK through the bundled OpenBLAS behind guards, a canary and a live switch to Java; the Java kernels always serve when it cannot ([NATIVE.md](docs/NATIVE.md)) |
| Health | `DrishtiMath.health()`: UP, DEGRADED or DOWN with reasons in words |

## Layout

| Folder | What |
|---|---|
| `java/` | Maven wrapper, parent pom, modules `math-bom`, `math-core`, `math-native-openblas`, `math-simd`, `math-arrow`, `math-frame`, `math-examples`, `math-guards` (and `math-bench`, only with `-Pbench`) |
| `docs/FRAME-CONTRACT.md` | the Frame contract, the plan format and the parity fixture specification |
| `docs/PYTHON-RUNTIME.md` | the Python runtime design note and its contract (one SDK, function manifest, types and nulls, memory cap, security) |
| `docs/PYTHON-FLIGHT.md` | remote Python workers over Arrow Flight: design only (slice P6) |
| `docs/guide/` | the guides: the maths, the algorithm, accuracy and complexity of each family |
| `docs/tutorials/` | hands-on tutorials whose code and output are checked against `math-examples` |
| `docs/reference/` | generated from the sources: `python tools/math.py docs` (`--check` fails when stale) |
| `tools/math.py` | the one command (standard library only) |
| `tools/math_tables.py` | writes the reference tables of the tests (needs mpmath and SciPy; run by hand, committed outputs) |

## Packages

All under `com.ash.drishtiplatform.math`. Each package has a `package-info.java`; `ImportRulesTest` keeps the layers and forbids cycles.

| Package | What |
|---|---|
| `core` | `Vec`, `Mat`, the mutable forms, reductions, sorting, `MathException`, `MathFunction`; depends on nothing |
| `spi` | `MathProvider`, `LinearAlgebraProvider`, `LinearAlgebra` and its factor records, `NativeInfo`, `JavaProvider`, `MathHealth`, `DrishtiMath` (the provider seam, the native registry, the mode switch and health); depends on `core`; the OpenBLAS provider of `math-native-openblas` lives here too |
| `memory` | spans, leases, mapped files, workspace; depends on `core`, `spi` |
| `linalg`, `linalg.sparse`, `fft`, `special` | decompositions, BLAS, nearest correlation; sparse and conjugate gradient; FFT; special functions |
| `stats.descriptive`, `.distribution`, `.test`, `.regression`, `.multivariate`, `.robust`, `.series`, `.sketch` | statistics by job |
| `interp`, `optim`, `random`, `sim` | interpolation, optimisation, random streams and generators, simulation |
| `quant.risk`, `.backtest`, `.aggregate` | value at risk and expected shortfall, backtests, aggregation |
| `frame`, `frame.model` (`math-frame`), `arrow` (`math-arrow`) | frames and the lazy plan; Arrow views |

## Build and test

```
java/mvnw -f java/pom.xml clean install
```

Java 21 and a Maven cache holding JUnit 5.11.4 and Apache Arrow 19.0.0 (for `math-arrow`) are enough; there is no network access at build time beyond what the cache already holds.
Tests use fixed seeds and small sizes.

## Documents

- [Numerics, part 1](docs/guide/NUMERICS.md)
- [Numerics, part 2](docs/guide/NUMERICS-2.md)
- [Statistics, part 1](docs/guide/STATISTICS.md)
- [Statistics, part 2](docs/guide/STATISTICS-2.md): special functions, distributions, tests, random streams, Sobol points, correlated draws
- [The Frame contract](docs/FRAME-CONTRACT.md) and [Frames guide](docs/guide/FRAMES.md)
- [Parallel chunk execution, the SIMD module and benchmarks](docs/guide/PARALLEL.md); [benchmark layout](docs/BENCHMARK.md)
- [Statistics, part 3](docs/guide/STATISTICS-3.md): regression, principal components, robust statistics, time series, GARCH
- [Quant maths, part 1](docs/guide/QUANT.md): value-at-risk and expected shortfall (historical, weighted, filtered, components), normal / Student / Cornish-Fisher forms, backtests, correlation aggregation
- [Quant maths, part 2](docs/guide/QUANT-2.md): interpolation and surfaces, optimisation, simulation
- [The Python runtime](docs/PYTHON-RUNTIME.md): design note and contract for pack-declared Python functions (design only)
- [Remote Python workers over Arrow Flight](docs/PYTHON-FLIGHT.md): design only, with the file contract and sizing
- [Memory](docs/MEMORY.md): spans, mapped files, workspace, leases, the Arrow adapter
- [Tutorial 1: views, one summation order, matrix products, a Cholesky solve](docs/tutorials/01-views-and-cholesky.md)
- [Tutorial 2: larger than the heap](docs/tutorials/02-larger-than-the-heap.md)
- [Tutorial 3: repair a correlation matrix, factor, fit, solve sparse, transform](docs/tutorials/03-repair-and-factor.md)
- [Tutorial 4: quantiles, descriptive statistics, covariance and sketches](docs/tutorials/04-quantiles-and-sketches.md)
- [Tutorial 5: special functions, distributions, random streams, Sobol points, correlated draws and tests](docs/tutorials/05-distributions-and-draws.md)
- [Tutorial 6: regression on tall data, robust fits, principal components and time series](docs/tutorials/06-tall-regression.md)
- [Tutorial 7: value-at-risk by hand and by the library](docs/tutorials/07-var-by-hand.md)
- [Tutorial 8: curves, surfaces, fits, programs and draws](docs/tutorials/08-curves-and-draws.md)
- [Tutorial 9: a frame prepares the data, the maths reads it](docs/tutorials/09-frames-to-maths.md)
- [Tutorial 10: Arrow columns in, Arrow columns out](docs/tutorials/10-arrow-in-and-out.md)
- [Tutorial 11: low rank by the SVD, cycles by the FFT, a large sparse system](docs/tutorials/11-spectra-and-low-rank.md)
- [Tutorial 12: ranks and the hypothesis tests](docs/tutorials/12-ranks-and-tests.md)
- [Tutorial 13: the same calls, native or Java](docs/tutorials/13-native-or-java.md)
- [Tutorial 14: parallel chunks with the same bits, cancellation, element-wise kernels](docs/tutorials/14-parallel-chunks.md)
- [Cookbook](docs/COOKBOOK.md): twenty short recipes, checked against the code
- [Choosing the right function](docs/guide/CHOOSING.md), with the designs for native libraries and the Python runtime
- [Memory on large data, accuracy and pitfalls](docs/guide/PITFALLS.md), area by area
- [Reference](docs/reference/README.md)
- [CHANGELOG](CHANGELOG.md), [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES.md)

The release is tagged `v0.1.0` (a preview); work happens on `develop`.
