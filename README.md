---
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved. Drishti Math. Proprietary: see LICENSE.
product: Drishti Math
summary: One home for the maths and statistics of Drishti, on views over host-owned buffers, with pure-Java kernels and optional natives.
language: Java 25
licence: proprietary (LICENSE)
author: Ashutosh Sinha
---

<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Drishti Math

Drishti Math is a standalone Drishti product: the maths and statistics of Drishti in one place, working on **views over
buffers the host owns** (heap arrays, direct and memory-mapped buffers), with pure-Java kernels that always work and optional native libraries
behind the same functions (BLAS and LAPACK through OpenBLAS, with a switch back to Java). It takes numbers and returns numbers; it never takes a trade, an instrument or a payoff, and it has no Drishti
dependency. It is not published to any registry: consumers build it from source.

## Version 0.4.0

Drishti Math 0.4.0 belongs to Drishti s15: the framework, the API, the platform engines and Drishti Risk of that release build on it. New, as previews that
may still change: changes, cumulative figures, drawdown and resampling (`Series`), histograms and numerical integration. The browser kernel's
analytics functions are checked bit for bit against the Java library, and its group sum takes a P&L block with no scenarios.

## What works today

| Part | What |
|---|---|
| Views | `Vec`, `Mat` (strides: row-major, column-major, transpose, diagonal, slices) and the writable `MutableVec`, `MutableMat`, over heap, direct and mapped storage |
| One summation order | fixed-block pairwise (`PairwiseSum`): the same bits on every view kind and machine |
| Reductions | sum, asum, dot, norm2, argmin, argmax, min, max |
| Sorting | sorted, argsort, select (k-th), topK under the IEEE total order, ties by lower index |
| BLAS | axpy, scal, gemv, ger, gemm (tiled; each cell equals the dot product bit for bit) |
| Decompositions | Cholesky, LU with partial pivoting, solve |
| Memory | `Span` (chunks addressed by `long`), `MappedFile`, `Workspace` (cap, pooled off-heap slabs, spill), `Lease`, chunked reductions `SpanReduce`; `math-arrow` views over Arrow float64 columns and `MappedArrowFile`, an Arrow IPC file mapped read-only and read in place (no allocator, no copy) |
| Parallel | `parallel.ChunkPool`: chunks of one reduction run on a bounded pool the host creates and closes, with the same bits as one thread and cancellation; `math-simd` element-wise kernels (add, sub, mul, div, axpy, scale, abs, sqrt, clamp, exp, log) bit-equal to their scalar twins |
| Applied maths | interpolation of curves and surfaces on supplied nodes (linear, log-linear, natural and not-a-knot splines, monotone PCHIP, bilinear, bicubic); optimisation (Brent, Nelder-Mead, L-BFGS, Levenberg-Marquardt, linear and quadratic programs); simulation (factor draws, resampling, Brownian bridge, exact GBM and mean-reverting paths); numerical integration (`Quadrature`: Simpson and adaptive Gauss-Kronrod); quadratic forms (`QuadraticForms`: the root `sqrt(w' R w)`, Euler shares, the two-level form) |
| Frames | `math-frame`: `Frame`, `Column` (float64 as a `Vec` view), `Expr`, a lazy plan (`LazyFrame`) that checks every step and writes as canonical JSON, and the Java frame engine (select, filter, with-columns, group-by, inner and left joins, as-of join, sort, concat, pivot, unpivot, rolling and cumulative windows); the parity fixture every frame engine must meet; `math-frame-polars`: a second frame engine that sends the canonical plan and Arrow IPC files to a Polars worker and maps the answer file back, so a frame larger than memory is answered in a bounded pool |
| Native | `math-native-openblas`: BLAS and LAPACK through the bundled OpenBLAS behind guards, a canary and a live switch to Java; the Java kernels always serve when it cannot ([NATIVE.md](docs/NATIVE.md)) |
| Previews (Java 25, not wired) | `math-native-ffm`: the same OpenBLAS over the foreign-function API, behind the same guards, only in mode `ffm`; `math-simd-vector`: float32 rows widened into float64 sums on the incubator Vector API, bit-equal to its scalar twin ([NATIVE.md](docs/NATIVE.md) sections 6 and 7). In `math-core`, `Series` (relative and log changes, cumulative figures, drawdown, resampling), `Moments.histogram` and `Quadrature` are preview too: they may still change |
| Health | `DrishtiMath.health()`: UP, DEGRADED or DOWN with reasons in words |

## Layout

| Folder | What |
|---|---|
| `java/` | Maven wrapper, parent pom, modules `math-bom`, `math-core`, `math-native-openblas`, `math-native-ffm` (preview), `math-simd`, `math-simd-vector` (preview), `math-arrow`, `math-frame`, `math-frame-polars`, `math-examples`, `math-guards` (and `math-bench`, only with `-Pbench`) |
| `docs/FRAME-CONTRACT.md` | the Frame contract, the plan format and the parity fixture specification |
| `docs/PYTHON-RUNTIME.md` | the Python runtime as built (one SDK, function manifest, types and nulls, memory limit, security, the mapped hand-off, counters) |
| `docs/PYTHON-FLIGHT.md` | remote Python workers over Arrow Flight: design only |
| `docs/BENCHMARK.md` | the benchmark harness (`math-bench`, `-Pbench`) and its results table; no baseline is measured yet |
| `docs/NATIVE.md`, `docs/MEMORY.md`, `docs/COOKBOOK.md` | the native libraries and the Java switch; spans, mapped files, workspace, leases; short recipes |
| `docs/guide/` | the guides: the maths, the algorithm, accuracy and complexity of each family |
| `docs/tutorials/` | hands-on tutorials whose code and output are checked against `math-examples` |
| `docs/reference/` | generated from the sources: `python tools/math.py docs` (`--check` fails when stale) |
| `tools/math.py` | the one command (standard library only) |
| `tools/math_tables.py` | writes the reference tables of the tests (needs mpmath and SciPy; run by hand, committed outputs) |

Finance measures (value-at-risk, expected shortfall, backtests, SIMM, FRTB, exposure) are Drishti Quant's, in drishti-risk `risk-quant` (`docs/quant/README.md`).

## Packages

All under `com.ash.drishtiplatform.math`. Each package has a `package-info.java`; `ImportRulesTest` keeps the layers and forbids cycles.

| Package | What |
|---|---|
| `core` | `Vec`, `Mat`, the mutable forms, reductions, sorting, `MathException`, `MathFunction`; depends on nothing |
| `spi` | `MathProvider`, `LinearAlgebraProvider`, `LinearAlgebra` and its factor records, `NativeInfo`, `JavaProvider`, `MathHealth`, `DrishtiMath` (the provider seam, the native registry, the mode switch and health); depends on `core`; the OpenBLAS providers of `math-native-openblas` and `math-native-ffm` (preview) live here too |
| `memory` | spans, leases, mapped files, workspace; depends on `core`, `spi` |
| `linalg`, `linalg.sparse`, `fft`, `special` | decompositions, BLAS, nearest correlation, `QuadraticForms`; sparse and conjugate gradient; FFT; special functions |
| `stats.descriptive`, `.distribution`, `.test`, `.regression`, `.multivariate`, `.robust`, `.series`, `.sketch` | statistics by job |
| `interp`, `optim`, `quadrature`, `random`, `sim` | interpolation, optimisation, numerical integration, random streams and generators, simulation |
| `parallel` | the chunk pool and its rules |
| `frame`, `frame.model` (`math-frame`), `frame.polars` (`math-frame-polars`), `arrow` (`math-arrow`) | frames and the lazy plan; the Polars-backed frame engine; Arrow views |

## Build and test

```
java/mvnw -f java/pom.xml clean install
```

Java 25 and a Maven cache holding JUnit 6.1.3 and Apache Arrow 20.0.0 (for `math-arrow`) are enough; there is no network access at build time beyond what the cache already holds.
Tests use fixed seeds and small sizes. The benchmarks are never part of the build (`java/mvnw -f java/pom.xml -Pbench ...`, then `python tools/math.py bench --quiet-machine`; see [BENCHMARK](docs/BENCHMARK.md)). The reference pages are checked with `python tools/math.py docs --check`; the command itself with `python -m unittest tools/test_math_tool.py`.

## IDE

Open `java/pom.xml` as the project in **IntelliJ IDEA** (JDK 25 as the project SDK, Maven runner JRE: Use Project JDK) or in **VS Code** (Extension Pack for Java).
`tools/*.py` (standard library only) open in **PyCharm** with any Python 3 interpreter; nothing here needs a virtual environment or an installed package.
This repository has no checked-in run configurations; run the Maven goals above from the IDE's Maven tool window.

## Documents

- [Numerics, part 1](docs/guide/NUMERICS.md)
- [Numerics, part 2](docs/guide/NUMERICS-2.md)
- [Statistics, part 1](docs/guide/STATISTICS.md)
- [Statistics, part 2](docs/guide/STATISTICS-2.md): special functions, distributions, tests, random streams, Sobol points, correlated draws
- [The Frame contract](docs/FRAME-CONTRACT.md) and [Frames guide](docs/guide/FRAMES.md)
- [Parallel chunk execution, the SIMD module and benchmarks](docs/guide/PARALLEL.md); [benchmark layout](docs/BENCHMARK.md)
- [Statistics, part 3](docs/guide/STATISTICS-3.md): regression, principal components, robust statistics, time series, GARCH
- [Applied maths](docs/guide/APPLIED.md): interpolation and surfaces, optimisation, simulation, quadratic forms, integration
- [The Python runtime](docs/PYTHON-RUNTIME.md): pack-declared Python functions as built: worker pools, the mapped Arrow hand-off, counters
- [Remote Python workers over Arrow Flight](docs/PYTHON-FLIGHT.md): design only, with the file contract and sizing
- [Memory](docs/MEMORY.md): spans, mapped files, workspace, leases, the Arrow adapter
- [Tutorial 1: views, one summation order, matrix products, a Cholesky solve](docs/tutorials/01-views-and-cholesky.md)
- [Tutorial 2: larger than the heap](docs/tutorials/02-larger-than-the-heap.md)
- [Tutorial 3: repair a correlation matrix, factor, fit, solve sparse, transform](docs/tutorials/03-repair-and-factor.md)
- [Tutorial 4: quantiles, descriptive statistics, covariance and sketches](docs/tutorials/04-quantiles-and-sketches.md)
- [Tutorial 5: special functions, distributions, random streams, Sobol points, correlated draws and tests](docs/tutorials/05-distributions-and-draws.md)
- [Tutorial 6: regression on tall data, robust fits, principal components and time series](docs/tutorials/06-tall-regression.md)
- [Tutorial 7: quadratic forms by hand and by the library](docs/tutorials/07-quadratic-forms.md)
- [Tutorial 8: curves, surfaces, fits, programs and draws](docs/tutorials/08-curves-and-draws.md)
- [Tutorial 9: a frame prepares the data, the maths reads it](docs/tutorials/09-frames-to-maths.md)
- [Tutorial 10: Arrow columns in, Arrow columns out](docs/tutorials/10-arrow-in-and-out.md)
- [Tutorial 11: low rank by the SVD, cycles by the FFT, a large sparse system](docs/tutorials/11-spectra-and-low-rank.md)
- [Tutorial 12: ranks and the hypothesis tests](docs/tutorials/12-ranks-and-tests.md)
- [Tutorial 13: the same calls, native or Java](docs/tutorials/13-native-or-java.md)
- [Tutorial 14: parallel chunks with the same bits, cancellation, element-wise kernels](docs/tutorials/14-parallel-chunks.md)
- [Cookbook](docs/COOKBOOK.md): twenty short recipes, checked against the code
- [Choosing the right function](docs/guide/CHOOSING.md); [native linear algebra](docs/guide/NATIVE-LINALG.md); [native libraries](docs/NATIVE.md); [how consumers use it](docs/guide/CONSUMERS.md)
- [Memory on large data, accuracy and pitfalls](docs/guide/PITFALLS.md), area by area
- [Reference](docs/reference/README.md)
- [CHANGELOG](CHANGELOG.md), [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES.md)
