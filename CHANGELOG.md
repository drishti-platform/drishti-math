<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Changelog

Entries are written per release; the work of the next release is listed first, under Unreleased.

## 0.4.0 (2027-01-01)

- **Preview: changes, cumulative figures, drawdown and resampling (`Series`).** `relativeChanges`, `logChanges`, `cumulativeSum` (compensated),
  `cumulativeReturns`, `drawdown` (relative or absolute, with the peak and trough) and `resample` onto other times (`LINEAR` or `PREVIOUS`; NaN outside the observed span).
- **Preview: histograms (`Moments.histogram`).** Equal-width bins over a given range or the values' own.
- **Preview: integration (`quadrature.Quadrature`).** The composite Simpson rule and the adaptive Gauss-Kronrod 7-15 rule, with finite or infinite bounds.
- **The browser kernel's analytics functions are checked against the Java library.** Moments, minmax, group aggregates, pivots,
  block sums, orders, top-k, ranks, keys, gathers, running, rolling and lagged figures are compared bit for bit with vectors the Java
  functions write; a test of `math-core` fails when those vectors and the Java functions disagree.
- **The browser kernel's group sum of a P&L block takes a block of no scenarios** and answers no totals, as the Java function does.
- These functions may still change. They are tested against the same vectors as the browser maths of Drishti Elements.

## 0.3.1 (2026-12-30)

- **The benchmark data folder is always named by you.** `python tools/math.py bench --large` and `--preview` write their data under
  `--data-dir DIR` or the folder `MATH_BENCH_DIR` names, and refuse without one; there is no default folder in a home directory.
  Unit tests of the command: `python -m unittest tools/test_math_tool.py`.
- Documentation checked against the code: repository names, what is not provided, and no release wording.

## 0.3.0 (2026-12-19)

**Needs Java 25.** Every module is built for Java 25 and no longer runs on Java 21.
The formulas and the Java kernels are unchanged.

### New

- **Preview: OpenBLAS over Java's foreign-function API (`math-native-ffm`).** A second way to call the same OpenBLAS library, without JNI. It serves only when you ask for it: `-Ddrishti.math.native=ffm`
  or `DrishtiMath.setMode(Mode.FFM)`, with `--enable-native-access=ALL-UNNAMED`. The default stays `math-native-openblas`. Its results equal those of the default provider bit for bit. Tested on Linux x86-64;
  not yet run on Windows ([docs/NATIVE.md](docs/NATIVE.md), section 6).
- **Preview: sums on the Vector API (`math-simd-vector`).** `WidenedSums` adds float32 rows into float64 column sums, with the same bits as its plain Java twin. The Vector API is an incubator module of Java 25:
  start the JVM with `--add-modules jdk.incubator.vector`. Nothing else in the library uses it ([docs/NATIVE.md](docs/NATIVE.md), section 7).
- `LinearAlgebraProvider.preview()` (false by default) and `DrishtiMath.Mode.FFM`. Both preview modules are in `math-bom`.

### Changed

- **OpenBLAS 0.3.34** (from 0.3.26) and **JavaCPP 1.5.14** (from 1.5.10), for Linux and Windows x86-64 as before.
- **Apache Arrow Java 20.0.0** (from 19.0.0), in `math-arrow` and `math-frame-polars`.
- For contributors: JUnit 6.1.3 and newer Maven plugins; the build needs a Java 25 JDK.

### When you upgrade from 0.2.0

1. Run on Java 25.
2. If you pin `org.bytedeco` or Apache Arrow yourself, move them to JavaCPP 1.5.14, OpenBLAS 0.3.34-1.5.14 and Arrow 20.0.0.
3. A `switch` over `DrishtiMath.Mode` that names every value and has no `default` needs a case for `FFM`.

No public class or method was removed.

## 0.2.0 (2026-12-15)

- **The in-process option (R2), decided by measurement (M10 F4)**: `docs/guide/FRAMES.md` section 8 gives the rule (R2 is recommended only if the median hop share over six plans is at least 30% at 1,000,000 rows and at least 15% at 10,000,000 rows), the measured shares (82.9% and 94.3%; 36.6% and 44.0% with the sources' and the answer's Arrow writes taken out) and the verdict: R2 is recommended, the owner decides. The benchmark itself is the framework's (`FrameEnginesBench`).
- **`docs/PYTHON-RUNTIME.md` describes what shipped (M6 to M9 of the platform)**: it was the design note and contract of slice P0. It is now the page of the built runtime: the one SDK and the engine's worker pools, the function manifest as read, the types, the resident-memory limit (pool and per function, fork and warm), the checked packages, the sandbox as it is, the mapped Arrow hand-off (leases, the kept IPC result) and the function counters, with a list of what is not built. `PYTHON-FLIGHT.md`, `README.md` and the choosing guide follow.
- **Frames over Polars, the Java side (M10 F2a)**: new module `math-frame-polars` (route R1): `PolarsFrameEngine` (a `FrameEngine` that sends the canonical plan JSON and Arrow IPC files to a worker and maps the answer file back), the host interface `FrameWorker`, and `FrameArrow` (`write`, `read`, `open`: Arrow IPC files to and from frames, float64 columns as views over the map). `math-frame` gains `Plan.check(sources)` (the build-time checks every engine runs, used by the Java engine too). Tests: `PlanCheckTest`, `FrameArrowTest`, `PolarsFrameEngineTest`; `ImportRulesTest` names the new module among those that may import Arrow.
- **math-arrow reads mapped Arrow IPC files (M8 phase 1)**: `MappedArrowFile` (an Arrow IPC file mapped read-only, read in place through the flatbuffer footer: no allocator, no copy; pieces of at most 2 GB; refuses compressed bodies, big-endian files, delta dictionaries and types outside int64, float64, bool, utf8, date32, timestamp[us, UTC], decimal128, dictionary<int32, utf8> and fixed-size list of float64); `ArrowViews.span(file, column, lease)`, `ArrowViews.mat(file, column, batch)` and `ArrowViews.nullsAsNaN(file, column, batch)`. New dependency `arrow-format` 19.0.0. Fixtures from `tools/math_arrow_fixtures.py`.
- **Finance is Drishti Quant's (M5, M-b)**: **Removed:** `math.quant.risk` (`Var`, `VarRule`, `TailRule`, `ParametricVar`) and `math.quant.backtest` (`Backtest`, `BacktestResult`, `Zone`); VaR, expected shortfall, parametric forms and backtests are Drishti Quant's (drishti-risk `risk-quant`), where the functions that had no counterpart (`WeightedVar`, `ParametricForms`) live on. The package `quant` is gone from the library. **Guard:** no finance token (VaR, ES, shortfall, backtest, quant, risk, exposure, Basel, PFE, FRTB, SIMM, SA-CCR, diversification) in a public name or a package line (`PublicSurfaceTest`), and no package segment `quant`, `risk` or `finance` (`ImportRulesTest`). **Docs:** `docs/guide/QUANT.md` is deleted, `QUANT-2.md` is `APPLIED.md`, tutorial 7 is `07-quadratic-forms.md` (`QuadraticFormsByHand`), cookbook entry 04 and tutorial 8 section 9 use the 1% quantile of the data; Kupiec and Christoffersen stay as tests.
- **Quadratic forms (M5, Drishti Quant split)**: `quant.aggregate.Aggregate` is now `linalg.QuadraticForms` (`aggregate` is `root`, `contributions` is `eulerShares`, `bucketed` is `bucketedRoot`, `diversificationBenefit` is `rootReduction`) and `BucketedAggregate` is `linalg.BucketedRoot`; the bodies are unchanged bit for bit, the words are free of finance terms. `QuadraticFormsTest` replaces `AggregateTest`. `math.quant.risk` and `math.quant.backtest` are frozen (no additions); they leave in the next step, VaR, ES and backtests being Drishti Quant's (drishti-risk, `risk-quant`).
- **Access (slice S10)**: `memory.Lease.watching(what, stillOpen)`, a lease that follows its owner's lease through a supplier polled at every check (the engine API's lease is polled, it does not call back; no
  engine type is named); `HypothesisTests.pairedTTest`, `pooledTTest`, `fTest` and `zTest`, each against scipy 1.18.1 to `1e-12` absolute. Tests: `LeaseWatchingTest`, `TwoSampleTestsTest`. Nothing in `math.quant`.
- **Native BLAS and LAPACK (slice S3)**: new module `math-native-openblas` (the only module that imports `org.bytedeco`, in one class). `spi` gains the `LinearAlgebra` seam
  (gemm, gemv, dot, axpy, Cholesky, LU, QR, symmetric eigen, SVD; factor records `LuFactors`, `QrFactors`, `EigenFactors`, `SvdFactors`), `LinearAlgebraProvider`, `NativeInfo` and the
  registry (`DrishtiMath.natives()`), the live mode switch (`DrishtiMath.setMode(AUTO | JAVA)`, start-up property `drishti.math.native`) and service-loader discovery; `linalg.JavaLinearAlgebra`
  is the always-present Java provider and the reference. The native provider runs OpenBLAS 0.3.26 and LAPACKE (verified present in the pinned `org.bytedeco:openblas` 0.3.26-1.5.10 jar) behind
  `GuardedLinearAlgebra`: shape guards, non-finite input to Java, divergence check, per-call fallback, circuit breaker, start-up self-test and six-hourly canary against Java, size bound, live retest;
  it never fails a start (absent platform, unnamed unpack folder, failed load or self-test are `DEGRADED` with the reason). Tests: guard behaviour on injected failures (no library needed), the
  parity suite (sizes 1 to 100, three seeds, every kernel), registry and switch; `-Pjava-only` runs the module's tests with every native off.
- **The `double[]` BLAS seam (migration M4)**: `spi.ArrayBlas` (column-major `dgemm`, `dgemv`, `ddot`, `daxpy` on `double[]` with offsets and leading dimensions), `JavaArrayBlas` (the reference loop orders, moved bit for bit from the
  risk kernel and the framework's compute module, whose two copies agreed to the bit), `DrishtiMath.arrayBlas()` and `javaArrayBlas()`; in `math-native-openblas`, `OpenBlasArrayBlas` behind `GuardedArrayBlas` (input guards,
  size bound `drishti.math.native.array-max-call-mb` default 256, per-call fallback, divergence check) on the provider's one breaker, self-test and canary; `OpenBlasProvider.bundledVersion()`, `bundledLibraryHash()` and
  `platformBundled()` (read without loading). Tests: Java loop orders written longhand, injected failures, parity of the bundled library. Consumer notes: `docs/guide/CONSUMERS.md`.
- **Documentation**: `docs/NATIVE.md` (libraries, platforms, flags, guards, checks), `docs/guide/NATIVE-LINALG.md`, `docs/tutorials/13-native-or-java.md` (checked against `math-examples`).
- **Parallel chunk execution (slice S9).** New package `parallel` in `math-core`: `ChunkPool` (a bounded pool the host creates and closes; the caller is one of the threads;
  no global or hidden threads), `CancelToken` and `CancelledException`, and `ParallelReduce` (`sum`, `asum`, `dot`, `min`, `max`, `gemvRows` over a `Span`). Results are bit-identical to
  the serial `Reduce` functions for any thread count: the terms are cut into fixed segments of 1,024 blocks of 128 and the segment sums are combined in order by the pairwise binary-counter rule.
  Tests: 1, 2, 8 and 24 threads, segments of 1 to 16 blocks, cancellation (token and interrupt), worker failure, no thread left after `close`.
- **`math-simd`**: `Elementwise` (add, sub, mul, div, axpy, scale, abs, sqrt, clamp, exp, log) as auto-vectorisable counted loops, bit-equal to the scalar twin; no `--enable-preview`, no
  incubator module; `SimdHealth`. The explicit Vector API stays out until a benchmark shows 1.5x.
- **`math-bench`** (profile `-Pbench`, outside the default build): JMH `ReduceBench` and `ElementwiseBench`, the `LargeDataSuite` (mapped 200,000 x 509 store, 2.1 GiB chunked span, `-Xmx256m`),
  `python tools/math.py bench --quiet-machine`; layout in `docs/BENCHMARK.md`. No baseline numbers yet: they wait for a quiet machine.
- **Documentation**: `docs/guide/PARALLEL.md`, tutorial 14 (checked by `DocsExamplesTest`), `docs/BENCHMARK.md`.
- **`Svd` converges on ordinary random matrices.** The one-sided Jacobi stopping test was a bare `u` on the cosine between columns, tighter than the rounding in
  the computed dot product, so some seeded Gaussian matrices (24 rows) threw "did not converge in 60 sweeps". It now uses the de Rijk / Demmel-Veselic
  `sqrt(m) u`. Accuracy bounds are unchanged; regression tests cover seeded sizes 1..100, graded (ill-conditioned) and rank-deficient inputs.
- **Packages reorganised; no behaviour change.** `stats` split into `stats.descriptive`, `.distribution`, `.test`, `.regression`, `.multivariate`, `.robust`,
  `.series`, `.sketch`; `quant` into `quant.risk`, `.backtest`, `.aggregate`; new `interp` (from `quant`), `random` (generators, from `sim`), `fft`, `special`,
  `spi` (providers, health, `DrishtiMath`), `linalg.sparse`, `frame.model`. Moved with history; every package has a `package-info.java`; `ImportRulesTest`
  now enforces the layers and forbids package cycles. `Special` exposes its kernels shared with `Distributions` (not API, exempt in `PublicSurfaceTest`).

- **Documentation depth**: tutorials 10 (Arrow in and out), 11 (SVD, spectra, a large sparse system) and 12 (ranks and the tests), `docs/COOKBOOK.md` (twenty
  recipes), `docs/guide/CHOOSING.md` (the right function for a job; native libraries and the Python runtime as "coming") and `docs/guide/PITFALLS.md` (memory on large data,
  accuracy and pitfalls per area); all code and output are checked against `math-examples` by `DocsExamplesTest`.
- **Repository and build**: Maven multi-module (`math-bom`, `math-core`, `math-examples`, `math-guards`) with the Maven wrapper, Java 21, version
  `0.1.0-SNAPSHOT`; the legal header on every file; 2,500-line file cap.
- **`math-core` (pure Java)**: views (`Vec`, `Mat`, and the writable `MutableVec`, `MutableMat`) over heap arrays, `DoubleBuffer` and
  `ByteBuffer` (heap, direct, mapped), with strides, slices, transposes and diagonals; `PairwiseSum`, the library's one summation order
  (fixed blocks of 128, pairwise); `Reduce` (sum, asum, dot, norm2, argmin, argmax, min, max); `Sorting` (sorted, argsort, select, topK
  under the IEEE total order, ties by lower index); `Blas` (axpy, scal, gemv, ger, tiled gemm with the same order as the dot product);
  `Decompose` (Cholesky, LU, solve); `MathFunction` annotation; `MathHealth`, `MathProvider`, `DrishtiMath.health()`.
- **Guards** (`math-guards`): legal header and line cap, import rules (no native binding outside native modules, no Drishti product, no
  framework), every public function annotated, signatures of numbers and views only, no pricing vocabulary in public names.
- **Documentation**: `docs/guide/NUMERICS.md` (part 1), `docs/tutorials/01-views-and-cholesky.md` (its code and output are checked against
  `math-examples` by `DocsExamplesTest`), generated `docs/reference/` (`python tools/math.py docs`, `--check`).
- **Memory (slice S1)**: `Span` and `MutableSpan` (chunks addressed by `long`), `Lease` (every access checks it), `MappedFile` (a file of float64
  values as a span of chunks, either byte order, never overwriting), `Workspace` (byte cap, pooled zero-filled off-heap slabs, spill to a mapped file in the
  folder the host names, refusal in words, health, metrics), `SpanReduce` (sum, asum, dot, min, max, `gemvRows`; the same bits as `Reduce` whatever the chunk
  lengths). New module `math-arrow`: `ArrowViews` (a `Vec` over a `Float8Vector` without a copy, one `Span` over several record batches, nulls refused or
  copied as NaN, `toArrow`). Apache Commons Math 3.6.1 is a test-scope cross-check only (guarded: no main-scope import, enforcer bans compile scope).
- **Documentation**: `docs/MEMORY.md`, `docs/tutorials/02-larger-than-the-heap.md` (checked against `math-examples`), regenerated `docs/reference/`.
- **Numerics part 2 (slice S2)**: `Decompose.qr` and `leastSquares` (Householder, `Qr`, `LeastSquares`), `symmetricEigen` (cyclic Jacobi),
  `svd` (one-sided Jacobi: values, condition, rank, minimum-norm solve), `pivotedCholesky` (rank-revealing, `times` for correlated draws),
  `nearestCorrelation` (Higham's alternating projections with Dykstra's correction; `RepairOptions`, `RepairedCorrelation`); `Csr` and `Sparse`
  (products, preconditioned conjugate gradient; `CgOptions`, `CgResult`); `Fft` (radix-2 and Bluestein for any length, inverse, convolution).
- **Documentation**: `docs/guide/NUMERICS-2.md`, `docs/tutorials/03-repair-and-factor.md` (checked against `math-examples`), regenerated
  `docs/reference/`.
- **Statistics part 1 (slice S4)**: package `stats`. `Moments` (`summary`, mean, variance with `ddof`, standard deviation, skewness and excess
  kurtosis in the `Bias` forms, weighted mean and variance with `WeightKind`) on a mergeable `MomentsAccumulator` (blocks of 128, Pebay's
  update, shifted about the first value; chunk lengths never change a bit); `Quantiles` (the nine Hyndman-Fan rules as `QuantileRule`:
  `quantile`, `quantiles`, `quantileSorted`, `median`, and `quantileOfSpan`, an exact histogram select over a span with 32 KiB of heap);
  `Ranks` (`TieRule`, `spearman`); `Covariance` (pair, matrices, `covarianceOfSpan`) on a mergeable `CovarianceAccumulator` and
  `CovarianceSummary`; the `Accumulator` interface; sketches `KllSketch`, `TDigest`, `HyperLogLog` (Ertl's estimator), `SpaceSaving` and the
  one-call `Sketches`. `core.TotalOrder` makes the key of the IEEE total order public to the package.
- **Documentation**: `docs/guide/STATISTICS.md`, `docs/tutorials/04-quantiles-and-sketches.md` (checked against `math-examples`), regenerated
  `docs/reference/`.
- **Statistics part 2 (slice S5)**: `Special` (`lnGamma`, `gamma`, `digamma`, `lnBeta`, `erf`, `erfc` accurate in the far tail, `erfInv`, `erfcInv`,
  `normalCdf` with a Mills-ratio tail, `normalQuantile` to the relative 1e-15 from 1e-300, regularised incomplete gamma and beta with saddle-point prefactors
  and their inverses by safeguarded Newton); `Distribution` and `Distributions` (normal, Student t, chi-squared, F, gamma, beta, lognormal, exponential,
  Weibull, GEV, GPD, binomial, Poisson: pdf, logPdf, cdf, survival, quantile, mean, variance, and draws as one inverse transform of one uniform number);
  `HypothesisTests` and `TestResult` (t, Welch t, chi-squared goodness of fit, Kolmogorov-Smirnov one sample with the exact Marsaglia-Tsang-Wang p-value and two
  sample, Jarque-Bera, Kupiec, Christoffersen independence and conditional coverage); package `sim`: `RandomStream`, `SplitMix64`, `Philox4x32` (counter-based,
  streams by number, constant-time `seek`), `Xoshiro256PlusPlus` (`jump`, `longJump`, `nextStream`), `Sobol` (Joe-Kuo numbers in 1,023 dimensions, Gray-code
  order, `seek`, optional random digital shift); `Draws` (multivariate normal and Student t from a Cholesky factor, correlated normals from supplied points).
- **Documentation**: `docs/guide/STATISTICS-2.md`, `docs/tutorials/05-distributions-and-draws.md` (checked against `math-examples`), regenerated `docs/reference/`;
  `tools/math_tables.py` writes the mpmath, SciPy and independent-implementation tables of `math-core/src/test/resources/tables/` (about 1,400 distribution and
  special-function values, generator known answers, Sobol points). The Joe-Kuo direction numbers are a data file of the library (`THIRD-PARTY-NOTICES.md`).
- **Statistics part 2 (slice S5)**: `Special` (`lnGamma`, `gamma`, `digamma`, `lnBeta`, `erf`, `erfc` accurate in the far tail, `erfInv`, `erfcInv`,
  `normalCdf` with a Mills-ratio tail, `normalQuantile` to the relative 1e-15 from 1e-300, regularised incomplete gamma and beta with saddle-point prefactors
  and their inverses by safeguarded Newton); `Distribution` and `Distributions` (normal, Student t, chi-squared, F, gamma, beta, lognormal, exponential,
  Weibull, GEV, GPD, binomial, Poisson: pdf, logPdf, cdf, survival, quantile, mean, variance, and draws as one inverse transform of one uniform number);
  `HypothesisTests` and `TestResult` (t, Welch t, chi-squared goodness of fit, Kolmogorov-Smirnov one sample with the exact Marsaglia-Tsang-Wang p-value and two
  sample, Jarque-Bera, Kupiec, Christoffersen independence and conditional coverage); package `sim`: `RandomStream`, `SplitMix64`, `Philox4x32` (counter-based,
  streams by number, constant-time `seek`), `Xoshiro256PlusPlus` (`jump`, `longJump`, `nextStream`), `Sobol` (Joe-Kuo numbers in 1,023 dimensions, Gray-code
  order, `seek`, optional random digital shift); `Draws` (multivariate normal and Student t from a Cholesky factor, correlated normals from supplied points).
- **Documentation**: `docs/guide/STATISTICS-2.md`, `docs/tutorials/05-distributions-and-draws.md` (checked against `math-examples`), regenerated `docs/reference/`;
  `tools/math_tables.py` writes the mpmath, SciPy and independent-implementation tables of `math-core/src/test/resources/tables/` (about 1,400 distribution and
  special-function values, generator known answers, Sobol points). The Joe-Kuo direction numbers are a data file of the library (`THIRD-PARTY-NOTICES.md`).
- **Statistics part 3 (slice S6)**: `Regression` (`ols` by Householder QR with standard errors, t statistics, p values, R squared and adjusted R squared;
  `wls`; `ridge` through the SVD with effective degrees of freedom; `huber` by iteratively reweighted least squares with a re-estimated scale; `residuals`;
  `olsOfSpan`), `RegressionFit`, and the streaming `RegressionAccumulator` (normal equations on centred cross-products, mergeable, chunk lengths change no bit);
  `Pca` (`fit` by the SVD of the centred or standardised data, `ofCovariance` for streamed data) and `PcaResult` (`transform`, `inverseTransform`,
  `componentsFor`); `Robust` (`mad`, `trimmedMean`, `winsorise`, `huberLocation`, `theilSen` with an exact selection of the median slope in constant memory,
  `tCovariance`, the multivariate t maximum likelihood scatter), `Line`, `RobustCovariance`; `Series` (`ewma`, `ewmaVariance`, `difference`, `rollingMean`,
  `rollingVariance`, `rollingMax`, `rollingMin`, `autocorrelation`, `partialAutocorrelation`, `autoregression` by Yule-Walker with `ArFit.forecast`,
  `periodogram`, `dominantPeriod`); `Garch.fit` (GARCH(1,1) by Gaussian quasi maximum likelihood, constraints by construction) and `GarchFit`.
  The Nelder-Mead simplex inside `Garch` is private; the general optimisers of slice S8 are to replace it (one way per job).
- **Documentation**: `docs/guide/STATISTICS-3.md`, `docs/tutorials/06-tall-regression.md` (checked against `math-examples`), regenerated `docs/reference/`;
  `python tools/math_tables.py s6` writes `tables/s6.jsonl` (numpy and scipy answers for regression, principal components, robust estimators, autocorrelation,
  periodogram and the GARCH likelihood). The README no longer lists tutorial 5 and statistics part 2 twice.
- **Quant maths part 1 (slice S7)**: package `quant`. `Var` (`valueAtRisk` with `VarRule` KTH_WORST / INTERPOLATED, `expectedShortfall` with `TailRule` WORST_K /
  FRACTIONAL, `weightedValueAtRisk` and `weightedExpectedShortfall`, `ageWeights`, `volatilityScaled` for filtered scenarios, `componentVar` and
  `componentExpectedShortfall` that add up to the portfolio measure, `incrementalVar`; the tail size n(1-c) is read with a 1e-9 near-tie rule); `ParametricVar` (normal,
  Student t scaled to the stated standard deviation, Cornish-Fisher with a monotonicity check, normal portfolio VaR and components); `Backtest` (`exceptions`,
  `trafficLight` reproducing the published 250-day table, `run` returning `BacktestResult` with the Kupiec and Christoffersen tests); `Aggregate` (`aggregate`
  sqrt(w'Rw), Euler `contributions`, two-level `bucketed` with optional clamped bucket sums, `diversificationBenefit`). Pure Java, no new dependency.
- **Documentation**: `docs/guide/QUANT.md`, `docs/tutorials/07-var-by-hand.md` (checked against `math-examples`), regenerated `docs/reference/`;
  `python tools/math_tables.py s7` writes `tables/s7.jsonl` (numpy and scipy).
- **Quant maths part 2 (slice S8)**: `Interpolate` (`curve` with `InterpolationKind` LINEAR / LOG_LINEAR / NATURAL_CUBIC / NOT_A_KNOT_CUBIC / MONOTONE_CUBIC and `Extrapolation`
  ERROR / FLAT / LINEAR; `surface` bilinear and bicubic), `Curve` (`value`, `slope`, closed-form `integral`, `values`) and `Surface` (`value`, `slopeX`, `slopeY`, `values`), on
  supplied nodes; package `optim`: `Optimise` (`findRoot` and `minimiseScalar` by Brent, `nelderMead` with restarts, `lbfgs` with strong-Wolfe line search and optional
  numerical gradient, `numericalGradient`, `levenbergMarquardt`, `linearProgram` two-phase simplex with Bland's rule, `quadraticProgram` primal active set), with the
  function interfaces `Scalar`, `Objective`, `GradientFn`, `Residuals`, option records and result records; `Simulate` (`standardNormals`, `pcaLoadings`, `factorDraws`, `resampleIndices`
  and `resample` with circular blocks, `brownianPaths` sequential or bridge, exact `geometricBrownianPaths` and `meanRevertingPaths`). **`Garch.fit` now calls `Optimise.nelderMead`**; the private simplex is
  gone and the fit is unchanged (same algorithm and parameters; its tests pass as before). Pure Java, no new dependency; native or SIMD paths are not part of this slice.
- **Documentation**: `docs/guide/QUANT-2.md`, `docs/tutorials/08-curves-and-draws.md` (checked against `math-examples`), regenerated `docs/reference/`; `python tools/math_tables.py s8` writes
  `tables/s8.jsonl` (scipy interpolation, least squares, HiGHS and SLSQP answers). The guard test lists `Interpolate`, `Optimise` and `Simulate`; the resampling functions are named `resample...` because
  the guard bans the word of curve construction from public names.
- **Frames, contract (slice F0)**: `docs/FRAME-CONTRACT.md`: the types, null and NaN rules, expressions, operations and their output order, the plan format (version 1, canonical JSON),
  the capability and health rules, and the parity fixture specification (files, comparison, coverage, harness).
- **Frames, Java engine (slice F1)**: new module `math-frame` (pure Java, depends on `math-core` only): `DataType`, `Column` (a float64 column is a `Vec` view), `Frame`, `Expr`
  (arithmetic, comparison, three-valued logic, null handling, casts, aggregates, rolling and cumulative windows, shift), `LazyFrame` (select, filter, with-columns, group-by, inner and left joins, as-of join with
  `by` keys and tolerance, sort, limit, concat, unpivot, pivot; every step checked against the schema), `Plan` (canonical JSON, reader that refuses what it does not know, `explain`, the optimiser: merge filters,
  filter below sort), `FrameEngine` and `JavaFrameEngine` (aggregates and windows call `Reduce`, `Moments`, `Quantiles`, so a frame result equals the maths call to the bit), `FrameParity` (the harness) and the
  parity fixture `core.jsonl` (78 hand-worked cases, checked against the contract's list of operations).
- **Documentation**: `docs/guide/FRAMES.md`, `docs/tutorials/09-frames-to-maths.md` (checked against `math-examples`: `FramesToMaths`), reference pages for the frame types (`tools/math.py docs` now also reads the Javadoc of `math-frame`).
- **Python runtime, design note (slice P0, design only)**: `docs/PYTHON-RUNTIME.md`: the one SDK (`drishti_engine_python`, pyarrow required), the pack function manifest
  (`python:` in `pack.yaml`), the type and null mapping, the move from address-space to resident-memory caps (cgroup v2, watchdog, `RLIMIT_AS` as backstop), package manifests checked and
  never installed, the security model, and the exact files each platform repository changes in i11 (nothing is built in a platform repository for i10b).
- **Python runtime, remote workers (slice P6, design only)**: `docs/PYTHON-FLIGHT.md`: a worker daemon speaking Arrow Flight (control by actions, inputs pulled from the existing data service with
  single-use call tickets, results pushed back), mutual TLS, pack functions only, a data-class gate, failure and health rules, the exact files of the follow-on slice P7 (about 90 h, after P1 to P3).
