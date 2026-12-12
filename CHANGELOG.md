<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Changelog

Entries are written per release; the work of the next release is listed first, under Unreleased.

## Unreleased (0.1.0)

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
