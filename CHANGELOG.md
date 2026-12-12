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
