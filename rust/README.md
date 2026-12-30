<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Drishti Math kernels in Rust

The crate `drishti-math-kernel`: kernels of Drishti Math written once in Rust, with the same definitions as the Java reference and
tested against the same vector files. They are plain functions over slices the caller owns: no dependencies, no I/O, no clock, no
randomness, no threads and no global state.

**Status: preview.** The functions and their tests are here. The exported ABI and the WebAssembly build are not: they follow the Rust
module contract, which is designed first.

## What it computes

| Module | What |
|---|---|
| `sum` | sums, dot products and weighted sums in the library's one summation order (blocks of 128, block sums combined pairwise), equal to the Java `Reduce` bit for bit |
| `quantile` | the nine sample quantile rules of Hyndman and Fan, as the Java `Quantiles` computes them (positions, fuzz, blend, refusals) |
| `tail` | the lower-tail quantile and tail mean of a sample as losses (historical value at risk and expected shortfall of a P&L vector): k-th, interpolated, k-th mean, fractional mean; weighted tails; age weights |
| `group` | sums per group code, with optional weights and a row mask; each group equals the plain sum of its terms |
| `filter` | row masks from comparisons, ranges and code sets; masks combined and applied |
| `histogram` | equal-width histograms, as the Java `Moments.histogram` computes them |
| `positions` | what-if totals with positions scaled or dropped, and the tail of the total split by position |

Columns are values plus an optional validity bitmap in the Arrow layout (one bit per row, least significant bit first). A missing row
adds nothing to a sum and is never kept by a mask. Refusals are `KernelError` values with the reason in words.

## Determinism

No fused multiply-add, one summation order, the IEEE total order for sorting (`-0.0` before `0.0`), and `canonical` to give every NaN
the one bit pattern Java uses. The same inputs give the same bits on every host.

## Tests

```
cd rust
cargo test --offline -j 1 -- --test-threads=1
```

The tests read the vector files of the Java reference in place (they never write them):

| File | Checked |
|---|---|
| `java/math-core/src/test/resources/tables/s7.jsonl` | tail quantile and means (16 rows), weighted tails (6), age weights (1), tail split by position (3) |
| `java/math-core/src/test/resources/vectors/additions.json` | histograms (5 cases), when the checkout has the file |

Tolerance: 1e-12 relative, scaled by `max(1, |expected|)`, as the Java table tests use; selected order statistics are compared bit for bit.

Toolchain: Rust 1.98 (`rust-version` in `Cargo.toml`). The crate has no dependencies, so nothing is fetched at build or test time.
