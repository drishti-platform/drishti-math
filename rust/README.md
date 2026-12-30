<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Drishti Math kernels in Rust

The crate `drishti-math-kernel`: kernels of Drishti Math written once in Rust, with the same definitions as the Java reference and
tested against vector files written by the Java reference (and, for the tail kernels, the shared s7 table). They are plain functions over slices the caller owns: no dependencies, no I/O, no clock, no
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

No fused multiply-add, one summation order (stated exception: the cumulative weights of a weighted tail are a plain running sum in
sorted order, the s7 definition), the IEEE total order for sorting (`-0.0` before `0.0`), and `canonical` to give every NaN the one
bit pattern Java uses; the public sort and quantile functions hand out only that NaN. `unsafe` is forbidden in this crate. The same
inputs give the same bits on every host, except `age_weights`, whose `powf` is the system's libm on the native target (inside a
`.wasm` file it is the file's own code).

Sizes a caller chooses are bounded before anything is allocated (`MAX_BINS`, `MAX_GROUPS`, both 2^20), and buffers sized by the rows
are reserved with `try_reserve`: a request that cannot be met is a refusal in words, never an abort.

## Tests

```
cd rust
cargo test --offline -j 1 -- --test-threads=1
```

| Source | Checked |
|---|---|
| `rust/vectors/*.jsonl`, pinned by `rust/vectors/SHA256SUMS` | sums, dots, all nine quantile rules, histograms, grouped sums, filter masks, position totals, bit for bit against the Java `Reduce`, `Quantiles` and `Moments`; refusal words (see `vectors/README.md`) |
| `java/math-core/src/test/resources/tables/s7.jsonl` (read in place, never written) and `rust/vectors/s7-additions.jsonl` | tail quantile and means, weighted tails, age weights, tail split by position, against the numpy formulations of `tools/math_tables.py s7` (the tail kernels have no Java twin in drishti-math), 1e-12 relative |

A missing or changed vector file fails the tests; nothing is skipped.

## Toolchain and build

`rust-toolchain.toml` pins Rust 1.98.1. The crate has no dependencies, so nothing is fetched at build or test time. It is an `rlib`:
the exported ABI and the `cdylib` for WebAssembly come in their own crate, after the Rust module contract. The release profile is
`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip`, no debug information.
