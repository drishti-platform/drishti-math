<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Drishti Math kernels in Rust

The crate `drishti-math-kernel`: kernels of Drishti Math written once in Rust, with the same definitions as the Java reference and
tested against vector files written by the Java reference (and, for the tail kernels, the shared s7 table). They are plain functions over slices the caller owns: no dependencies, no I/O, no clock, no
randomness, no threads and no global state.

**Status: preview.** The kernels are built into one WebAssembly file for the browser
(`dist/drishti_kernel.wasm`), which the Elements library `drishti-analytics` will vendor by hash. The server keeps its Java maths.

## The workspace

| Crate | Folder | Kind | What |
|---|---|---|---|
| `drishti-math-kernel` | `.` | rlib, `unsafe` forbidden | the kernels (this file's tables) |
| `drishti-wasm-abi` | `abi/` | rlib, the only hand-written `unsafe` | ABI 1: request and response blocks, `dr_alloc`, `dr_free`, `dr_call`, the `drishti.abi` section, the `dr_export!` macro; a native host (`abi::host`) so every block path runs under `cargo test` |
| `drishti-math-wasm` | `wasm/` | cdylib | the function table over the kernels, exported with `dr_export!`; built into `dist/drishti_kernel.wasm` |

The ABI crate is a library rather than the file itself so that other browser kernels (a module's own crate) use the same blocks.

## The browser file

`dist/drishti_kernel.wasm` (+ `drishti_kernel.wasm.sha256`, `kernel.abi.json` = its `drishti.abi` section, `kernel.bits.json`) is committed.

```
python rust/build_wasm.py build  --target-dir DIR    # the one build command (FD-1 section 4) on the pinned 1.98.1, then the static checks
python rust/build_wasm.py verify --target-dir DIR    # fails unless the sources build the committed bytes
python rust/build_wasm.py twice  --target-dir DIR    # two copies of the sources in two folders must give the committed bytes
node rust/node/kernel_vectors.mjs [--write]          # Node runs the committed file (empty import object); --write writes kernel.bits.json
python -m unittest rust/test_build_wasm.py           # the static checks against the hand-made refusal fixtures (tests/fixtures/refusals)
```

- **Exports:** exactly `memory`, `dr_alloc`, `dr_free`, `dr_call` (plus the linker's `__data_end`, `__heap_base`); no imports, no start
  section, one memory with a declared maximum of 1 024 MiB. The function list is the `drishti.abi` section (`kernel.abi.json`).
- **Resident use:** columns are written once into `dr_alloc` blocks and stay; requests point at them; the caller frees every request
  and response block with `dr_free`. 10 000 calls on one instance leave its memory size unchanged after the first 100 (Node test).
- **What the file checks, and what stays the caller's duty:** every request offset and length is checked against the memory, and
  every field ABI 1 says is zero must be zero (status 1 otherwise), so no request can make the file read or write outside its own
  linear memory. The file cannot check the ownership rule: freeing a wrong address or length, freeing twice, or pointing an item at
  memory the caller does not own (a freed block, the allocator's free space). That stays inside the one instance (no imports), but
  can corrupt it and give a wrong figure rather than a trap. So the caller frees each block once, and drops the instance after any
  malformed answer, trap or status 1 it did not expect.
- **The profile is proven on the file:** `build_wasm.py check` decodes every instruction (immediates included) and refuses SIMD,
  atomics, Memory64, reference types, tail calls, exceptions and multi-memory by name; exports are checked by kind and signature;
  the `drishti.abi` section by size (64 KiB), count (64 functions), names and types.
- **Never a trap for memory:** a buffer the memory cannot hold is status 2 in words, and the instance keeps answering.
- **Wrapper conventions:** a missing value is left out (sums skip it; quantiles, tails and histograms take the present values); an
  empty `weights` means none and an empty `mask` means every row; masks are `bool[]`; a P&L matrix is `f64[][]` with one row per
  position, read in place; a kernel refusal is status 4 with its words.
- **Parity:** `kernel.bits.json` is written by Node only (never the native target), and the Node test also runs the Java-written
  vectors through the file: every value bit for bit.

## What it computes

| Module | What |
|---|---|
| `sum` | sums, dot products and weighted sums in the library's one summation order (blocks of 128, block sums combined pairwise), equal to the Java `Reduce` bit for bit |
| `quantile` | the nine sample quantile rules of Hyndman and Fan, as the Java `Quantiles` computes them (positions, fuzz, blend, refusals) |
| `tail` | the lower-tail quantile and tail mean of a sample as losses (historical value at risk and expected shortfall of a P&L vector): k-th, interpolated, k-th mean, fractional mean; weighted tails; age weights |
| `group` | sums per group code, with optional weights and a row mask; each group equals the plain sum of its terms |
| `filter` | row masks from comparisons, ranges and code sets; masks combined and applied |
| `histogram` | equal-width histograms, as the Java `Moments.histogram` computes them |
| `positions` | what-if totals with positions scaled or dropped, group totals of a P&L block, and the tail of the total split by position |
| `moments` | count, mean, minimum, maximum and the two variances, as the Java `MomentsAccumulator` computes them (blocks of 128 about the first value, Pébay merges), equal to `Moments.summary` bit for bit; `minmax` as `Math.min` / `Math.max` fold |
| `keys` | several code columns combined into one mixed-radix code (at most 4, product at most 2³²); codes made dense in first-seen order with the first row of each |
| `group` (aggregates) | count, sum, min, max, mean, sample variance (two passes) and weighted sum per group; sums over two codes (pivot cells) |
| `order` | stable multi-key orders (at most 4 keys of f64, i64 or u32; direction and null placement per key) in the Java total order, top-k equal to the order cut, ranks (min, max, dense, ordinal, average; ties by `==`, as the Java `Ranks`), gathers |
| `window` | running sum, min, max; rolling sum, mean, min, max (each window summed afresh); lag and difference; each by partition and in a given row order |
| `join` | equi-joins of 1 to 4 key columns (u32, i64, f64: `±0.0` one key, NaN matches NaN, a missing key matches nothing) by hash or by sort-merge, inner and left, as index pairs in the Java `Tables.join` order, counted first and refused above the caller's cap (at most 2²⁶ pairs); the as-of join of `Tables.joinAsof` (last right row at or below, by keys, tolerance). In the browser file as `join_pairs` (`how` 0 inner, 1 left; `max_pairs` 0 = the 2²⁶ ceiling) and `join_asof` (`on` kinds 1 f64, 2 i64; a tolerance of +infinity is none), the key columns in four slots a side as for `argsort`; the file sees no names, so the as-of words call the column `'on'` and the caller puts the column's name in its place. The hash path bounds its probe steps and hands crafted colliding keys to the sort-merge path (same pairs). No key columns, key columns of different kinds on the two sides, and `on` columns of different kinds are refused, as Java's plan check (`Schemas`) refuses them. **Differences from Java:** those words name no column in the kernel for the equi-join (it has no names; the plan layer words them first); `u32` and `i64` keys are two kinds (Java has only `int64`); `u32` codes must come from one dictionary on both sides (the caller's promise, held by the plan layer with the origin guard). An `i64` `on` value is read as the nearest double, as in Java: values above 2⁵³ that round together are one time |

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
| `rust/vectors/kernel/*.jsonl`, pinned by `rust/vectors/kernel/SHA256SUMS` | the analytics kernels: moments and minmax against `Moments.summary`; ranks against `Ranks.rank`; one-key orders against `Sorting.argsort`; rolling extremes against `Series.rollingMin` / `rollingMax`; differences against `Series.difference`; group, pivot, block, prefix and window sums against `Reduce.sum` of the terms the definition keeps; keys, gathers and multi-key orders against the stated definition; refusal words. Every row names its source |
| `rust/tests/join_kernels.rs`, `rust/vectors/join/join.bits.jsonl` pinned by `rust/vectors/join/SHA256SUMS` | the joins against a nested-loop restatement of `Tables.join` / `Tables.joinAsof` on generated tables (hash and merge pair for pair), and against the Java twin file written by `JoinVectorsGen` (math-frame test scope) from `JavaFrameEngine`: pairs, as-of matches and Java's refusal words exactly. After a change of the Java joins, compile `math-core` and `math-frame` (main) with the generator and run `java -cp <classes> com.ash.drishtiplatform.math.frame.JoinVectorsGen rust/vectors/join` |
| `rust/vectors/*.jsonl`, pinned by `rust/vectors/SHA256SUMS` | sums, dots, all nine quantile rules, histograms, group sums (`group_agg`), filter masks, position totals, bit for bit against the Java `Reduce`, `Quantiles` and `Moments`; refusal words (see `vectors/README.md`) |
| `java/math-core/src/test/resources/tables/s7.jsonl` (read in place, never written) and `rust/vectors/s7-additions.jsonl` | tail quantile and means, weighted tails, age weights, tail split by position, against the numpy formulations of `tools/math_tables.py s7` (the tail kernels have no Java twin in drishti-math), 1e-12 relative |

A missing or changed vector file fails the tests; nothing is skipped. The analytics vectors are written by
`java/math-core/src/test/java/com/ash/drishtiplatform/math/testsupport/KernelVectors.java` and guarded by `KernelVectorsTest`, which fails
when the files differ from what the Java functions write; after a change of a Java function, write them again with
`./mvnw -o -pl math-core test -Dtest=KernelVectorsTest -Dkernel.vectors.write=true` (in `java/`).

## Toolchain and build

`rust-toolchain.toml` pins Rust 1.98.1. The crate has no dependencies, so nothing is fetched at build or test time. It is an `rlib`:
the exported ABI and the `cdylib` for WebAssembly come in their own crate, after the Rust module contract. The release profile is
`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip`, no debug information.
