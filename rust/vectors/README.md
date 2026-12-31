<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Kernel vector files

Expected values for the Rust kernels, written from the real drishti-math Java functions (Drishti Math 0.4.0 preview classes of
`s15/math-additions`, commit 8d78061) by a throw-away generator outside the repository. The Rust tests read them in place; each file is
pinned by its SHA-256 in `SHA256SUMS`, and a missing or changed file fails the tests. Doubles are 16 hex digits of their IEEE bits
(NaN written canonical, `7ff8000000000000`). A long input may be given as `{"seed": s, "n": n}`: the shared generator, SplitMix64
then `(u - 0.4) * 2^((z & 63) - 32)` with `u` the top 53 bits (`tests/common/mod.rs`, `gen`).

| File | Written by | Compared |
|---|---|---|
| `reduce.bits.jsonl` (V1) | `Reduce.sum`, `Reduce.dot`: lengths 0 to 1 000 003 across the block edges, signed zeros, infinities, NaN, cancellation | bit for bit |
| `quantiles.bits.jsonl` (V2) | `Quantiles.quantile` and `Quantiles.quantiles`, all nine rules, 31 data sets (ties, signed zeros, infinite neighbours), 17 probabilities | bit for bit |
| `histogram.bits.jsonl` (V3) | `Moments.histogram`: the five cases of `additions.json`, one bound given, the huge path, values on edges, signed zeros, refusals with Java's words | bit for bit |
| `group_sum.bits.jsonl` (V4) | `Reduce.sum` of the kept terms of each group (groups of 0, 1, 128, 129, 1000 terms; bitmaps; mask; all null; a bad code) | bit for bit |
| `filter.jsonl` (V5) | Java comparisons on NaN, null, signed zeros and infinities, lengths 0 to 65; masks as hex bytes | byte for byte |
| `positions.bits.jsonl` (V6) | `Reduce.sum` per scenario over 3, 129 and 257 positions, scaled and kept; scale 0 on an infinite position | bit for bit |
| `s7-additions.jsonl` (V7) | numpy, the formulations of `tools/math_tables.py s7` unchanged: tail edge rows (n = 1, t < 1, t = n, ties, snap edges, zero and tied weights, tied totals) | 1e-12 relative |
| `refusals.jsonl` (V8) | Java's words for the Java twins (quantile, dot); the stated words of the kernels with no Java twin | exact text |

Bit files are never written or compared from the native target for functions that call a maths library (`age_weights` uses `powf`).

The analytics kernel vectors live in `kernel/` with their own `SHA256SUMS`. Unlike the files above, their generator is in the
repository: `KernelVectors` in the test sources of `math-core`, run by `KernelVectorsTest`, which fails when a committed file differs
from what the Java functions write today. Each row names its source: the Java function, or the stated definition where the kernel goes
past its Java twin (missing values, masks, descending orders, several keys, dense ranks, partitions, partial windows).

The join vectors live in `join/` with their own `SHA256SUMS`: `join.bits.jsonl`, written by `JoinVectorsGen` in the test sources of
`math-frame` from `JavaFrameEngine` (`LazyFrame.join`, `joinAsof`, `joinAsofWithin`): the pairs, the as-of matches and Java's refusal
words, compared exactly by `tests/join_kernels.rs`. The generator is deterministic (a fixed SplitMix64 stream): two runs give one file.
