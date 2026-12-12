<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->

# Aggregate

## `double aggregate(Vec w, Mat r)`

The aggregate `sqrt(w' R w)`. A tiny negative form (within rounding) is read as zero; a clearly negative one is refused.

- since: 0.1.0
- complexity: O(m^2) time, O(m) memory for m inputs
- accuracy: relative 1e-13 against numpy on seeded inputs; exact for one input (the absolute value times the square root of its variance)

## `double[] contributions(Vec w, Mat r)`

The Euler allocation of the aggregate to its inputs: `w_i (R w)_i / sqrt(w' R w)`. The parts add up to `aggregate` and each is the derivative of it with respect to scaling input `i`. All zeros when the aggregate is zero.

- since: 0.1.0
- complexity: O(m^2) time, O(m) memory
- accuracy: the parts sum to the aggregate to 1e-13 relative (tested); checked against numpy

## `BucketedAggregate bucketed(Vec[] inputs, Mat[] within, Mat across, boolean clamp)`

Two-level aggregation. `inputs[b]` are the weighted inputs of bucket `b`, `within[b]` their correlation matrix. Each bucket gives `K_b = sqrt(s' R_b s)`; the buckets then combine through `across` (the correlation between buckets, zero or ignored on the diagonal): `total = sqrt(sum_b K_b^2 + sum_{b != c` across[b][c] S_b S_c)}, where `S_b` is the sum of the bucket's inputs, clamped to the interval `[-K_b, K_b]` when `clamp` is true. A negative argument of the final root (beyond rounding) is refused.

- since: 0.1.0
- complexity: O(sum m_b^2 + B^2) time, O(max m_b + B) memory
- accuracy: relative 1e-13 against numpy on seeded buckets; with one bucket the total equals its own aggregate exactly

## `double diversificationBenefit(Vec standalone, double aggregate)`

The diversification benefit of an aggregate: `1 - aggregate / sum(standalone)`, the fraction of the undiversified total that the correlations remove. The standalone measures must not be negative and must have a positive sum.

- since: 0.1.0
- complexity: O(m) time, O(1) memory
- accuracy: one subtraction and one division, exact to rounding
