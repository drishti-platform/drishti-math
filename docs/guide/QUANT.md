---
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved. Drishti Math. Proprietary: see LICENSE.
title: "Quant maths, part 1: value-at-risk, expected shortfall, backtests, aggregation"
covers: math-core 0.1.0 (pure Java), packages com.ash.drishtiplatform.math.quant (.risk, .backtest, .aggregate) and .interp
---

<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# Quant maths, part 1

The functions of `Var`, `ParametricVar`, `Backtest` and `Aggregate`. They take numbers and views and return numbers: no trade, instrument or
regulatory recipe appears here (which weights and which matrices a regulation prescribes belongs to the caller). They stand on the
[statistics guides](STATISTICS.md) (sorting, the Student and normal quantiles of [part 2](STATISTICS-2.md), the Kupiec and Christoffersen tests) and on the summation
order of [Numerics, part 1](NUMERICS.md). The signatures are in the generated [reference](../reference/README.md) (`Var`, `ParametricVar`, `Backtest`, `Aggregate`);
the hands-on version is [Tutorial 7](../tutorials/07-var-by-hand.md), whose code and output are checked against `math-examples`.

**How the numbers are checked.** `python tools/math_tables.py s7` (numpy and scipy, run by hand, nothing is installed by it) writes
`java/math-core/src/test/resources/tables/s7.jsonl`: seeded data and the answers of independent numpy formulations of each definition (a sort and an
index for the kth-worst and interpolated values, the integral of the empirical quantile function for the fractional expected shortfall, `cumsum` and
`searchsorted` for weighted scenarios), `scipy.stats.norm` and `scipy.stats.t` with numerical integration of the tail for the parametric forms, and
`scipy.stats.binom` for the traffic-light zones. The tests read the file and need no Python; Apache Commons Math 3.6.1 (test scope only) is a second
reference for the normal and Student quantiles. Every function also has by-hand cases in the tests. Tolerances are relative to `max(1, |value|)`.

## Conventions

- **Sign.** The input is **profit and loss**: profit positive, loss negative. Every result is a **loss**: a positive number is money at risk, a negative
  one means the chosen tail of the scenarios is a gain.
- **Confidence level** `c` in the open interval (0, 1), for example 0.99. The **tail size** is `t = n (1 - c)` scenarios for `n` scenarios. A `t` within
  `1e-9` (relative) of a whole number is that number: 500 scenarios at 0.99 are exactly 5, not 5.000000000000004 (which would make the rule take the 6th
  scenario). The choice is stated once here and is the same in every function.
- **Order.** Scenarios are sorted ascending by profit and loss (worst first) under the IEEE total order; ties keep the lower scenario first (stable). Sums use
  the library's pairwise order, so results do not depend on the view kind (heap, direct, strided).
- **NaN** in profit and loss is refused in words: a loss measure of data with a hole has no meaning. Infinities are legal values.
- **Options, not functions.** The rank rule (`VarRule`) and the tail rule (`TailRule`) are arguments of the same functions.

## 1. Historical value-at-risk and expected shortfall (`Var`)

Let `s_1 <= s_2 <= ... <= s_n` be the sorted profit and loss, `L_i = -s_i` the losses, worst first, and `t = n (1 - c)`.

**Value-at-risk (`valueAtRisk`).**
`KTH_WORST`: `VaR = L_k` with `k = max(1, ceil t)`: the smallest loss level that no more than `t` scenarios reach or exceed. It is the value the quantile rules R1 of
[Statistics, part 1](STATISTICS.md) give at probability `1 - c`. `INTERPOLATED`: with `m = floor t` and `f = t - m`, `VaR = (1 - f) L_m + f L_{m+1}`; when `t < 1` it is `L_1`;
when `t` is whole it equals `L_t`, the kth-worst value, so the two rules agree whenever they can. *Algorithm:* one sort, then two reads (the pairwise sum of the
weighted entries, of which all but one or two are zero). *Accuracy:* exact order statistics of the input; the blend is one multiply-add pair. *Complexity:* `O(n log n)` time, `O(n)` memory.

**Expected shortfall (`expectedShortfall`).** The average loss in the tail.
`WORST_K`: the mean of the `k = max(1, ceil t)` worst losses (the tail count of the kth-worst rule).
`FRACTIONAL`: the mean over a tail of probability mass exactly `1 - c`, `ES = (L_1 + ... + L_m + f L_{m+1}) / t` (the Acerbi-Tasche definition for a discrete distribution, which is also
`-(1/(1-c))` times the integral of the empirical quantile function over `(0, 1 - c)`); for `t < 1` it is `L_1`. It is coherent (sub-additive), which the kth-worst VaR is not. For
a whole `t` the two tail rules agree, and `ES >= VaR` always (the value-at-risk is one of the averaged terms or lies between them). *Accuracy:* checked against numpy to `1e-12`. *Complexity:* `O(n log n)` time, `O(n)` memory.

**Weighted scenarios (`weightedValueAtRisk`, `weightedExpectedShortfall`).** Each scenario `i` has a weight `w_i >= 0` (any scale; the total `W` is used). Sort by profit and loss (stable), let
`C_p` be the cumulative weight of the first `p` scenarios and `a = (1 - c) W` the tail mass. VaR is the loss of the first scenario `p*` with `C_p >= a` (to a relative `1e-12`);
the expected shortfall is `(sum_{p<p*} w_p L_p + (a - C_{p*-1}) L_{p*}) / a`: the boundary scenario counts for the part of its weight inside the tail. With equal weights they equal
the kth-worst VaR and the fractional ES (tested to 1e-15 for the VaR and 1e-12 for the ES). Weights from `ageWeights(n, lambda)` (`w_i = lambda^(n-1-i) (1 - lambda) / (1 - lambda^n)`, index `n - 1` the newest) give the age-weighted
(Boudoukh-Richardson-Whitelaw) measure; weights concentrated on chosen scenarios give a tail-weighted one. *Complexity:* `O(n log n)` time, `O(n)` memory.

**Filtered scenarios (`volatilityScaled`).** Filtered historical simulation: `x_i * sigma_now / sigma_i`, each historical profit and loss rescaled from the volatility of its day to today's. The volatilities
come from the caller (for example `Series.ewmaVariance`, `Garch`), they are not estimated here; the result goes to `valueAtRisk` as any other scenario set. `O(n)`.

**Components (`componentVar`, `componentExpectedShortfall`).** Rows of a matrix are scenarios, columns are positions; the portfolio is the row sum. For the weights `v_p` that define the measure over the sorted
portfolio scenarios (VaR: 1 on the `k`-th, or `1 - f` and `f` on the `m`-th and `(m+1)`-th; ES: the tail weights, divided by `k` or `t`), the component of position `j` is `-sum_p v_p x_{j, order(p)}` (divided likewise). Then the components add up to the
portfolio measure (it is linear in the tail scenarios), and each is the derivative of the measure with respect to scaling position `j`, so *component = marginal x size* (Euler). The historical VaR component
is a single-scenario estimate and is noisy; the ES component averages over the tail and is steadier. The same sort (stable, ties to the lower row) as the portfolio measure is used, so the scenario is the same.
*Accuracy:* components sum to the measure to `1e-12` relative (tested on three seeded books). *Complexity:* `O(n log n + n m)` time, `O(n + m)` memory. Components of *weighted* scenarios are not provided.

**Incremental VaR (`incrementalVar`).** `VaR(base + added) - VaR(base)`: the effect of adding a position to a portfolio. Removing position `x` from `P` is `incrementalVar(P - x, x)`, the same number read the other way; it is not the component
(the component is the first-order allocation, the incremental figure the finite change).

**Edge cases.** One scenario: every VaR is its loss. `c` so high that `t < 1`: the worst loss. All scenarios gains: negative VaR. Empty input, `c` outside (0, 1), a weight that is negative, infinite or NaN, a zero total weight, or a length mismatch: refused in words.

## 2. Parametric forms (`ParametricVar`)

With `mean` the expected profit, `sigma` the standard deviation of profit and loss, `z = Phi^-1(c)`:

- **Normal.** `VaR = -mean + sigma z`, `ES = -mean + sigma phi(z) / (1 - c)`. Accuracy is that of the normal quantile (relative `1e-13`).
- **Student t** with `nu > 2` degrees of freedom, **scaled to the stated standard deviation** (a t has variance `nu / (nu - 2)`, so the scale is `s = sigma sqrt((nu - 2)/nu)`): `VaR = -mean + s q`, `q = t_nu^-1(c)`;
  `ES = -mean + s f_nu(q) (nu + q^2) / ((nu - 1)(1 - c))`. As `nu -> infinity` both tend to the normal figures (tested). Relative `1e-12`.
- **Cornish-Fisher.** The normal quantile corrected for skewness `S` and excess kurtosis `K`: `z_cf = z + (z^2 - 1) S/6 + (z^3 - 3z) K/24 - (2z^3 - 5z) S^2/36`, `VaR = -mean + sigma z_cf`. The polynomial is a good quantile only while it is increasing in `z`: where its derivative
  `1 + zS/3 + (3z^2 - 3) K/24 - (6z^2 - 5) S^2/36` at the requested level is not positive, the call is refused in words instead of returning a number that is not a quantile. No expected shortfall is given (there is no standard one for the expansion).
- **Portfolio (`normalPortfolioVar`, `componentNormalVar`).** For exposures `w` and the covariance matrix `Sigma` of the risk factors (mean zero): `VaR = z sqrt(w' Sigma w)`, components `z w_i (Sigma w)_i / sqrt(w' Sigma w)` which add up to it. These are `Aggregate.aggregate` and `Aggregate.contributions` times `z`.

`O(1)` per scalar form (a few incomplete-beta evaluations for the Student quantile); `O(m^2)` for `m` exposures.

## 3. Backtests (`Backtest`)

**Exceptions (`exceptions`).** Day `i` is an exception when `pnl_i < -var_i` (strict). The forecast of each day is paired with that day's outcome by the caller; a NaN is refused. The result is the 0/1 series the tests of
[Statistics, part 2](STATISTICS-2.md) take.

**Traffic light (`trafficLight`).** With `X ~ Binomial(trials, 1 - c)`, the cumulative probability `P(X <= exceptions)` is below 0.95: green; from 0.95 up to 99.99 percent: yellow; red from 99.99 percent, where the boundary is read at the four digits of the
published table (so a value of 0.99985 or more is red). For 250 days at 99 percent this reproduces the published table exactly (0 to 4 green, 5 to 9 yellow, 10 and more red; tested for every count against `scipy.stats.binom` for four `(trials, c)` pairs).

**Full backtest (`run`).** Returns a `BacktestResult`: trials, exceptions, expected number `trials (1 - c)`, the zone, Kupiec's proportion-of-failures test, and Christoffersen's independence and conditional coverage tests (null for a single day). Statistics and p values
are those of `HypothesisTests` (`1e-13`, `1e-12`). A model is rejected at level `a` when `pValue < a` (`TestResult.rejects`). Kupiec has little power on a year of data: the zone and the tests answer different questions, and both are reported.

## 4. Aggregation by correlation (`Aggregate`)

**Aggregate (`aggregate`).** `K = sqrt(w' R w)` for weighted inputs `w` and a correlation (or covariance) matrix `R`. `R` must be square with `w`'s length and symmetric to `1e-12` relative to its largest entry; the quadratic form is computed in the library's pairwise order; a form that is negative by more than
rounding (`1e-12` of the sum of the absolute terms) means `R` is not positive semi-definite and the call is refused in words (repair it with `nearestCorrelation` of [Numerics, part 2](NUMERICS-2.md)); a smaller negative is zero. Correlation 0 gives the root of the sum of squares, 1 the plain sum, -1 the difference. Summing standalone
VaRs with their correlations this way is the Gaussian-copula (variance-covariance) aggregation. *Accuracy:* relative `1e-13` against numpy on seeded matrices of 1, 2, 5 and 12 inputs. `O(m^2)` time, `O(m)` memory.

**Allocation (`contributions`).** The Euler parts `w_i (R w)_i / K`: they add up to `K` (tested to `1e-13`) and each is the derivative of `K` with respect to scaling input `i`. All zeros when `K = 0`.

**Two levels (`bucketed`).** Inputs in buckets `b` with within-bucket matrices `R_b` and a matrix `G` between buckets: `K_b = sqrt(s_b' R_b s_b)`, `S_b = sum of bucket b's inputs`, clamped to `[-K_b, K_b]` when asked, and
`total = sqrt(sum_b K_b^2 + sum_{b != c} G_bc S_b S_c)` (the diagonal of `G` is ignored). The result (`BucketedAggregate`) holds the total, each `K_b` and each (clamped) `S_b`. Clamping keeps the total real when the sums of the buckets are large compared with their
aggregates; without it, or with a `G` that is not a correlation matrix, the final argument can be negative and is refused in words. With one bucket the total equals `aggregate` exactly. `O(sum m_b^2 + B^2)`.

**Diversification (`diversificationBenefit`).** `1 - K / sum(standalone)`: the fraction of the undiversified total that the correlations remove; 0 for perfect correlation. Standalone measures must be non-negative with a positive sum.

## What is not here

The design's other quant functions (curves and interpolation, optimisation, simulation drivers) are slice S8. Euler allocation of the two-level aggregate to its inputs, components of weighted scenarios and an expected-shortfall backtest are not yet provided.

See also: [Tutorial 12](../tutorials/12-ranks-and-tests.md) (Kupiec and Christoffersen in detail), the [cookbook](../COOKBOOK.md) (recipe 4) and [pitfalls and memory](PITFALLS.md).
