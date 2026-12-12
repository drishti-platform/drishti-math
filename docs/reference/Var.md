<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->

# Var

## `double valueAtRisk(Vec pnl, double c, VarRule rule)`

The value-at-risk of the scenario profit and loss `pnl` at confidence `c`, read under the rank rule.

- since: 0.1.0
- complexity: O(n log n) time (one sort), O(n) memory
- accuracy: exact order statistics of the input; the interpolated form is one multiply-add pair; checked against a numpy sort of seeded P&L and by hand

## `double expectedShortfall(Vec pnl, double c, TailRule rule)`

The expected shortfall of `pnl` at confidence `c`: the average loss over the tail, under the tail rule.

- since: 0.1.0
- complexity: O(n log n) time (one sort), O(n) memory
- accuracy: the tail is summed in the library's pairwise order; checked against numpy on seeded P&L; never below the value-at-risk of the same tail

## `double weightedValueAtRisk(Vec pnl, Vec weights, double c)`

The value-at-risk of weighted scenarios: the loss of the first scenario, from the worst, whose cumulative weight reaches the tail mass `(1 - c)` of the total weight. With equal weights it is the `VarRule#KTH_WORST` value. Weights from `ageWeights` give an age-weighted measure; weights concentrated on a region give a tail-weighted one.

- since: 0.1.0
- complexity: O(n log n) time (one stable argsort), O(n) memory
- accuracy: exact: a weighted order statistic; equals the kth-worst value for equal weights (tested)

## `double weightedExpectedShortfall(Vec pnl, Vec weights, double c)`

The expected shortfall of weighted scenarios: the weighted mean loss over the tail of mass `(1 - c)` of the total weight, the scenario that straddles the boundary counted for the part of its weight inside. With equal weights it is the `TailRule#FRACTIONAL` value.

- since: 0.1.0
- complexity: O(n log n) time (one stable argsort), O(n) memory
- accuracy: the Acerbi-Tasche tail mean of a discrete distribution; equals the fractional expected shortfall for equal weights (tested)

## `double[] ageWeights(int n, double lambda)`

Exponentially decaying weights for `n` scenarios in time order (index 0 the oldest, `n - 1` the newest): `w[i] = lambda^(n-1-i) (1 - lambda) / (1 - lambda^n)`, summing to 1. `lambda = 1` gives equal weights.

- since: 0.1.0
- complexity: O(n) time, O(n) memory
- accuracy: closed form, relative 1e-15 per weight; the weights sum to 1 within n eps

## `double[] volatilityScaled(Vec pnl, Vec sigma, double sigmaNow)`

Rescales each historical profit and loss from the volatility of its day to the volatility of today: `pnl[i] * sigmaNow / sigma[i]` (the filtered historical simulation of Barone-Adesi and Giannopoulos). `sigma` is supplied by the caller (for example from `Series.ewmaVariance` or a GARCH fit) and must be positive.

- since: 0.1.0
- complexity: O(n) time, O(n) memory
- accuracy: one multiplication and one division per scenario, exact to rounding

## `double[] componentVar(Mat positions, double c, VarRule rule)`

The component value-at-risk of each position: rows of `positions` are scenarios, columns are positions, entries are profit and loss. The portfolio is the row sum; each component is the position's own loss in the scenario (or the blend of two) that sets the portfolio value-at-risk, so the components add up to `valueAtRisk` of the portfolio (to rounding) and each is the derivative of the measure with respect to scaling that position (Euler allocation). Ties between scenarios go to the lower row.

- since: 0.1.0
- complexity: O(n log n + n m) time, O(n + m) memory
- accuracy: components sum to the portfolio value-at-risk to 1e-12 relative (tested); the same scenario as valueAtRisk

## `double[] componentExpectedShortfall(Mat positions, double c, TailRule rule)`

The component expected shortfall of each position: the average loss of the position over the scenarios of the portfolio tail (the boundary scenario for its fraction). The components add up to `expectedShortfall` of the portfolio under the same tail rule.

- since: 0.1.0
- complexity: O(n log n + n m) time, O(n + m) memory
- accuracy: components sum to the portfolio expected shortfall to 1e-12 relative (tested)

## `double incrementalVar(Vec base, Vec added, double c, VarRule rule)`

The incremental value-at-risk of adding a position: `VaR(base + added) - VaR(base)`, both profit and loss vectors over the same scenarios. To measure removing a position `x` from a portfolio `P`, ask for the effect of adding it back to `P - x` and read the same number: the contribution of `x` to `P`.

- since: 0.1.0
- complexity: O(n log n) time, O(n) memory
- accuracy: difference of two exact order statistics
