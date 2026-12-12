<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->

# Backtest

## `double[] exceptions(Vec pnl, Vec var)`

One 0 or 1 per day: 1 when `pnl[i] < -var[i]` (the loss is strictly larger than the forecast). The two series are aligned by day.

- since: 0.1.0
- complexity: O(n) time, O(n) memory
- accuracy: exact comparison; a NaN in either series is refused

## `Zone trafficLight(int trials, int exceptions, double c)`

The traffic-light zone of `exceptions` in `trials` days at confidence `c`: the cumulative binomial probability `P(X <= exceptions)` for `X ~ Binomial(trials, 1 - c)` below 95 percent is green; from 95 percent to below 99.99 percent (rounded to the four digits of the published table, so a value of at least 0.99985) is yellow; above is red. For 250 days at 99 percent this gives the published table: 0 to 4 green, 5 to 9 yellow, 10 or more red.

- since: 0.1.0
- complexity: O(sqrt(trials)) time (one binomial cdf), O(1) memory
- accuracy: exact zones for the published 250-day table (tested); cdf relative 1e-12

## `BacktestResult run(Vec pnl, Vec var, double c)`

A full backtest: the exceptions of `pnl` against `var`, their zone, and the Kupiec and Christoffersen tests at the level `c`.

- since: 0.1.0
- complexity: O(n) time, O(n) memory
- accuracy: statistics and p values as in HypothesisTests (1e-13 and 1e-12 relative)
