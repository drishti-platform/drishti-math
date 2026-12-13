/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quant.backtest;

import com.ash.drishtiplatform.math.stats.test.TestResult;

/**
 * The outcome of a backtest of daily value-at-risk against profit and loss.
 *
 * @param trials the number of days compared
 * @param exceptions the days on which the loss exceeded the value-at-risk
 * @param expected the number of exceptions the confidence level predicts (trials times one minus the level)
 * @param zone the traffic-light zone of the number of exceptions
 * @param coverage Kupiec's proportion-of-failures test
 * @param independence Christoffersen's independence test, null when fewer than two days
 * @param conditionalCoverage Christoffersen's conditional coverage test, null when fewer than two days
 */
public record BacktestResult(int trials, int exceptions, double expected, Zone zone, TestResult coverage, TestResult independence,
        TestResult conditionalCoverage) {
}
