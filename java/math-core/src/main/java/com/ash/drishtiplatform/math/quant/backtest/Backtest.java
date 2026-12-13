/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quant.backtest;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.stats.distribution.Distributions;
import com.ash.drishtiplatform.math.stats.test.HypothesisTests;

/**
 * Backtesting of daily value-at-risk: the days on which the loss exceeded the measure, the traffic-light zone of their number, and the
 * coverage and independence tests of {@link HypothesisTests}. An exception is a day whose profit and loss is below minus the value-at-risk.
 */
public final class Backtest {
    private Backtest() {
    }

    private static void level(double c) {
        if (!(c > 0 && c < 1)) {
            throw new MathException("the confidence level must lie in (0, 1): " + c);
        }
    }

    /** One 0 or 1 per day: 1 when {@code pnl[i] < -var[i]} (the loss is strictly larger than the forecast). The two series are aligned by day. */
    @MathFunction(family = "Backtest", since = "0.1.0", complexity = "O(n) time, O(n) memory", accuracy = "exact comparison; a NaN in either series is refused")
    public static double[] exceptions(Vec pnl, Vec var) {
        if (pnl.length() != var.length()) {
            throw new MathException("one value-at-risk per day is needed: " + var.length() + " forecasts, " + pnl.length() + " days");
        }
        double[] hits = new double[pnl.length()];
        for (int i = 0; i < hits.length; i++) {
            double p = pnl.get(i);
            double v = var.get(i);
            if (p != p || v != v) {
                throw new MathException("day " + i + " has a NaN: a backtest of data with a hole is refused");
            }
            hits[i] = p < -v ? 1 : 0;
        }
        return hits;
    }

    /**
     * The traffic-light zone of {@code exceptions} in {@code trials} days at confidence {@code c}: the cumulative binomial probability
     * {@code P(X <= exceptions)} for {@code X ~ Binomial(trials, 1 - c)} below 95 percent is green; from 95 percent to below 99.99 percent
     * (rounded to the four digits of the published table, so a value of at least 0.99985) is yellow; above is red. For 250 days at 99
     * percent this gives the published table: 0 to 4 green, 5 to 9 yellow, 10 or more red.
     */
    @MathFunction(family = "Backtest", since = "0.1.0", complexity = "O(sqrt(trials)) time (one binomial cdf), O(1) memory",
            accuracy = "exact zones for the published 250-day table (tested); cdf relative 1e-12")
    public static Zone trafficLight(int trials, int exceptions, double c) {
        level(c);
        if (trials < 1 || exceptions < 0 || exceptions > trials) {
            throw new MathException("need 0 <= exceptions <= trials, trials >= 1: " + exceptions + " of " + trials);
        }
        double cum = Distributions.binomial(trials, 1 - c).cdf(exceptions);
        if (cum < 0.95) {
            return Zone.GREEN;
        }
        return cum < 0.99985 ? Zone.YELLOW : Zone.RED;
    }

    /** A full backtest: the exceptions of {@code pnl} against {@code var}, their zone, and the Kupiec and Christoffersen tests at the level {@code c}. */
    @MathFunction(family = "Backtest", since = "0.1.0", complexity = "O(n) time, O(n) memory",
            accuracy = "statistics and p values as in HypothesisTests (1e-13 and 1e-12 relative)")
    public static BacktestResult run(Vec pnl, Vec var, double c) {
        level(c);
        double[] hits = exceptions(pnl, var);
        int n = hits.length;
        if (n < 1) {
            throw new MathException("a backtest needs at least one day");
        }
        int x = 0;
        for (double h : hits) {
            x += (int) h;
        }
        double p = 1 - c;
        Vec h = Vec.of(hits);
        boolean two = n >= 2;
        return new BacktestResult(n, x, n * p, trafficLight(n, x, c), HypothesisTests.kupiecProportionOfFailures(n, x, p),
                two ? HypothesisTests.christoffersenIndependence(h) : null, two ? HypothesisTests.christoffersenConditionalCoverage(h, p) : null);
    }
}
