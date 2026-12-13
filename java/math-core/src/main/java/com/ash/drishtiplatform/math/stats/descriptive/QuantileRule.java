/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

/**
 * The nine sample quantile definitions of Hyndman and Fan (1996), numbered as in their paper and in R's {@code quantile(type = )}. With
 * {@code x(1) <= ... <= x(n)} the sorted values and {@code p} the probability, each rule picks a position {@code h} between 1 and n and
 * returns {@code x(floor h)} blended with {@code x(floor h + 1)}.
 */
public enum QuantileRule {
    /** Inverse of the empirical distribution function: {@code x(ceil(n p))}. The rule that gives the k-th worst scenario loss. */
    R1(0, 0, 1),
    /** As R1 but the average of the two neighbours where {@code n p} is an integer. */
    R2(0, 0, 2),
    /** Nearest even order statistic (SAS definition 2). */
    R3(0, 0, 3),
    /** Linear interpolation of the empirical distribution function: {@code h = n p}. */
    R4(0, 1, 0),
    /** Piecewise linear where the knots are the midpoints of the steps: {@code h = n p + 1/2}. */
    R5(0.5, 0.5, 0),
    /** {@code h = (n + 1) p} (Weibull; Excel's PERCENTILE.EXC). */
    R6(0, 0, 0),
    /** {@code h = (n - 1) p + 1} (the default of R, NumPy and Excel's PERCENTILE.INC). */
    R7(1, 1, 0),
    /** {@code h = (n + 1/3) p + 1/3}: median-unbiased for any distribution (recommended by Hyndman and Fan). */
    R8(1.0 / 3, 1.0 / 3, 0),
    /** {@code h = (n + 1/4) p + 3/8}: approximately unbiased for the normal distribution. */
    R9(3.0 / 8, 3.0 / 8, 0);

    final double a;
    final double b;
    final int discrete;

    QuantileRule(double a, double b, int discrete) {
        this.a = a;
        this.b = b;
        this.discrete = discrete;
    }
}
