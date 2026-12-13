/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.test;

/**
 * The outcome of a hypothesis test.
 *
 * @param name the test, in words
 * @param statistic the value of the test statistic
 * @param pValue the probability, under the null hypothesis, of a statistic at least as extreme as the one observed
 * @param degreesOfFreedom the degrees of freedom of the reference distribution (NaN when it has none, as the Kolmogorov distribution)
 */
public record TestResult(String name, double statistic, double pValue, double degreesOfFreedom) {
    /** True when the null hypothesis is rejected at the given significance level (for example 0.05). */
    public boolean rejects(double significance) {
        return pValue < significance;
    }
}
