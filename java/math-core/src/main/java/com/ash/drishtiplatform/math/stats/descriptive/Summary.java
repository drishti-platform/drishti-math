/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

/**
 * Descriptive statistics of a set of numbers. The spread and shape figures are NaN when they are not defined (fewer than two values for the
 * variance, fewer than three for the sample skewness, fewer than four for the sample kurtosis, or zero variance for both shapes).
 *
 * @param count number of values
 * @param mean arithmetic mean (NaN for no values)
 * @param min smallest value (NaN for no values)
 * @param max largest value (NaN for no values)
 * @param sampleVariance variance with divisor {@code n - 1}
 * @param populationVariance variance with divisor {@code n}
 * @param sampleSkewness adjusted Fisher-Pearson skewness {@code G1}
 * @param sampleExcessKurtosis excess kurtosis {@code G2} (0 for a normal distribution)
 * @param populationSkewness moment skewness {@code g1}
 * @param populationExcessKurtosis moment excess kurtosis {@code g2}
 */
public record Summary(long count, double mean, double min, double max, double sampleVariance, double populationVariance,
        double sampleSkewness, double sampleExcessKurtosis, double populationSkewness, double populationExcessKurtosis) {
    /** Standard deviation with divisor {@code n - 1}. */
    public double sampleStdDev() {
        return Math.sqrt(sampleVariance);
    }

    /** Standard deviation with divisor {@code n}. */
    public double populationStdDev() {
        return Math.sqrt(populationVariance);
    }
}
