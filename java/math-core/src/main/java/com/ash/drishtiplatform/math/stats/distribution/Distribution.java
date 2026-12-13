/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.distribution;

import com.ash.drishtiplatform.math.random.RandomStream;

/**
 * A probability distribution of one variable: density (or mass), cumulative and survival functions, quantile function, moments, and draws.
 * Instances are immutable and thread safe; make them with {@link Distributions}. A draw takes one uniform number from the stream and maps
 * it through {@link #quantile}, the same way for every distribution, so that a pseudo-random stream and a quasi-random point (see
 * {@link com.ash.drishtiplatform.math.random.Sobol}) are interchangeable and a seed gives the same numbers on every run.
 */
public interface Distribution {
    /** The name of the family with its parameters, for messages. */
    String name();

    /** True for a distribution on the integers (binomial, Poisson): {@link #pdf} is then the probability mass function. */
    boolean isDiscrete();

    /** The density (the mass at an integer for a discrete distribution, 0 elsewhere). */
    double pdf(double x);

    /** The natural logarithm of {@link #pdf}. */
    default double logPdf(double x) {
        return Math.log(pdf(x));
    }

    /** P(X &lt;= x). */
    double cdf(double x);

    /** P(X &gt; x), accurate when it is small. */
    default double survival(double x) {
        return 1 - cdf(x);
    }

    /** The smallest x with cdf(x) &gt;= p, for p in [0, 1] (for a discrete distribution the smallest integer); NaN outside. */
    double quantile(double p);

    /** The mean, NaN when it does not exist and infinity when it diverges. */
    double mean();

    /** The variance, NaN when it does not exist and infinity when it diverges. */
    double variance();

    /** One draw: the quantile of the next uniform number of {@code stream}. */
    default double sample(RandomStream stream) {
        return quantile(stream.nextDouble());
    }

    /** Fills {@code out} with draws. */
    default void sample(RandomStream stream, double[] out) {
        for (int i = 0; i < out.length; i++) {
            out[i] = quantile(stream.nextDouble());
        }
    }

    /** The quantile of a given uniform number in (0, 1): what {@link #sample} does, for a caller that supplies the point (quasi-random numbers). */
    default double fromUniform(double u) {
        return quantile(u);
    }
}
