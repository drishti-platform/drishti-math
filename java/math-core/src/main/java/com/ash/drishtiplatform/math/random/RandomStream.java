/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.random;

import com.ash.drishtiplatform.math.special.Special;

/**
 * A source of reproducible random numbers: 64 random bits at a time, and what is built from them. Every draw of a distribution in this
 * library takes exactly one uniform number from the stream and maps it through the quantile function (inverse transform), so a stream
 * and a low-discrepancy point set are interchangeable inputs, and the draws of two runs with the same seed are the same numbers.
 * A stream is not thread safe; give each thread its own (the counter-based {@link Philox4x32} makes the streams by number).
 */
public interface RandomStream {
    /** The next 64 random bits. */
    long nextLong();

    /** A uniform number in the open interval (0, 1): the top 53 bits plus one half, times 2^-53 (never 0 and never 1). */
    default double nextDouble() {
        return ((nextLong() >>> 11) + 0.5) * 0x1.0p-53;
    }

    /** A standard normal number: the normal quantile of one uniform number, so one draw uses one number of the stream. */
    default double nextGaussian() {
        return Special.normalQuantile(nextDouble());
    }

    /** Fills {@code out} with uniform numbers in (0, 1). */
    default void fillUniform(double[] out) {
        for (int i = 0; i < out.length; i++) {
            out[i] = nextDouble();
        }
    }

    /** Fills {@code out} with standard normal numbers. */
    default void fillGaussian(double[] out) {
        for (int i = 0; i < out.length; i++) {
            out[i] = nextGaussian();
        }
    }
}
