/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

/**
 * The IEEE total order as signed-long keys: comparing the keys as signed longs equals comparing the values with
 * {@code -infinity < ... < -0.0 < +0.0 < ... < +infinity < NaN} (every NaN is one value). Used by {@link Sorting} and by the chunked select
 * of the statistics package.
 */
public final class TotalOrder {
    private static final long CANONICAL_NAN = 0x7ff8000000000000L;

    private TotalOrder() {
    }

    /** The key of a value. */
    public static long key(double v) {
        long b = Double.isNaN(v) ? CANONICAL_NAN : Double.doubleToRawLongBits(v);
        return b ^ ((b >> 63) & Long.MAX_VALUE);
    }

    /** The value of a key (the inverse of {@link #key}). */
    public static double value(long k) {
        return Double.longBitsToDouble(k ^ ((k >> 63) & Long.MAX_VALUE));
    }
}
