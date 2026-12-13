/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.sketch;

/**
 * One frequent item of a {@link SpaceSaving} sketch. The true count lies between {@code count - maxError} and {@code count}.
 *
 * @param item the item as its 64-bit pattern (use {@link #itemAsDouble()} for a double)
 * @param count the counted occurrences (an upper bound)
 * @param maxError the largest possible over-count
 */
public record HeavyHitter(long item, long count, long maxError) {
    /** The item read as a double (the inverse of {@code SpaceSaving.add(double)}). */
    public double itemAsDouble() {
        return Double.longBitsToDouble(item);
    }
}
