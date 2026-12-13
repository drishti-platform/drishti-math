/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.random;

/** SplitMix64 (Steele, Lea and Flood 2014; Vigna's constants): one 64-bit state, a fast and well mixed generator, used to seed the others. */
public final class SplitMix64 implements RandomStream {
    private long state;

    /** Starts at {@code seed}; every seed, 0 included, gives a good stream. */
    public SplitMix64(long seed) {
        this.state = seed;
    }

    /** The mixing function applied to a value; the same function turns a counter into random-looking bits. */
    public static long mix(long z) {
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }

    @Override
    public long nextLong() {
        state += 0x9E3779B97F4A7C15L;
        return mix(state);
    }
}
