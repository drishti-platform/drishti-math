/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.random;

/**
 * xoshiro256++ (Blackman and Vigna 2018): four 64-bit words of state, period 2^256 - 1, passes the usual statistical batteries, one
 * rotation, three xors and two additions per number. {@link #jump} moves 2^128 numbers ahead and {@link #longJump} 2^192, so one seed makes
 * 2^128 non-overlapping streams of length 2^128 ({@link #nextStream}). The state is seeded from a SplitMix64 sequence, never all zero.
 */
public final class Xoshiro256PlusPlus implements RandomStream {
    private static final long[] JUMP = {0x180ec6d33cfd0abaL, 0xd5a61266f0c9392cL, 0xa9582618e03fc9aaL, 0x39abdc4529b1661cL};
    private static final long[] LONG_JUMP = {0x76e15d3efefdcbbfL, 0xc5004e441c522fb3L, 0x77710069854ee241L, 0x39109bb02acbe635L};

    private long s0;
    private long s1;
    private long s2;
    private long s3;

    /** Seeds the four words from SplitMix64 started at {@code seed}. */
    public Xoshiro256PlusPlus(long seed) {
        SplitMix64 sm = new SplitMix64(seed);
        s0 = sm.nextLong();
        s1 = sm.nextLong();
        s2 = sm.nextLong();
        s3 = sm.nextLong();
    }

    /** Takes the four state words as given (they must not all be zero). */
    public Xoshiro256PlusPlus(long s0, long s1, long s2, long s3) {
        if ((s0 | s1 | s2 | s3) == 0) {
            throw new IllegalArgumentException("the state of xoshiro256++ must not be all zero");
        }
        this.s0 = s0;
        this.s1 = s1;
        this.s2 = s2;
        this.s3 = s3;
    }

    @Override
    public long nextLong() {
        long result = Long.rotateLeft(s0 + s3, 23) + s0;
        long t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = Long.rotateLeft(s3, 45);
        return result;
    }

    private void jumpBy(long[] poly) {
        long a0 = 0;
        long a1 = 0;
        long a2 = 0;
        long a3 = 0;
        for (long word : poly) {
            for (int b = 0; b < 64; b++) {
                if ((word & (1L << b)) != 0) {
                    a0 ^= s0;
                    a1 ^= s1;
                    a2 ^= s2;
                    a3 ^= s3;
                }
                nextLong();
            }
        }
        s0 = a0;
        s1 = a1;
        s2 = a2;
        s3 = a3;
    }

    /** Advances by 2^128 numbers. */
    public void jump() {
        jumpBy(JUMP);
    }

    /** Advances by 2^192 numbers. */
    public void longJump() {
        jumpBy(LONG_JUMP);
    }

    /** A copy of the generator at its present position, and this generator moved 2^128 numbers ahead: the two never overlap. */
    public Xoshiro256PlusPlus nextStream() {
        Xoshiro256PlusPlus copy = new Xoshiro256PlusPlus(s0, s1, s2, s3);
        jump();
        return copy;
    }
}
