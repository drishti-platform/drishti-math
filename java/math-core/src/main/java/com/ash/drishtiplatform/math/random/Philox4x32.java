/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.random;

import com.ash.drishtiplatform.math.core.MathFunction;

/**
 * Philox4x32-10, the counter-based generator of Salmon, Moraes, Dror and Shaw (SC 2011, the "Random123" family): a block of four 32-bit
 * words is a pure function of a 128-bit counter and a 64-bit key, computed by ten rounds of two 32 by 32 bit multiplications. Here the key
 * is the seed, the high 64 bits of the counter are the stream number and the low 64 bits count the blocks drawn so far. Consequences:
 * a stream is addressed by number ({@link #stream}), any position is reached in constant time ({@link #seek}), and streams of different
 * numbers never overlap (2^64 streams of 2^64 blocks each), so a parallel run needs no coordination and gives the same numbers on any
 * number of threads. The output equals the published known-answer vectors (the tests check three of them).
 */
public final class Philox4x32 implements RandomStream {
    private static final int M0 = 0xD2511F53;
    private static final int M1 = 0xCD9E8D57;
    private static final int W0 = 0x9E3779B9;
    private static final int W1 = 0xBB67AE85;

    private final int key0;
    private final int key1;
    private final long streamId;
    private long block; // the counter of the next block to compute
    private final int[] buf = new int[4];
    private int next = 4; // words of buf already used (4 = none left)

    /** Stream number 0 of {@code seed}. */
    public Philox4x32(long seed) {
        this(seed, 0L);
    }

    /** Stream number {@code streamId} of {@code seed}, at its start. */
    public Philox4x32(long seed, long streamId) {
        this.key0 = (int) seed;
        this.key1 = (int) (seed >>> 32);
        this.streamId = streamId;
    }

    /** One block: ten rounds on the counter {@code ctr} (four words) with the key {@code key} (two words); the result is written to {@code out}. */
    @MathFunction(family = "Philox4x32", since = "0.1.0", complexity = "O(1) time and memory",
            accuracy = "exact: equals the published Random123 known-answer vectors")
    public static void block(int[] ctr, int[] key, int[] out) {
        int c0 = ctr[0];
        int c1 = ctr[1];
        int c2 = ctr[2];
        int c3 = ctr[3];
        int k0 = key[0];
        int k1 = key[1];
        for (int r = 0; r < 10; r++) {
            long p0 = (M0 & 0xFFFFFFFFL) * (c0 & 0xFFFFFFFFL);
            long p1 = (M1 & 0xFFFFFFFFL) * (c2 & 0xFFFFFFFFL);
            int n0 = (int) (p1 >>> 32) ^ c1 ^ k0;
            int n1 = (int) p1;
            int n2 = (int) (p0 >>> 32) ^ c3 ^ k1;
            int n3 = (int) p0;
            c0 = n0;
            c1 = n1;
            c2 = n2;
            c3 = n3;
            k0 += W0;
            k1 += W1;
        }
        out[0] = c0;
        out[1] = c1;
        out[2] = c2;
        out[3] = c3;
    }

    private void refill() {
        int[] ctr = {(int) block, (int) (block >>> 32), (int) streamId, (int) (streamId >>> 32)};
        block(ctr, new int[] {key0, key1}, buf);
        block++;
        next = 0;
    }

    /** The next 32 random bits. */
    public int nextInt() {
        if (next == 4) {
            refill();
        }
        return buf[next++];
    }

    @Override
    public long nextLong() {
        long hi = nextInt() & 0xFFFFFFFFL;
        long lo = nextInt() & 0xFFFFFFFFL;
        return (hi << 32) | lo;
    }

    /** The same seed, another stream number, at its start: the way to give each thread or each scenario block its own numbers. */
    public Philox4x32 stream(long id) {
        return new Philox4x32((key0 & 0xFFFFFFFFL) | ((long) key1 << 32), id);
    }

    /** Moves to the {@code n}-th 64-bit number of the stream (0 is the first), in constant time. */
    public void seek(long n) {
        block = n >>> 1;
        next = 4;
        if ((n & 1L) == 1L) {
            nextInt();
            nextInt();
        }
    }
}
