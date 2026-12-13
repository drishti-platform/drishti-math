/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.sketch;

import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;

/**
 * Distinct counting by HyperLogLog (Flajolet et al. 2007) with the bias-free estimator of Ertl (2017): no correction tables and no
 * small-range or large-range switch, accurate from one value to billions. A 64-bit hash (the finaliser of MurmurHash3) of each value picks
 * one of {@code m = 2^p} registers by its top {@code p} bits; the register keeps the largest position of the first 1 bit in the rest. The
 * standard error is {@code 1.04 / sqrt(m)}: 0.81% for {@code p = 14} (16 KiB). Two sketches of the same precision merge by the maximum of
 * their registers (exact for the union). Values are hashed by their 64-bit pattern ({@code -0.0} counts as {@code 0.0}, every NaN as one).
 */
public final class HyperLogLog {
    private final int p;
    private final byte[] reg;

    /** A sketch with {@code 2^precision} registers; precision from 4 to 18. */
    public HyperLogLog(int precision) {
        if (precision < 4 || precision > 18) {
            throw new IllegalArgumentException("precision must be 4..18: " + precision);
        }
        p = precision;
        reg = new byte[1 << p];
    }

    private static long hash(long x) {
        long h = x + 0x9E3779B97F4A7C15L;
        h ^= h >>> 33;
        h *= 0xff51afd7ed558ccdL;
        h ^= h >>> 33;
        h *= 0xc4ceb9fe1a85ec53L;
        h ^= h >>> 33;
        return h;
    }

    /** Adds a value by its 64-bit pattern. */
    public void add(long x) {
        long h = hash(x);
        int i = (int) (h >>> (64 - p));
        long w = (h << p) | (1L << (p - 1));
        byte r = (byte) (Long.numberOfLeadingZeros(w) + 1);
        if (r > reg[i]) {
            reg[i] = r;
        }
    }

    /** Adds a double (as its canonical bit pattern). */
    public void add(double x) {
        add(x == 0.0 ? 0L : x != x ? 0x7ff8000000000000L : Double.doubleToLongBits(x));
    }

    /** Adds every value of a chunk. */
    public void add(Vec chunk) {
        for (int i = 0; i < chunk.length(); i++) {
            add(chunk.get(i));
        }
    }

    /** Adds every value of a span. */
    public void add(Span values) {
        double[] blk = new double[1024];
        long len = values.length();
        for (long i = 0; i < len; i += blk.length) {
            int m = (int) Math.min(blk.length, len - i);
            values.read(i, blk, 0, m);
            for (int j = 0; j < m; j++) {
                add(blk[j]);
            }
        }
    }

    /** Merges a sketch of the same precision (the register-wise maximum); {@code other} is not changed. */
    public void merge(HyperLogLog other) {
        if (other.p != p) {
            throw new IllegalArgumentException("the sketches differ in precision: " + p + " and " + other.p);
        }
        for (int i = 0; i < reg.length; i++) {
            if (other.reg[i] > reg[i]) {
                reg[i] = other.reg[i];
            }
        }
    }

    /** The estimated number of distinct values. */
    public double estimate() {
        int q = 64 - p;
        int m = reg.length;
        int[] c = new int[q + 2];
        for (byte r : reg) {
            c[r]++;
        }
        double z = m * tau(1.0 - (double) c[q + 1] / m);
        for (int k = q; k >= 1; k--) {
            z = 0.5 * (z + c[k]);
        }
        z += m * sigma((double) c[0] / m);
        return m / (2 * Math.log(2)) * m / z;
    }

    private static double sigma(double x) {
        if (x == 1.0) {
            return Double.POSITIVE_INFINITY;
        }
        double y = 1;
        double z = x;
        double prev;
        do {
            x *= x;
            prev = z;
            z += x * y;
            y += y;
        } while (z != prev);
        return z;
    }

    private static double tau(double x) {
        if (x == 0.0 || x == 1.0) {
            return 0.0;
        }
        double y = 1.0;
        double z = 1 - x;
        double prev;
        do {
            x = Math.sqrt(x);
            prev = z;
            y *= 0.5;
            z -= (1 - x) * (1 - x) * y;
        } while (z != prev);
        return z / 3;
    }

    /** The relative standard error of the estimate, {@code 1.04 / sqrt(2^precision)}. */
    public double standardError() {
        return 1.04 / Math.sqrt(reg.length);
    }

    /** The precision {@code p}. */
    public int precision() {
        return p;
    }
}
