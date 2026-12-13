/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Sorting;
import com.ash.drishtiplatform.math.core.TotalOrder;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import java.util.Arrays;

/**
 * Exact sample quantiles under the nine named rules ({@link QuantileRule}), of a vector (select, no full sort) or of a span of any length
 * (histogram select over the keys of the IEEE total order: a few passes over the data, 32 KiB of heap, nothing copied). A NaN among the
 * values is refused in words, because a quantile of data with a hole has no meaning. The rule is an option, never a second function.
 */
public final class Quantiles {
    private static final double FUZZ = 4 * Math.ulp(1.0);
    private static final int BUCKET_BITS = 12;

    private Quantiles() {
    }

    /** Position of a quantile: the order statistics {@code j} and {@code j + 1} (1-based, clamped to 1..n) and the weight {@code h} of the second. */
    private record Plan(long j, double h) {
    }

    private static Plan plan(long n, double p, QuantileRule rule) {
        if (n < 1) {
            throw new MathException("a quantile needs at least one value");
        }
        if (!(p >= 0.0 && p <= 1.0)) {
            throw new MathException("the probability must lie in [0, 1]: " + p);
        }
        if (rule.discrete != 0) {
            double nppm = rule == QuantileRule.R3 ? n * p - 0.5 : n * p;
            double j = Math.floor(nppm + FUZZ);
            double h;
            switch (rule.discrete) {
                case 1 -> h = nppm > j ? 1 : 0;
                case 2 -> h = ((nppm > j ? 1 : 0) + 1) / 2.0;
                default -> h = (nppm != j || (((long) j) & 1L) == 1L) ? 1 : 0;
            }
            return new Plan((long) j, h);
        }
        double nppm = rule.a + p * (n + 1 - rule.a - rule.b);
        double j = Math.floor(nppm + FUZZ);
        double h = nppm - j;
        if (Math.abs(h) < FUZZ) {
            h = 0;
        }
        return new Plan((long) j, h);
    }

    private static double blend(Plan pl, long n, java.util.function.LongToDoubleFunction order) {
        long lo = Math.min(Math.max(pl.j, 1), n);
        long hi = Math.min(Math.max(pl.j + 1, 1), n);
        if (pl.h == 0 || lo == hi) {
            return order.applyAsDouble(lo);
        }
        if (pl.h == 1) {
            return order.applyAsDouble(hi);
        }
        double a = order.applyAsDouble(lo);
        double b = order.applyAsDouble(hi);
        return a == b ? a : (1 - pl.h) * a + pl.h * b;
    }

    private static void refuseNaN(Vec x) {
        double[] blk = new double[Math.min(1024, Math.max(1, x.length()))];
        for (int i = 0; i < x.length(); i += blk.length) {
            int m = Math.min(blk.length, x.length() - i);
            x.read(i, blk, 0, m);
            for (int k = 0; k < m; k++) {
                if (blk[k] != blk[k]) {
                    throw new MathException("the values contain NaN: a quantile of data with a hole is refused");
                }
            }
        }
    }

    /** The quantile of {@code p} (0..1) of the values under the rule. */
    @MathFunction(family = "Quantiles", since = "0.1.0", complexity = "O(n) expected time (two selects), O(n) memory (8 bytes per value)",
            accuracy = "exact order statistics; the interpolation is one multiply-add pair; compared with Apache Commons Math 3.6.1 Percentile R_1..R_9 to 1e-12")
    public static double quantile(Vec x, double p, QuantileRule rule) {
        int n = x.length();
        Plan pl = plan(n, p, rule);
        refuseNaN(x);
        return blend(pl, n, k -> Sorting.select(x, (int) (k - 1)));
    }

    /** Several quantiles of the same values, from one sort. */
    @MathFunction(family = "Quantiles", since = "0.1.0", complexity = "O(n log n + m) time for m probabilities, O(n) memory",
            accuracy = "identical to quantile for each probability")
    public static double[] quantiles(Vec x, double[] p, QuantileRule rule) {
        refuseNaN(x);
        double[] s = Sorting.sorted(x);
        double[] out = new double[p.length];
        for (int i = 0; i < p.length; i++) {
            out[i] = blend(plan(s.length, p[i], rule), s.length, k -> s[(int) (k - 1)]);
        }
        return out;
    }

    /** The quantile of values already sorted ascending, without copying them: O(1) per call. The order is trusted, not checked. */
    @MathFunction(family = "Quantiles", since = "0.1.0", complexity = "O(1) time, O(1) memory", accuracy = "identical to quantile")
    public static double quantileSorted(Vec sorted, double p, QuantileRule rule) {
        int n = sorted.length();
        return blend(plan(n, p, rule), n, k -> sorted.get((int) (k - 1)));
    }

    /** The median: the quantile of 0.5 under R7 (the mean of the two middle values for an even count). */
    @MathFunction(family = "Quantiles", since = "0.1.0", complexity = "O(n) expected time, O(n) memory", accuracy = "exact")
    public static double median(Vec x) {
        return quantile(x, 0.5, QuantileRule.R7);
    }

    /**
     * The quantile of the values of a span, exact, with bounded heap: the k-th smallest value is found by up to six passes that each
     * narrow the range of order-preserving keys by a factor of 4096 (a histogram select). The span may be far larger than the heap.
     */
    @MathFunction(family = "Quantiles", since = "0.1.0", complexity = "O(n * passes) time, passes <= 6 (about 2 for typical data), O(1) memory (32 KiB histogram)",
            accuracy = "exact: bit-identical to quantile of the same values in one vector")
    public static double quantileOfSpan(Span x, double p, QuantileRule rule) {
        long n = x.length();
        Plan pl = plan(n, p, rule);
        long[] range = keyRange(x);
        return blend(pl, n, k -> selectKey(x, k - 1, range[0], range[1]));
    }

    private static long[] keyRange(Span x) {
        long lo = Long.MAX_VALUE;
        long hi = Long.MIN_VALUE;
        double[] blk = new double[1024];
        long n = x.length();
        for (long i = 0; i < n; i += blk.length) {
            int m = (int) Math.min(blk.length, n - i);
            x.read(i, blk, 0, m);
            for (int k = 0; k < m; k++) {
                if (blk[k] != blk[k]) {
                    throw new MathException("the values contain NaN: a quantile of data with a hole is refused");
                }
                long key = TotalOrder.key(blk[k]);
                lo = Math.min(lo, key);
                hi = Math.max(hi, key);
            }
        }
        return new long[] {lo, hi};
    }

    private static double selectKey(Span x, long rank, long lo, long hi) {
        long[] count = new long[1 << BUCKET_BITS];
        double[] blk = new double[1024];
        long n = x.length();
        while (lo != hi) {
            long width = hi - lo; // as an unsigned number
            int bits = 64 - Long.numberOfLeadingZeros(width);
            int shift = Math.max(0, bits - BUCKET_BITS);
            Arrays.fill(count, 0);
            for (long i = 0; i < n; i += blk.length) {
                int m = (int) Math.min(blk.length, n - i);
                x.read(i, blk, 0, m);
                for (int k = 0; k < m; k++) {
                    long key = TotalOrder.key(blk[k]);
                    if (key >= lo && key <= hi) {
                        count[(int) ((key - lo) >>> shift)]++;
                    }
                }
            }
            int b = 0;
            while (rank >= count[b]) {
                rank -= count[b];
                b++;
            }
            long nlo = lo + ((long) b << shift);
            long nhi = shift == 0 ? nlo : nlo + (1L << shift) - 1;
            if (nhi < nlo) {
                nhi = hi; // the bucket reaches past the largest long
            }
            lo = nlo;
            hi = Math.min(hi, nhi);
        }
        return TotalOrder.value(lo);
    }
}
