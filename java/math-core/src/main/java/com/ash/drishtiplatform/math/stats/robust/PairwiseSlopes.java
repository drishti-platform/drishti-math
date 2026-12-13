/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.robust;

import com.ash.drishtiplatform.math.core.MathException;
import java.util.Arrays;

/**
 * Package-private: the exact k-th smallest of the slopes {@code (y_j - y_i) / (x_j - x_i)} over all pairs {@code i < j} with {@code x_i != x_j},
 * without storing them. Each round histograms the slopes of the current range in 65536 bins (one pass over the pairs), picks the bin that
 * holds the wanted rank and either sorts what is in that bin (when at most 2^20 values) or narrows the range to it and goes again.
 */
final class PairwiseSlopes {
    private static final int BINS = 1 << 16;
    private static final int KEEP_DEFAULT = 1 << 20;

    private final double[] x;
    private final double[] y;
    private final int keep;

    PairwiseSlopes(double[] x, double[] y) {
        this(x, y, KEEP_DEFAULT);
    }

    /** @param keep the most values sorted in memory at once (small values force the narrowing rounds, for tests) */
    PairwiseSlopes(double[] x, double[] y, int keep) {
        this.x = x;
        this.y = y;
        this.keep = keep;
    }

    /** Number of pairs with different x. */
    long count() {
        long c = 0;
        for (int i = 0; i < x.length; i++) {
            for (int j = i + 1; j < x.length; j++) {
                if (x[i] != x[j]) {
                    c++;
                }
            }
        }
        return c;
    }

    private double slope(int i, int j) {
        double s = (y[j] - y[i]) / (x[j] - x[i]);
        if (!Double.isFinite(s)) {
            throw new MathException("the slope between rows " + i + " and " + j + " is not finite (x values too close, or an infinite value)");
        }
        return s;
    }

    /** The k-th smallest slope, k from 0. */
    double kth(long k) {
        double lo = Double.POSITIVE_INFINITY;
        double hi = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < x.length; i++) {
            for (int j = i + 1; j < x.length; j++) {
                if (x[i] != x[j]) {
                    double s = slope(i, j);
                    lo = Math.min(lo, s);
                    hi = Math.max(hi, s);
                }
            }
        }
        long below = 0;
        for (int round = 0; round < 64; round++) {
            if (lo == hi) {
                return lo;
            }
            double scale = BINS / (hi - lo);
            long[] cnt = new long[BINS];
            for (int i = 0; i < x.length; i++) {
                for (int j = i + 1; j < x.length; j++) {
                    if (x[i] != x[j]) {
                        double s = slope(i, j);
                        if (s >= lo && s <= hi) {
                            cnt[bin(s, lo, scale)]++;
                        }
                    }
                }
            }
            long run = below;
            int b = 0;
            while (b < BINS - 1 && run + cnt[b] <= k) {
                run += cnt[b++];
            }
            if (cnt[b] <= keep) {
                double[] buf = new double[(int) cnt[b]];
                int m = 0;
                for (int i = 0; i < x.length; i++) {
                    for (int j = i + 1; j < x.length; j++) {
                        if (x[i] != x[j]) {
                            double s = slope(i, j);
                            if (s >= lo && s <= hi && bin(s, lo, scale) == b) {
                                buf[m++] = s;
                            }
                        }
                    }
                }
                Arrays.sort(buf);
                return buf[(int) (k - run)];
            }
            double nlo = Double.POSITIVE_INFINITY;
            double nhi = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < x.length; i++) {
                for (int j = i + 1; j < x.length; j++) {
                    if (x[i] != x[j]) {
                        double s = slope(i, j);
                        if (s >= lo && s <= hi && bin(s, lo, scale) == b) {
                            nlo = Math.min(nlo, s);
                            nhi = Math.max(nhi, s);
                        }
                    }
                }
            }
            below = run;
            lo = nlo;
            hi = nhi;
        }
        throw new MathException("the slope selection did not narrow down");
    }

    private static int bin(double s, double lo, double scale) {
        return Math.min(BINS - 1, (int) ((s - lo) * scale));
    }
}
