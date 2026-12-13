/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

import com.ash.drishtiplatform.math.core.PairwiseSum;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;

/**
 * Streaming count, mean, central moments to the fourth order, minimum and maximum, mergeable. The values are cut into blocks of
 * {@link PairwiseSum#BLOCK} from the first value; each block is summarised by two passes and the blocks are combined with the exact
 * pairwise update formulas of Pebay (2008), so the result does not depend on the chunk lengths. A NaN value makes every figure NaN.
 *
 * <p>Heap: one block of 128 values plus a few numbers, whatever the number of values.
 */
public final class MomentsAccumulator implements Accumulator<MomentsAccumulator, Summary> {
    private static final int B = PairwiseSum.BLOCK;

    private long n;
    private double shift; // the first value: moments are kept about it, so a large mean does not cost digits
    private double mean; // the mean minus shift
    private double m2;
    private double m3;
    private double m4;
    private double min = Double.NaN;
    private double max = Double.NaN;
    private boolean nan;
    private final double[] pending = new double[B];
    private int np;

    /** An empty accumulator. */
    public MomentsAccumulator() {
    }

    /** Adds one value. */
    public void add(double x) {
        pending[np++] = x;
        if (np == B) {
            flush();
        }
    }

    @Override
    public void add(Vec chunk) {
        double[] tmp = new double[Math.min(B, Math.max(1, chunk.length()))];
        for (int i = 0; i < chunk.length(); i += tmp.length) {
            int m = Math.min(tmp.length, chunk.length() - i);
            chunk.read(i, tmp, 0, m);
            for (int k = 0; k < m; k++) {
                add(tmp[k]);
            }
        }
    }

    @Override
    public void add(Span values) {
        double[] tmp = new double[B];
        long len = values.length();
        for (long i = 0; i < len; i += B) {
            int m = (int) Math.min(B, len - i);
            values.read(i, tmp, 0, m);
            for (int k = 0; k < m; k++) {
                add(tmp[k]);
            }
        }
    }

    private void flush() {
        if (np == 0) {
            return;
        }
        int m = np;
        np = 0;
        if (n == 0) {
            shift = Double.isFinite(pending[0]) ? pending[0] : 0.0;
        }
        double s = 0.0;
        double lo = pending[0];
        double hi = pending[0];
        for (int i = 0; i < m; i++) {
            double v = pending[i];
            s += v - shift;
            if (v != v) {
                nan = true;
            }
            lo = Math.min(lo, v);
            hi = Math.max(hi, v);
        }
        double bm = s / m;
        double b2 = 0.0;
        double b3 = 0.0;
        double b4 = 0.0;
        for (int i = 0; i < m; i++) {
            double d = pending[i] - shift - bm;
            double d2 = d * d;
            b2 += d2;
            b3 += d2 * d;
            b4 += d2 * d2;
        }
        combine(m, bm, b2, b3, b4, lo, hi);
    }

    private void combine(long nb, double meanB, double m2B, double m3B, double m4B, double lo, double hi) {
        if (n == 0) {
            n = nb;
            mean = meanB;
            m2 = m2B;
            m3 = m3B;
            m4 = m4B;
            min = lo;
            max = hi;
            return;
        }
        double na = n;
        double nbd = nb;
        double nn = na + nbd;
        double d = meanB - mean;
        double d2 = d * d;
        double nm4 = m4 + m4B + d2 * d2 * na * nbd * (na * na - na * nbd + nbd * nbd) / (nn * nn * nn)
                + 6.0 * d2 * (na * na * m2B + nbd * nbd * m2) / (nn * nn) + 4.0 * d * (na * m3B - nbd * m3) / nn;
        double nm3 = m3 + m3B + d2 * d * na * nbd * (na - nbd) / (nn * nn) + 3.0 * d * (na * m2B - nbd * m2) / nn;
        double nm2 = m2 + m2B + d2 * na * nbd / nn;
        mean = mean + d * nbd / nn;
        m2 = nm2;
        m3 = nm3;
        m4 = nm4;
        n += nb;
        min = Math.min(min, lo);
        max = Math.max(max, hi);
    }

    @Override
    public void merge(MomentsAccumulator other) {
        if (other == this) {
            throw new IllegalArgumentException("an accumulator cannot be merged into itself");
        }
        flush();
        MomentsAccumulator o = other.copy();
        o.flush();
        nan |= o.nan;
        if (o.n > 0) {
            if (n == 0) {
                shift = o.shift;
            }
            combine(o.n, o.mean + (o.shift - shift), o.m2, o.m3, o.m4, o.min, o.max);
        }
    }

    private MomentsAccumulator copy() {
        MomentsAccumulator c = new MomentsAccumulator();
        c.n = n;
        c.shift = shift;
        c.mean = mean;
        c.m2 = m2;
        c.m3 = m3;
        c.m4 = m4;
        c.min = min;
        c.max = max;
        c.nan = nan;
        System.arraycopy(pending, 0, c.pending, 0, np);
        c.np = np;
        return c;
    }

    @Override
    public Summary result() {
        MomentsAccumulator c = copy();
        c.flush();
        long cnt = c.n;
        if (cnt == 0) {
            return new Summary(0, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN);
        }
        if (c.nan) {
            double q = Double.NaN;
            return new Summary(cnt, q, q, q, q, q, q, q, q, q);
        }
        double nd = cnt;
        double popVar = c.m2 / nd;
        double sampVar = cnt > 1 ? c.m2 / (nd - 1) : Double.NaN;
        double g1 = Double.NaN;
        double g2 = Double.NaN;
        if (c.m2 > 0 && cnt > 1) {
            g1 = Math.sqrt(nd) * c.m3 / Math.pow(c.m2, 1.5);
            g2 = nd * c.m4 / (c.m2 * c.m2) - 3.0;
        }
        double sg1 = cnt > 2 ? g1 * Math.sqrt(nd * (nd - 1)) / (nd - 2) : Double.NaN;
        double sg2 = cnt > 3 ? (nd - 1) / ((nd - 2) * (nd - 3)) * ((nd + 1) * g2 + 6.0) : Double.NaN;
        return new Summary(cnt, c.mean + c.shift, c.min, c.max, sampVar, popVar, sg1, sg2, g1, g2);
    }
}
