/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.memory;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.PairwiseSum;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;

/**
 * Reductions over a {@link Span}, chunk border or not. The terms are cut into blocks of {@link PairwiseSum#BLOCK} from the first term of the
 * span, whatever the chunk lengths are, so each result equals the matching {@link Reduce} function applied to the same values in one array,
 * bit for bit. Heap use: one or two blocks of 128 values (a row for {@code gemvRows}); never a copy of the span.
 */
public final class SpanReduce {
    private static final int B = PairwiseSum.BLOCK;

    private SpanReduce() {
    }

    /** Sum of the values, in the order of {@link Reduce#sum}. */
    @MathFunction(family = "SpanReduce", since = "0.1.0", complexity = "O(n) time, O(log n) memory; reads each chunk once, in order",
            accuracy = "bit-identical to Reduce.sum of the same values in one array")
    public static double sum(Span x) {
        PairwiseSum acc = new PairwiseSum(1);
        double[] one = new double[1];
        double[] blk = new double[B];
        long n = x.length();
        for (long i = 0; i < n; i += B) {
            int m = (int) Math.min(B, n - i);
            x.read(i, blk, 0, m);
            double s = 0.0;
            for (int k = 0; k < m; k++) {
                s += blk[k];
            }
            one[0] = s;
            acc.addBlock(one);
        }
        acc.finish(one);
        return one[0];
    }

    /** Sum of the absolute values, in the order of {@link Reduce#asum}. */
    @MathFunction(family = "SpanReduce", since = "0.1.0", complexity = "O(n) time, O(log n) memory",
            accuracy = "bit-identical to Reduce.asum of the same values in one array")
    public static double asum(Span x) {
        PairwiseSum acc = new PairwiseSum(1);
        double[] one = new double[1];
        double[] blk = new double[B];
        long n = x.length();
        for (long i = 0; i < n; i += B) {
            int m = (int) Math.min(B, n - i);
            x.read(i, blk, 0, m);
            double s = 0.0;
            for (int k = 0; k < m; k++) {
                s += Math.abs(blk[k]);
            }
            one[0] = s;
            acc.addBlock(one);
        }
        acc.finish(one);
        return one[0];
    }

    /** Dot product of two spans of the same length, in the order of {@link Reduce#dot}; the chunks of the two need not line up. */
    @MathFunction(family = "SpanReduce", since = "0.1.0", complexity = "O(n) time, O(log n) memory",
            accuracy = "bit-identical to Reduce.dot of the same values in two arrays")
    public static double dot(Span x, Span y) {
        if (x.length() != y.length()) {
            throw new IllegalArgumentException("the spans differ in length: " + x.length() + " and " + y.length());
        }
        PairwiseSum acc = new PairwiseSum(1);
        double[] one = new double[1];
        double[] bx = new double[B];
        double[] by = new double[B];
        long n = x.length();
        for (long i = 0; i < n; i += B) {
            int m = (int) Math.min(B, n - i);
            x.read(i, bx, 0, m);
            y.read(i, by, 0, m);
            double s = 0.0;
            for (int k = 0; k < m; k++) {
                s += bx[k] * by[k];
            }
            one[0] = s;
            acc.addBlock(one);
        }
        acc.finish(one);
        return one[0];
    }

    /** Smallest value; NaN if any value is NaN. An empty span is an error. */
    @MathFunction(family = "SpanReduce", since = "0.1.0", complexity = "O(n) time, O(1) memory", accuracy = "exact")
    public static double min(Span x) {
        return extreme(x, true);
    }

    /** Largest value; NaN if any value is NaN. An empty span is an error. */
    @MathFunction(family = "SpanReduce", since = "0.1.0", complexity = "O(n) time, O(1) memory", accuracy = "exact")
    public static double max(Span x) {
        return extreme(x, false);
    }

    private static double extreme(Span x, boolean smallest) {
        long n = x.length();
        if (n == 0) {
            throw new MathException("the span is empty: there is no " + (smallest ? "minimum" : "maximum"));
        }
        double[] blk = new double[B];
        double best = Double.NaN;
        boolean first = true;
        for (long i = 0; i < n; i += B) {
            int m = (int) Math.min(B, n - i);
            x.read(i, blk, 0, m);
            for (int k = 0; k < m; k++) {
                double v = blk[k];
                if (Double.isNaN(v)) {
                    return Double.NaN;
                }
                if (first || (smallest ? v < best : v > best)) {
                    best = v;
                    first = false;
                }
            }
        }
        return best;
    }

    /**
     * {@code y := A x} where {@code A} is a row-major {@code rows x cols} matrix held in one span (a mapped P&amp;L store, one row per position);
     * each {@code y[i]} is the dot product of row {@code i} with {@code x}, bit-identical to {@link Reduce#dot}. The matrix is read once, row by
     * row, through one heap row of {@code cols} values.
     */
    @MathFunction(family = "SpanReduce", since = "0.1.0", complexity = "O(rows cols) time, O(cols) heap; the matrix is read once, in order",
            accuracy = "each element bit-identical to Reduce.dot of its row and x")
    public static void gemvRows(Span a, int rows, int cols, Vec x, MutableVec y) {
        if (a.length() != (long) rows * cols || x.length() != cols || y.length() != rows) {
            throw new IllegalArgumentException("gemvRows shapes: the span holds " + a.length() + " values for " + rows + " x " + cols
                    + ", x has " + x.length() + ", y has " + y.length());
        }
        double[] row = new double[cols];
        Vec rowView = Vec.of(row);
        for (int i = 0; i < rows; i++) {
            a.read((long) i * cols, row, 0, cols);
            y.set(i, Reduce.dot(rowView, x));
        }
    }
}
