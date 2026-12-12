/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

/**
 * Reductions with a defined order: sum, absolute sum, dot product, Euclidean norm, minimum, maximum and their positions. Every sum uses
 * {@link PairwiseSum}, so the same terms give the same bits on a heap array, a direct buffer, a mapped file or a strided view.
 *
 * <p>Heap use: a block of 128 values is read into a small scratch array when the view is not one contiguous heap run (1 KiB per operand);
 * nothing else is allocated beyond the stack of the pairwise sum (at most a few hundred bytes).
 */
public final class Reduce {
    private static final int B = PairwiseSum.BLOCK;

    private Reduce() {
    }

    /** A window of a view: the array and offset where the next block can be read from, with a scratch array for non-heap views. */
    private static final class Win {
        double[] a;
        int o;
        private double[] scratch;

        void load(Vec v, int from, int n) {
            if (v.isHeapContiguous()) {
                a = v.heapArray();
                o = v.heapOffset() + from;
            } else {
                if (scratch == null) {
                    scratch = new double[B];
                }
                v.read(from, scratch, 0, n);
                a = scratch;
                o = 0;
            }
        }
    }

    /** Sum of the elements; {@code 0.0} for an empty view; NaN if any element is NaN. */
    @MathFunction(family = "Reduce", since = "0.1.0", complexity = "O(n) time, O(log n) memory",
            accuracy = "absolute error <= (log2(n/128) + 127) eps sum |x|; compared with an exact BigDecimal sum in the tests")
    public static double sum(Vec x) {
        int n = x.length;
        PairwiseSum acc = new PairwiseSum(1);
        double[] one = new double[1];
        Win w = new Win();
        for (int i = 0; i < n; i += B) {
            int m = Math.min(B, n - i);
            w.load(x, i, m);
            double s = 0.0;
            for (int k = 0; k < m; k++) {
                s += w.a[w.o + k];
            }
            one[0] = s;
            acc.addBlock(one);
        }
        acc.finish(one);
        return one[0];
    }

    /** Sum of the absolute values. */
    @MathFunction(family = "Reduce", since = "0.1.0", complexity = "O(n) time, O(log n) memory",
            accuracy = "as sum; the terms are exact")
    public static double asum(Vec x) {
        int n = x.length;
        PairwiseSum acc = new PairwiseSum(1);
        double[] one = new double[1];
        Win w = new Win();
        for (int i = 0; i < n; i += B) {
            int m = Math.min(B, n - i);
            w.load(x, i, m);
            double s = 0.0;
            for (int k = 0; k < m; k++) {
                s += Math.abs(w.a[w.o + k]);
            }
            one[0] = s;
            acc.addBlock(one);
        }
        acc.finish(one);
        return one[0];
    }

    /** Dot product {@code sum x[i] * y[i]}; the products are rounded one by one (no fused multiply-add). */
    @MathFunction(family = "Reduce", since = "0.1.0", complexity = "O(n) time, O(log n) memory",
            accuracy = "relative error <= (log2(n/128) + 128) eps * sum |x y|; compared with an exact BigDecimal dot in the tests")
    public static double dot(Vec x, Vec y) {
        if (x.length != y.length) {
            throw new IllegalArgumentException("the vectors differ in length: " + x.length + " and " + y.length);
        }
        int n = x.length;
        PairwiseSum acc = new PairwiseSum(1);
        double[] one = new double[1];
        Win wx = new Win();
        Win wy = new Win();
        for (int i = 0; i < n; i += B) {
            int m = Math.min(B, n - i);
            wx.load(x, i, m);
            wy.load(y, i, m);
            double s = 0.0;
            for (int k = 0; k < m; k++) {
                s += wx.a[wx.o + k] * wy.a[wy.o + k];
            }
            one[0] = s;
            acc.addBlock(one);
        }
        acc.finish(one);
        return one[0];
    }

    /**
     * Euclidean norm, computed with a scale so that it does not overflow or underflow where the result is representable: NaN if any element
     * is NaN, positive infinity if any element is infinite (and none is NaN), {@code 0.0} for an empty or all-zero view.
     */
    @MathFunction(family = "Reduce", since = "0.1.0", complexity = "O(n) time (two passes), O(log n) memory",
            accuracy = "relative error about (log2(n/128) + 130) eps; no overflow for finite inputs with a representable norm")
    public static double norm2(Vec x) {
        int n = x.length;
        double scale = 0.0;
        Win w = new Win();
        for (int i = 0; i < n; i += B) {
            int m = Math.min(B, n - i);
            w.load(x, i, m);
            for (int k = 0; k < m; k++) {
                double a = Math.abs(w.a[w.o + k]);
                if (Double.isNaN(a)) {
                    return Double.NaN;
                }
                if (a > scale) {
                    scale = a;
                }
            }
        }
        if (scale == 0.0 || Double.isInfinite(scale)) {
            return scale;
        }
        PairwiseSum acc = new PairwiseSum(1);
        double[] one = new double[1];
        for (int i = 0; i < n; i += B) {
            int m = Math.min(B, n - i);
            w.load(x, i, m);
            double s = 0.0;
            for (int k = 0; k < m; k++) {
                double t = w.a[w.o + k] / scale;
                s += t * t;
            }
            one[0] = s;
            acc.addBlock(one);
        }
        acc.finish(one);
        return scale * Math.sqrt(one[0]);
    }

    /**
     * Index of the smallest element, the first one on a tie ({@code -0.0} and {@code 0.0} are tied); if any element is NaN, the index of
     * the first NaN. Empty views are an error.
     */
    @MathFunction(family = "Reduce", since = "0.1.0", complexity = "O(n) time, O(1) memory", accuracy = "exact")
    public static int argmin(Vec x) {
        return arg(x, true);
    }

    /** Index of the largest element, the first one on a tie; if any element is NaN, the index of the first NaN. */
    @MathFunction(family = "Reduce", since = "0.1.0", complexity = "O(n) time, O(1) memory", accuracy = "exact")
    public static int argmax(Vec x) {
        return arg(x, false);
    }

    /** Smallest element; NaN if any element is NaN. Empty views are an error. */
    @MathFunction(family = "Reduce", since = "0.1.0", complexity = "O(n) time, O(1) memory", accuracy = "exact")
    public static double min(Vec x) {
        return x.get(argmin(x));
    }

    /** Largest element; NaN if any element is NaN. Empty views are an error. */
    @MathFunction(family = "Reduce", since = "0.1.0", complexity = "O(n) time, O(1) memory", accuracy = "exact")
    public static double max(Vec x) {
        return x.get(argmax(x));
    }

    private static int arg(Vec x, boolean smallest) {
        int n = x.length;
        if (n == 0) {
            throw new MathException("the view is empty: there is no " + (smallest ? "minimum" : "maximum"));
        }
        double best = x.get(0);
        if (Double.isNaN(best)) {
            return 0;
        }
        int at = 0;
        for (int i = 1; i < n; i++) {
            double v = x.get(i);
            if (Double.isNaN(v)) {
                return i;
            }
            if (smallest ? v < best : v > best) {
                best = v;
                at = i;
            }
        }
        return at;
    }
}
