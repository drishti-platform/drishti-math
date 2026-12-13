/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.interp;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;

/**
 * An interpolated curve through supplied nodes, built by {@link Interpolate#curve}. Each segment between two nodes is the polynomial
 * {@code a + b t + c t^2 + d t^3} in {@code t = x - x_i} (for {@link InterpolationKind#LOG_LINEAR} the exponential of a line). Immutable
 * and safe to share between threads; evaluation costs one binary search plus a Horner step.
 */
public final class Curve {
    private final double[] xs;
    private final double[] a;
    private final double[] b;
    private final double[] c;
    private final double[] d;
    private final boolean logarithmic;
    private final Extrapolation extrapolation;
    private final double[] ys;
    private final InterpolationKind kind;

    Curve(double[] xs, double[] ys, double[] a, double[] b, double[] c, double[] d, InterpolationKind kind, Extrapolation extrapolation) {
        this.xs = xs;
        this.ys = ys;
        this.a = a;
        this.b = b;
        this.c = c;
        this.d = d;
        this.kind = kind;
        this.logarithmic = kind == InterpolationKind.LOG_LINEAR;
        this.extrapolation = extrapolation;
    }

    /** The number of nodes. */
    public int nodes() {
        return xs.length;
    }

    /** The kind this curve interpolates with. */
    public InterpolationKind kind() {
        return kind;
    }

    /** The first node. */
    public double first() {
        return xs[0];
    }

    /** The last node. */
    public double last() {
        return xs[xs.length - 1];
    }

    private int segment(double x) {
        int lo = 0;
        int hi = xs.length - 2;
        while (lo < hi) {
            int mid = (lo + hi + 1) >>> 1;
            if (xs[mid] <= x) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return lo;
    }

    private void check(double x) {
        if (Double.isNaN(x)) {
            throw new IllegalArgumentException("the argument is NaN");
        }
        if (extrapolation == Extrapolation.ERROR && (x < xs[0] || x > xs[xs.length - 1])) {
            throw new MathException("x = " + x + " is outside the nodes [" + xs[0] + ", " + xs[xs.length - 1] + "] and extrapolation is not allowed");
        }
    }

    /** The interpolated value at {@code x}. */
    public double value(double x) {
        check(x);
        int n = xs.length;
        if (x < xs[0] || x > xs[n - 1]) {
            boolean left = x < xs[0];
            double edge = left ? xs[0] : xs[n - 1];
            double y = left ? ys[0] : ys[n - 1];
            if (extrapolation == Extrapolation.FLAT) {
                return y;
            }
            if (logarithmic) {
                int s = left ? 0 : n - 2;
                return Math.exp(a[s] + b[s] * (x - xs[s]));
            }
            return y + edgeSlope(left) * (x - edge);
        }
        int i = segment(x);
        double t = x - xs[i];
        double v = a[i] + t * (b[i] + t * (c[i] + t * d[i]));
        return logarithmic ? Math.exp(v) : v;
    }

    /** The slope {@code dy/dx} at {@code x} (one-sided at a node: the segment on its right; zero in a flat extrapolation). */
    public double slope(double x) {
        check(x);
        int n = xs.length;
        if (x < xs[0] || x > xs[n - 1]) {
            if (extrapolation == Extrapolation.FLAT) {
                return 0;
            }
            if (logarithmic) {
                int s = x < xs[0] ? 0 : n - 2;
                return b[s] * Math.exp(a[s] + b[s] * (x - xs[s]));
            }
            return edgeSlope(x < xs[0]);
        }
        int i = segment(x);
        double t = x - xs[i];
        if (logarithmic) {
            return b[i] * Math.exp(a[i] + b[i] * t);
        }
        return b[i] + t * (2 * c[i] + 3 * t * d[i]);
    }

    private double edgeSlope(boolean left) {
        int n = xs.length;
        if (logarithmic) {
            int s = left ? 0 : n - 2;
            return b[s] * ys[left ? 0 : n - 1];
        }
        if (left) {
            return b[0];
        }
        double h = xs[n - 1] - xs[n - 2];
        return b[n - 2] + h * (2 * c[n - 2] + 3 * h * d[n - 2]);
    }

    /** The values at every entry of {@code xs}. */
    public double[] values(Vec points) {
        double[] out = new double[points.length()];
        for (int i = 0; i < out.length; i++) {
            out[i] = value(points.get(i));
        }
        return out;
    }

    /**
     * The integral of the curve from {@code from} to {@code to} in closed form (negative if {@code to < from}); outside the nodes it
     * integrates the extrapolation.
     */
    public double integral(double from, double to) {
        if (from > to) {
            return -integral(to, from);
        }
        check(from);
        check(to);
        int n = xs.length;
        double sum = 0;
        double lo = from;
        if (lo < xs[0]) {
            double hiEnd = Math.min(to, xs[0]);
            sum += outside(true, lo, hiEnd);
            lo = hiEnd;
        }
        double top = to;
        double right = 0;
        if (top > xs[n - 1]) {
            double loEnd = Math.max(from, xs[n - 1]);
            right = outside(false, loEnd, top);
            top = loEnd;
        }
        if (lo < top) {
            int i = segment(lo);
            double at = lo;
            while (at < top) {
                double end = Math.min(top, i < n - 2 ? xs[i + 1] : top);
                sum += segmentIntegral(i, at - xs[i], end - xs[i]);
                at = end;
                i++;
            }
        }
        return sum + right;
    }

    private double outside(boolean left, double p, double q) {
        int n = xs.length;
        double y = left ? ys[0] : ys[n - 1];
        double len = q - p;
        if (extrapolation == Extrapolation.FLAT) {
            return y * len;
        }
        if (logarithmic) {
            int s = left ? 0 : n - 2;
            return segmentIntegral(s, p - xs[s], q - xs[s]);
        }
        double edge = left ? xs[0] : xs[n - 1];
        double s = edgeSlope(left);
        double u = p - edge;
        double v = q - edge;
        return y * len + s * (v * v - u * u) / 2;
    }

    private double segmentIntegral(int i, double t0, double t1) {
        if (logarithmic) {
            if (Math.abs(b[i]) < 1e-14) {
                return Math.exp(a[i]) * (t1 - t0);
            }
            return (Math.exp(a[i] + b[i] * t1) - Math.exp(a[i] + b[i] * t0)) / b[i];
        }
        return prim(i, t1) - prim(i, t0);
    }

    private double prim(int i, double t) {
        return t * (a[i] + t * (b[i] / 2 + t * (c[i] / 3 + t * d[i] / 4)));
    }
}
