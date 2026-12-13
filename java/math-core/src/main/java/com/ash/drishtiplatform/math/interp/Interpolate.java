/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.interp;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Vec;

/**
 * Interpolation of supplied nodes: curves (linear, log-linear, natural and not-a-knot cubic splines, monotone PCHIP) and surfaces
 * (bilinear and bicubic on a rectangular grid), each with an extrapolation rule. The library takes the nodes as numbers: it never builds
 * a curve from instruments.
 */
public final class Interpolate {
    private Interpolate() {
    }

    /**
     * Builds the interpolating curve through the nodes {@code (x_i, y_i)}; the {@code x} must be strictly increasing and finite, there
     * must be at least two, and {@link InterpolationKind#LOG_LINEAR} needs positive {@code y}. Cubic kinds with two nodes are straight
     * lines and with three nodes (not-a-knot) the parabola through them.
     */
    @MathFunction(family = "Interpolate", since = "0.1.0", complexity = "O(n) time and memory to build (the spline systems are tridiagonal); O(log n) per evaluation",
            accuracy = "reproduces scipy's interp1d, CubicSpline (natural and not-a-knot) and PchipInterpolator to 1e-13 relative on the table nodes; linear kinds exact at the nodes")
    public static Curve curve(Vec x, Vec y, InterpolationKind kind, Extrapolation extrapolation) {
        return curve(x.toArray(), y.toArray(), kind, extrapolation);
    }

    static Curve curve(double[] x, double[] y, InterpolationKind kind, Extrapolation extrapolation) {
        int n = x.length;
        if (n != y.length) {
            throw new MathException("there are " + n + " x values and " + y.length + " y values");
        }
        if (n < 2) {
            throw new MathException("an interpolation needs at least two nodes, there are " + n);
        }
        for (int i = 0; i < n; i++) {
            if (!Double.isFinite(x[i]) || !Double.isFinite(y[i])) {
                throw new IllegalArgumentException("the nodes must be finite (node " + i + ")");
            }
            if (i > 0 && !(x[i] > x[i - 1])) {
                throw new MathException("the x values must be strictly increasing (node " + i + ": " + x[i - 1] + " then " + x[i] + ")");
            }
        }
        double[] h = new double[n - 1];
        for (int i = 0; i < n - 1; i++) {
            h[i] = x[i + 1] - x[i];
        }
        double[] v = y.clone();
        if (kind == InterpolationKind.LOG_LINEAR) {
            for (int i = 0; i < n; i++) {
                if (!(y[i] > 0)) {
                    throw new MathException("log-linear interpolation needs positive values (node " + i + " is " + y[i] + ")");
                }
                v[i] = Math.log(y[i]);
            }
        }
        double[] delta = new double[n - 1];
        for (int i = 0; i < n - 1; i++) {
            delta[i] = (v[i + 1] - v[i]) / h[i];
        }
        double[] a = new double[n - 1];
        double[] b = new double[n - 1];
        double[] c = new double[n - 1];
        double[] d = new double[n - 1];
        for (int i = 0; i < n - 1; i++) {
            a[i] = v[i];
            b[i] = delta[i];
        }
        switch (kind) {
            case LINEAR, LOG_LINEAR -> {
            }
            case NATURAL_CUBIC, NOT_A_KNOT_CUBIC -> {
                if (n > 2) {
                    double[] m = kind == InterpolationKind.NATURAL_CUBIC ? naturalSecondDerivatives(h, delta) : notAKnotSecondDerivatives(h, delta);
                    for (int i = 0; i < n - 1; i++) {
                        b[i] = delta[i] - h[i] * (2 * m[i] + m[i + 1]) / 6;
                        c[i] = m[i] / 2;
                        d[i] = (m[i + 1] - m[i]) / (6 * h[i]);
                    }
                }
            }
            case MONOTONE_CUBIC -> {
                if (n > 2) {
                    double[] s = pchipSlopes(h, delta);
                    for (int i = 0; i < n - 1; i++) {
                        b[i] = s[i];
                        c[i] = (3 * delta[i] - 2 * s[i] - s[i + 1]) / h[i];
                        d[i] = (s[i] + s[i + 1] - 2 * delta[i]) / (h[i] * h[i]);
                    }
                }
            }
            default -> throw new IllegalArgumentException("unknown kind " + kind);
        }
        return new Curve(x, y, a, b, c, d, kind, extrapolation);
    }

    /**
     * Builds the interpolating surface through the grid values {@code z(i, j)} at {@code (x_i, y_j)} (rows follow {@code x}, columns
     * follow {@code y}). The kind is {@link InterpolationKind#LINEAR} (bilinear), {@link InterpolationKind#NATURAL_CUBIC} or
     * {@link InterpolationKind#NOT_A_KNOT_CUBIC} (bicubic); the other kinds are not linear in the data and are refused.
     */
    @MathFunction(family = "Interpolate", since = "0.1.0", complexity = "O(nx ny) time and memory to build; O(nx + ny) per evaluation",
            accuracy = "the not-a-knot surface reproduces scipy's RectBivariateSpline(kx=3, ky=3, s=0) and every bicubic polynomial to 1e-12; bilinear exact on bilinear functions")
    public static Surface surface(Vec x, Vec y, Mat z, InterpolationKind kind, Extrapolation extrapolation) {
        if (kind != InterpolationKind.LINEAR && kind != InterpolationKind.NATURAL_CUBIC && kind != InterpolationKind.NOT_A_KNOT_CUBIC) {
            throw new IllegalArgumentException("a surface can be linear, natural cubic or not-a-knot cubic, not " + kind);
        }
        int nx = x.length();
        int ny = y.length();
        if (z.rows() != nx || z.cols() != ny) {
            throw new MathException("the grid is " + nx + " x " + ny + " but the values are " + z.rows() + " x " + z.cols());
        }
        double[] xs = x.toArray();
        double[] ys = y.toArray();
        Curve[] rows = new Curve[nx];
        for (int i = 0; i < nx; i++) {
            double[] r = new double[ny];
            for (int j = 0; j < ny; j++) {
                r[j] = z.get(i, j);
            }
            rows[i] = curve(ys, r, kind, extrapolation);
        }
        curve(xs, new double[nx], kind, extrapolation); // validates the x nodes once, so the evaluation cannot fail late
        return new Surface(xs, rows, kind, extrapolation);
    }

    /** The second derivatives of the natural spline: the tridiagonal system {@code h_{i-1} m_{i-1} + 2 (h_{i-1} + h_i) m_i + h_i m_{i+1} = 6 (delta_i - delta_{i-1})} with zero ends. */
    private static double[] naturalSecondDerivatives(double[] h, double[] delta) {
        int n = h.length + 1;
        int k = n - 2;
        double[] lo = new double[k];
        double[] di = new double[k];
        double[] up = new double[k];
        double[] rhs = new double[k];
        for (int i = 1; i <= k; i++) {
            lo[i - 1] = h[i - 1];
            di[i - 1] = 2 * (h[i - 1] + h[i]);
            up[i - 1] = h[i];
            rhs[i - 1] = 6 * (delta[i] - delta[i - 1]);
        }
        double[] inner = thomas(lo, di, up, rhs);
        double[] m = new double[n];
        System.arraycopy(inner, 0, m, 1, k);
        return m;
    }

    /** The second derivatives of the not-a-knot spline: the end equations {@code d_0 = d_1} and {@code d_{n-3} = d_{n-2}} eliminate {@code m_0} and {@code m_{n-1}}. */
    private static double[] notAKnotSecondDerivatives(double[] h, double[] delta) {
        int n = h.length + 1;
        double[] m = new double[n];
        if (n == 3) {
            double s = 2 * (delta[1] - delta[0]) / (h[0] + h[1]);
            m[0] = s;
            m[1] = s;
            m[2] = s;
            return m;
        }
        int k = n - 2;
        double[] lo = new double[k];
        double[] di = new double[k];
        double[] up = new double[k];
        double[] rhs = new double[k];
        for (int i = 1; i <= k; i++) {
            lo[i - 1] = h[i - 1];
            di[i - 1] = 2 * (h[i - 1] + h[i]);
            up[i - 1] = h[i];
            rhs[i - 1] = 6 * (delta[i] - delta[i - 1]);
        }
        di[0] += h[0] * (1 + h[0] / h[1]);
        up[0] -= h[0] * h[0] / h[1];
        double hl = h[n - 2];
        double hp = h[n - 3];
        di[k - 1] += hl * (1 + hl / hp);
        lo[k - 1] -= hl * hl / hp;
        double[] inner = thomas(lo, di, up, rhs);
        System.arraycopy(inner, 0, m, 1, k);
        m[0] = m[1] * (1 + h[0] / h[1]) - m[2] * h[0] / h[1];
        m[n - 1] = m[n - 2] * (1 + hl / hp) - m[n - 3] * hl / hp;
        return m;
    }

    /** Solves a tridiagonal system by the Thomas algorithm (no pivoting: the spline systems are diagonally dominant). */
    private static double[] thomas(double[] lo, double[] di, double[] up, double[] rhs) {
        int k = di.length;
        double[] cp = new double[k];
        double[] dp = new double[k];
        cp[0] = up[0] / di[0];
        dp[0] = rhs[0] / di[0];
        for (int i = 1; i < k; i++) {
            double den = di[i] - lo[i] * cp[i - 1];
            cp[i] = up[i] / den;
            dp[i] = (rhs[i] - lo[i] * dp[i - 1]) / den;
        }
        double[] x = new double[k];
        x[k - 1] = dp[k - 1];
        for (int i = k - 2; i >= 0; i--) {
            x[i] = dp[i] - cp[i] * x[i + 1];
        }
        return x;
    }

    /** The PCHIP node slopes: the weighted harmonic mean of the neighbouring secant slopes (zero at an extremum) and the three-point end formulas, limited to keep monotonicity. */
    private static double[] pchipSlopes(double[] h, double[] delta) {
        int n = h.length + 1;
        double[] s = new double[n];
        for (int k = 1; k < n - 1; k++) {
            if (delta[k - 1] * delta[k] > 0) {
                double w1 = 2 * h[k] + h[k - 1];
                double w2 = h[k] + 2 * h[k - 1];
                s[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
            }
        }
        s[0] = pchipEnd(h[0], h[1], delta[0], delta[1]);
        s[n - 1] = pchipEnd(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
        return s;
    }

    private static double pchipEnd(double h0, double h1, double d0, double d1) {
        double s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        if (Math.signum(s) != Math.signum(d0)) {
            return 0;
        }
        if (Math.signum(d0) != Math.signum(d1) && Math.abs(s) > 3 * Math.abs(d0)) {
            return 3 * d0;
        }
        return s;
    }
}
