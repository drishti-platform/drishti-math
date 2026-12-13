/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.robust;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.linalg.Cholesky;
import com.ash.drishtiplatform.math.linalg.Decompose;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.descriptive.Quantiles;
import com.ash.drishtiplatform.math.stats.regression.Line;
import com.ash.drishtiplatform.math.stats.regression.Regression;
import java.util.Arrays;

/**
 * Robust statistics: estimates that a few wild observations cannot move far. The median absolute deviation, trimmed and winsorised data,
 * Huber's location, the Theil-Sen line and a robust covariance. (Huber regression is {@link Regression#huber}.) NaN in the data is refused.
 */
public final class Robust {
    private static final double MAD_TO_SIGMA = 1.0 / 0.6744897501960817;

    private Robust() {
    }

    private static double[] clean(Vec x, String what) {
        double[] a = x.toArray();
        for (int i = 0; i < a.length; i++) {
            if (Double.isNaN(a[i])) {
                throw new IllegalArgumentException(what + " has a NaN at index " + i);
            }
        }
        return a;
    }

    /** The median absolute deviation {@code median |x - median x|}; with {@code normalConsistent} multiplied by 1.4826 so that it estimates the standard deviation of normal data. NaN for no values. */
    @MathFunction(family = "Robust", since = "0.1.0", complexity = "O(n log n) time, O(n) memory (two sorts)",
            accuracy = "exact up to the final rounding of the medians; equals scipy.stats.median_abs_deviation on the tables; breakdown point 50 percent")
    public static double mad(Vec x, boolean normalConsistent) {
        double[] a = clean(x, "x");
        if (a.length == 0) {
            return Double.NaN;
        }
        double med = Quantiles.median(Vec.of(a));
        double[] d = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            d[i] = Math.abs(a[i] - med);
        }
        double m = Quantiles.median(Vec.of(d));
        return normalConsistent ? m * MAD_TO_SIGMA : m;
    }

    /** The mean after discarding the {@code floor(proportion n)} smallest and the same number of largest values; {@code proportion} in [0, 0.5). */
    @MathFunction(family = "Robust", since = "0.1.0", complexity = "O(n log n) time, O(n) memory",
            accuracy = "equals scipy.stats.trim_mean on the tables to 1e-14 relative; breakdown point equal to the proportion")
    public static double trimmedMean(Vec x, double proportion) {
        if (!(proportion >= 0 && proportion < 0.5)) {
            throw new IllegalArgumentException("the proportion must be in [0, 0.5): " + proportion);
        }
        double[] a = clean(x, "x");
        if (a.length == 0) {
            return Double.NaN;
        }
        Arrays.sort(a);
        int g = (int) Math.floor(proportion * a.length);
        return Moments.mean(Vec.of(a, g, a.length - 2 * g, 1));
    }

    /** The values with the {@code floor(proportion n)} smallest raised to the next smallest kept value and the same number of largest lowered likewise, in the original order. */
    @MathFunction(family = "Robust", since = "0.1.0", complexity = "O(n log n) time, O(n) memory",
            accuracy = "exact (values are moved, never computed); equals scipy.stats.mstats.winsorize on the tables")
    public static double[] winsorise(Vec x, double proportion) {
        if (!(proportion >= 0 && proportion < 0.5)) {
            throw new IllegalArgumentException("the proportion must be in [0, 0.5): " + proportion);
        }
        double[] a = clean(x, "x");
        if (a.length == 0) {
            return a;
        }
        double[] s = a.clone();
        Arrays.sort(s);
        int g = (int) Math.floor(proportion * a.length);
        double lo = s[g];
        double hi = s[a.length - 1 - g];
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = Math.max(lo, Math.min(hi, a[i]));
        }
        return out;
    }

    /**
     * Huber's M-estimate of location: the {@code mu} that solves {@code sum psi((x - mu) / s) = 0} for {@code psi(u) = clamp(u, -c, c)}, with
     * the scale {@code s = 1.4826 MAD} fixed, by iteratively reweighted means started at the median ({@code c} 1.345 for 95 percent
     * efficiency at normal data). A zero MAD returns the median. Fails in words when it has not converged in 500 iterations.
     */
    @MathFunction(family = "Robust", since = "0.1.0", complexity = "O(n) per iteration, 5 to 30 iterations; O(n) memory",
            accuracy = "the root of the estimating equation to 1e-12 of the scale; against scipy.optimize on the Huber loss to 1e-8 relative")
    public static double huberLocation(Vec x, double c) {
        if (!(c > 0) || Double.isInfinite(c)) {
            throw new IllegalArgumentException("the tuning constant must be positive and finite: " + c);
        }
        double[] a = clean(x, "x");
        if (a.length == 0) {
            return Double.NaN;
        }
        double mu = Quantiles.median(Vec.of(a));
        double s = mad(Vec.of(a), true);
        if (s == 0) {
            return mu;
        }
        for (int it = 0; it < 500; it++) {
            double sw = 0;
            double swx = 0;
            for (double v : a) {
                double d = Math.abs(v - mu);
                double w = d <= c * s ? 1.0 : c * s / d;
                sw += w;
                swx += w * v;
            }
            double next = swx / sw;
            boolean done = Math.abs(next - mu) <= 1e-13 * s;
            mu = next;
            if (done) {
                return mu;
            }
        }
        throw new MathException("the Huber location iteration has not converged in 500 iterations");
    }

    /**
     * The Theil-Sen line: the slope is the median of {@code (y_j - y_i) / (x_j - x_i)} over all pairs with different x, the intercept
     * {@code median y - slope median x}. Breakdown point about 29 percent. The median slope is selected exactly without storing the
     * {@code n (n - 1) / 2} slopes. Fails in words when all x are equal.
     */
    @MathFunction(family = "Robust", since = "0.1.0", complexity = "O(n^2) time per round, 2 to 4 rounds; O(1) memory beyond the data (a 65536-bin histogram)",
            accuracy = "exact: equals scipy.stats.theilslopes on the tables to the last rounding of the median of two slopes")
    public static Line theilSen(Vec x, Vec y) {
        if (x.length() != y.length()) {
            throw new IllegalArgumentException("the vectors differ in length: " + x.length() + " and " + y.length());
        }
        double[] xs = clean(x, "x");
        double[] ys = clean(y, "y");
        PairwiseSlopes ps = new PairwiseSlopes(xs, ys);
        long count = ps.count();
        if (count == 0) {
            throw new MathException("every x is equal: there is no slope");
        }
        double slope = (count & 1) == 1 ? ps.kth(count / 2) : 0.5 * (ps.kth(count / 2 - 1) + ps.kth(count / 2));
        return new Line(Quantiles.median(Vec.of(ys)) - slope * Quantiles.median(Vec.of(xs)), slope);
    }

    /**
     * A robust covariance: the maximum likelihood estimate of location and scatter of the multivariate t distribution with {@code nu} degrees
     * of freedom, by the weighted fixed-point iteration {@code w_i = (nu + p) / (nu + d_i^2)} with {@code d_i} the Mahalanobis distance,
     * {@code mu = sum w x / sum w}, {@code S = sum w (x - mu)(x - mu)' / n}. A small {@code nu} (4 to 6) downweights outliers strongly; as
     * {@code nu} grows the result tends to the sample mean and the covariance with divisor n. Positive definite by construction.
     * Fails in words when the data are singular or the iteration has not converged in 1000 iterations.
     */
    @MathFunction(family = "Robust", since = "0.1.0", complexity = "O(n p^2 + p^3) per iteration, 20 to 200 iterations; O(n p) memory",
            accuracy = "fixed point of the estimating equations to 1e-11 relative; against an independent numpy iteration on seeded data to 1e-8; nu = 1e9 equals the sample covariance (divisor n) to 1e-6")
    public static RobustCovariance tCovariance(Mat data, double nu) {
        if (!(nu > 0) || Double.isInfinite(nu)) {
            throw new IllegalArgumentException("nu must be positive and finite: " + nu);
        }
        int n = data.rows();
        int p = data.cols();
        if (n <= p) {
            throw new MathException("a robust covariance of " + p + " variables needs more than " + p + " rows, there are " + n);
        }
        double[] mu = new double[p];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < p; j++) {
                mu[j] += data.get(i, j);
            }
        }
        for (int j = 0; j < p; j++) {
            mu[j] /= n;
        }
        double[] s = scatter(data, mu, null);
        double[] w = new double[n];
        double[] z = new double[p];
        for (int it = 1; it <= 1000; it++) {
            Cholesky ch = Decompose.cholesky(Mat.rowMajor(s, p, p));
            Mat l = ch.l();
            for (int i = 0; i < n; i++) {
                double d2 = 0;
                for (int j = 0; j < p; j++) {
                    double v = data.get(i, j) - mu[j];
                    for (int m = 0; m < j; m++) {
                        v -= l.get(j, m) * z[m];
                    }
                    z[j] = v / l.get(j, j);
                    d2 += z[j] * z[j];
                }
                w[i] = (nu + p) / (nu + d2);
            }
            double sw = 0;
            double[] nm = new double[p];
            for (int i = 0; i < n; i++) {
                sw += w[i];
                for (int j = 0; j < p; j++) {
                    nm[j] += w[i] * data.get(i, j);
                }
            }
            for (int j = 0; j < p; j++) {
                nm[j] /= sw;
            }
            double[] ns = scatter(data, nm, w);
            double change = 0;
            for (int j = 0; j < p; j++) {
                change = Math.max(change, Math.abs(nm[j] - mu[j]) / (Math.abs(nm[j]) + Math.sqrt(s[j * p + j])));
            }
            for (int q = 0; q < p * p; q++) {
                change = Math.max(change, Math.abs(ns[q] - s[q]) / (Math.abs(ns[q]) + Math.sqrt(s[(q / p) * p + q / p] * s[(q % p) * p + q % p])));
            }
            mu = nm;
            s = ns;
            if (change <= 1e-12) {
                return new RobustCovariance(mu, Mat.rowMajor(s, p, p), w.clone(), it);
            }
        }
        throw new MathException("the robust covariance iteration has not converged in 1000 iterations");
    }

    /** {@code sum w (x - mu)(x - mu)' / n}; unit weights when {@code w} is null. */
    private static double[] scatter(Mat data, double[] mu, double[] w) {
        int n = data.rows();
        int p = data.cols();
        double[] s = new double[p * p];
        double[] d = new double[p];
        for (int i = 0; i < n; i++) {
            double wi = w == null ? 1.0 : w[i];
            for (int j = 0; j < p; j++) {
                d[j] = data.get(i, j) - mu[j];
            }
            for (int a = 0; a < p; a++) {
                for (int b = a; b < p; b++) {
                    s[a * p + b] += wi * d[a] * d[b];
                }
            }
        }
        for (int a = 0; a < p; a++) {
            for (int b = a; b < p; b++) {
                s[a * p + b] /= n;
                s[b * p + a] = s[a * p + b];
            }
        }
        return s;
    }
}
