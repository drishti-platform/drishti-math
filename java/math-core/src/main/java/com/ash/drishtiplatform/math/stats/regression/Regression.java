/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.regression;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.linalg.Decompose;
import com.ash.drishtiplatform.math.linalg.LeastSquares;
import com.ash.drishtiplatform.math.linalg.Qr;
import com.ash.drishtiplatform.math.linalg.Svd;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.stats.descriptive.Quantiles;
import com.ash.drishtiplatform.math.stats.distribution.Distribution;
import com.ash.drishtiplatform.math.stats.distribution.Distributions;

/**
 * Linear regression: ordinary, weighted, ridge and Huber, on rows of regressors (a {@link Mat}, one observation per row) and a response. The
 * ordinary, weighted and Huber fits use Householder QR (no normal equations, so the condition number is not squared); ridge uses the SVD of
 * the centred regressors. For data larger than the heap {@link RegressionAccumulator} and {@link #olsOfSpan} solve the normal equations from
 * centred cross-products. Coefficients are ordered intercept first. An exactly collinear design fails in words.
 */
public final class Regression {
    /** Converts the median of absolute residuals to a standard deviation at the normal distribution: 1 / Phi^-1(3/4). */
    private static final double MAD_TO_SIGMA = 1.0 / 0.6744897501960817;

    private Regression() {
    }

    /** Ordinary least squares by QR, with the classical standard errors, t statistics, p values and R squared. */
    @MathFunction(family = "Regression", since = "0.1.0", complexity = "O(2 n k^2) time, O(n k) memory for n rows and k parameters",
            accuracy = "Wampler 1 (a degree-5 polynomial in the exact-fit test of the NIST StRD set) recovered to 1e-7 relative; against numpy lstsq and scipy t p values on seeded data to 1e-11 relative; cross-checked with Apache Commons Math 3.6.1 OLS to 1e-9")
    public static RegressionFit ols(Mat x, Vec y, boolean intercept) {
        return weighted(x, y, null, intercept);
    }

    /** Weighted least squares: minimises {@code sum w_i (y_i - x_i b)^2}; weights must be finite and not negative, rows of weight zero are ignored. */
    @MathFunction(family = "Regression", since = "0.1.0", complexity = "O(2 n k^2) time, O(n k) memory",
            accuracy = "as ols on the rows scaled by sqrt(w); with equal weights bit-identical to ols; against numpy on seeded data to 1e-11 relative")
    public static RegressionFit wls(Mat x, Vec y, Vec weights, boolean intercept) {
        if (weights.length() != y.length()) {
            throw new IllegalArgumentException("weights has " + weights.length() + " values, y has " + y.length());
        }
        return weighted(x, y, weights.toArray(), intercept);
    }

    private static RegressionFit weighted(Mat x, Vec y, double[] w, boolean intercept) {
        int n = x.rows();
        int p = x.cols();
        int k = p + (intercept ? 1 : 0);
        if (y.length() != n) {
            throw new IllegalArgumentException("y has " + y.length() + " values, x has " + n + " rows");
        }
        double[] a = new double[n * k];
        double[] b = new double[n];
        double sw = 0;
        double swy = 0;
        long used = 0;
        for (int i = 0; i < n; i++) {
            double wi = w == null ? 1.0 : w[i];
            if (!(wi >= 0) || Double.isInfinite(wi)) {
                throw new IllegalArgumentException("weight " + i + " is not a finite non-negative number: " + wi);
            }
            double s = Math.sqrt(wi);
            int c = 0;
            if (intercept) {
                a[i * k] = s;
                c = 1;
            }
            for (int j = 0; j < p; j++) {
                a[i * k + c + j] = s * x.get(i, j);
            }
            b[i] = s * y.get(i);
            sw += wi;
            swy += wi * y.get(i);
            if (wi > 0) {
                used++;
            }
        }
        if (used <= k) {
            throw new MathException("a fit of " + k + " parameters needs more than " + k + " observations with positive weight, there are " + used);
        }
        Qr qr = Decompose.qr(Mat.rowMajor(a, n, k));
        LeastSquares ls = qr.leastSquares(Vec.of(b));
        double sst = 0;
        double mean = intercept ? swy / sw : 0.0;
        for (int i = 0; i < n; i++) {
            double wi = w == null ? 1.0 : w[i];
            double d = y.get(i) - mean;
            sst += wi * d * d;
        }
        double[] rf = qr.r().toRowMajorArray();
        return RegressionStats.build(ls.x(), RegressionStats.invDiagOfRtR(rf, k, k), ls.residualNorm() * ls.residualNorm(), sst, used, used - k, k, intercept);
    }

    /**
     * Ridge regression: minimises {@code ||y - b0 - X b||^2 + lambda ||b||^2}; the intercept is not penalised (the columns and the response are
     * centred first) and the columns are not rescaled, so standardise them beforehand if their units differ. The degrees of freedom are the
     * residual count less the effective parameters {@code sum d_j^2 / (d_j^2 + lambda)}; there are no classical standard errors (NaN).
     */
    @MathFunction(family = "Regression", since = "0.1.0", complexity = "O(n p min(n, p)) time per Jacobi sweep, O(n p) memory",
            accuracy = "closed form (X'X + lambda I)^-1 X'y through the SVD, no squared condition number; against numpy solve on seeded data to 1e-11 relative; lambda 0 equals ols")
    public static RegressionFit ridge(Mat x, Vec y, double lambda, boolean intercept) {
        if (!(lambda >= 0) || Double.isInfinite(lambda)) {
            throw new IllegalArgumentException("lambda must be finite and not negative: " + lambda);
        }
        int n = x.rows();
        int p = x.cols();
        if (y.length() != n) {
            throw new IllegalArgumentException("y has " + y.length() + " values, x has " + n + " rows");
        }
        if (n < 2) {
            throw new MathException("a ridge fit needs at least 2 observations, there are " + n);
        }
        double[] mx = new double[p];
        double my = 0;
        if (intercept) {
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < p; j++) {
                    mx[j] += x.get(i, j);
                }
                my += y.get(i);
            }
            for (int j = 0; j < p; j++) {
                mx[j] /= n;
            }
            my /= n;
        }
        double[] xc = new double[n * p];
        double[] yc = new double[n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < p; j++) {
                xc[i * p + j] = x.get(i, j) - mx[j];
            }
            yc[i] = y.get(i) - my;
        }
        Svd svd = Decompose.svd(Mat.rowMajor(xc, n, p));
        double[] d = svd.values();
        Mat u = svd.u();
        Mat v = svd.v();
        double[] bs = new double[p];
        double edf = 0;
        for (int j = 0; j < d.length; j++) {
            double uy = 0;
            for (int i = 0; i < n; i++) {
                uy += u.get(i, j) * yc[i];
            }
            double f = d[j] == 0 ? 0.0 : d[j] / (d[j] * d[j] + lambda);
            edf += d[j] == 0 ? 0.0 : d[j] * d[j] / (d[j] * d[j] + lambda);
            for (int m = 0; m < p; m++) {
                bs[m] += v.get(m, j) * f * uy;
            }
        }
        int k = p + (intercept ? 1 : 0);
        double[] beta = new double[k];
        double b0 = my;
        for (int j = 0; j < p; j++) {
            b0 -= bs[j] * mx[j];
            beta[(intercept ? 1 : 0) + j] = bs[j];
        }
        if (intercept) {
            beta[0] = b0;
        }
        double sse = 0;
        double sst = 0;
        for (int i = 0; i < n; i++) {
            double f = yc[i];
            for (int j = 0; j < p; j++) {
                f -= bs[j] * xc[i * p + j];
            }
            sse += f * f;
            sst += yc[i] * yc[i];
        }
        if (!intercept) {
            sst = 0;
            for (int i = 0; i < n; i++) {
                sst += y.get(i) * y.get(i);
            }
        }
        double df = n - edf - (intercept ? 1 : 0);
        return RegressionStats.build(beta, null, sse, sst, n, df, k, intercept);
    }

    /**
     * Huber's M-estimator of regression by iteratively reweighted least squares: weights {@code min(1, c s / |r|)} for residual {@code r} and
     * the scale {@code s = median |r| / 0.6745} re-estimated every iteration, started at the least squares fit; {@code c} 1.345 gives 95
     * percent efficiency at normal errors. Standard errors use Huber's asymptotic formula
     * {@code s^2 mean(psi^2) / mean(psi')^2 (X'X)^-1}. Fails in words when it has not converged in 200 iterations.
     */
    @MathFunction(family = "Regression", since = "0.1.0", complexity = "O(2 n k^2) per iteration, typically 10 to 30 iterations; O(n k) memory",
            accuracy = "fixed point reached to 1e-10 relative in the coefficients; against an independent numpy implementation of the same iteration on seeded data to 1e-8 relative")
    public static RegressionFit huber(Mat x, Vec y, double c, boolean intercept) {
        if (!(c > 0) || Double.isInfinite(c)) {
            throw new IllegalArgumentException("the tuning constant must be positive and finite: " + c);
        }
        int n = x.rows();
        int k = x.cols() + (intercept ? 1 : 0);
        RegressionFit fit = weighted(x, y, null, intercept);
        double[] w = new double[n];
        double s = 0;
        for (int it = 0; it < 200; it++) {
            double[] r = residuals(x, y, fit);
            double[] abs = new double[n];
            for (int i = 0; i < n; i++) {
                abs[i] = Math.abs(r[i]);
            }
            s = Quantiles.median(Vec.of(abs)) * MAD_TO_SIGMA;
            if (s == 0) {
                return fit; // an exact fit: nothing to downweight
            }
            for (int i = 0; i < n; i++) {
                w[i] = abs[i] <= c * s ? 1.0 : c * s / abs[i];
            }
            RegressionFit next = weighted(x, y, w, intercept);
            double change = 0;
            for (int j = 0; j < k; j++) {
                change = Math.max(change, Math.abs(next.coefficients()[j] - fit.coefficients()[j]) / (1.0 + Math.abs(next.coefficients()[j])));
            }
            fit = next;
            if (change <= 1e-10) {
                return huberStatistics(x, y, fit, c, s, intercept);
            }
        }
        throw new MathException("the Huber iteration has not converged in 200 iterations");
    }

    private static RegressionFit huberStatistics(Mat x, Vec y, RegressionFit fit, double c, double s, boolean intercept) {
        int n = x.rows();
        int k = fit.coefficients().length;
        double[] r = residuals(x, y, fit);
        double psi2 = 0;
        double dpsi = 0;
        double sse = 0;
        for (int i = 0; i < n; i++) {
            double u = r[i] / s;
            double psi = Math.max(-c, Math.min(c, u));
            psi2 += psi * psi;
            dpsi += Math.abs(u) < c ? 1.0 : 0.0;
            sse += r[i] * r[i];
        }
        double df = n - k;
        double factor = s * s * (psi2 / df) / ((dpsi / n) * (dpsi / n));
        double mean = 0;
        if (intercept) {
            for (int i = 0; i < n; i++) {
                mean += y.get(i);
            }
            mean /= n;
        }
        double sst = 0;
        for (int i = 0; i < n; i++) {
            sst += (y.get(i) - mean) * (y.get(i) - mean);
        }
        // the unit-weight (X'X)^-1 comes from the plain fit: its standard errors are sqrt(sigma^2 diag)
        RegressionFit plain = weighted(x, y, null, intercept);
        double[] invDiag = new double[k];
        for (int j = 0; j < k; j++) {
            invDiag[j] = plain.standardErrors()[j] * plain.standardErrors()[j] / plain.residualVariance();
        }
        double[] se = new double[k];
        double[] t = new double[k];
        double[] p = new double[k];
        Distribution dist = Distributions.studentT(df);
        for (int j = 0; j < k; j++) {
            se[j] = Math.sqrt(factor * invDiag[j]);
            t[j] = fit.coefficients()[j] / se[j];
            p[j] = 2.0 * dist.survival(Math.abs(t[j]));
        }
        double r2 = 1.0 - sse / sst;
        double adj = 1.0 - (1.0 - r2) * (intercept ? (n - 1.0) : (double) n) / df;
        return new RegressionFit(fit.coefficients(), se, t, p, r2, adj, s * s, n, df, intercept);
    }

    /** The residuals {@code y - X b} of a fitted model, in the order of the rows. */
    @MathFunction(family = "Regression", since = "0.1.0", complexity = "O(n p) time, O(n) memory", accuracy = "one multiply-add per term, left to right")
    public static double[] residuals(Mat x, Vec y, RegressionFit fit) {
        int n = x.rows();
        int off = fit.intercept() ? 1 : 0;
        if (y.length() != n || fit.coefficients().length != x.cols() + off) {
            throw new IllegalArgumentException("the model has " + (fit.coefficients().length - off) + " regressors, x is " + n + " x " + x.cols());
        }
        double[] r = new double[n];
        for (int i = 0; i < n; i++) {
            double f = fit.intercept() ? fit.coefficients()[0] : 0.0;
            for (int j = 0; j < x.cols(); j++) {
                f += fit.coefficients()[off + j] * x.get(i, j);
            }
            r[i] = y.get(i) - f;
        }
        return r;
    }

    /**
     * Ordinary least squares of a table larger than the heap: the span holds rows of {@code regressors + 1} values (the regressors, then the
     * response), read chunk by chunk through a {@link RegressionAccumulator} in constant memory.
     */
    @MathFunction(family = "Regression", since = "0.1.0", complexity = "O(n k^2) time, O(k^2) memory",
            accuracy = "see RegressionAccumulator: normal equations on centred cross-products, 1e-9 relative on well-conditioned problems, bit-identical whatever the chunk lengths")
    public static RegressionFit olsOfSpan(Span rows, int regressors, boolean intercept) {
        RegressionAccumulator acc = new RegressionAccumulator(regressors, intercept);
        acc.add(rows);
        return acc.result();
    }
}
