/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.test;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Sorting;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.special.Special;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.descriptive.Summary;
import com.ash.drishtiplatform.math.stats.distribution.Distribution;
import com.ash.drishtiplatform.math.stats.distribution.Distributions;

/**
 * Classical tests: Student's t (one sample, Welch two sample), chi-squared goodness of fit, Kolmogorov-Smirnov (one and two sample),
 * Jarque-Bera, and the coverage tests of Kupiec and Christoffersen for a sequence of exceedances. Each returns a {@link TestResult}; the
 * p-values come from {@link Distributions} (chi-squared, t) or from the Kolmogorov distribution. Data with NaN are refused in words.
 */
public final class HypothesisTests {
    private HypothesisTests() {
    }

    private static void noNaN(Vec x, String what) {
        for (int i = 0; i < x.length(); i++) {
            if (Double.isNaN(x.get(i))) {
                throw new MathException(what + " contains NaN: a test of data with a hole is refused");
            }
        }
    }

    private static double pOfT(double t, double df, Alternative alt) {
        Distribution d = Distributions.studentT(df);
        return switch (alt) {
            case TWO_SIDED -> Math.min(1, 2 * d.survival(Math.abs(t)));
            case LESS -> d.cdf(t);
            case GREATER -> d.survival(t);
        };
    }

    /** One-sample t test of the mean against {@code mu0}: t = (mean - mu0) / (s / sqrt(n)) with n - 1 degrees of freedom. */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(n) time, O(1) memory",
            accuracy = "statistic as Moments (1e-12); p-value relative 1e-12 against Commons Math 3.6.1 TTest")
    public static TestResult tTest(Vec x, double mu0, Alternative alternative) {
        noNaN(x, "the sample");
        int n = x.length();
        if (n < 2) {
            throw new MathException("a t test needs at least two values");
        }
        Summary s = Moments.summary(x);
        double t = (s.mean() - mu0) / (s.sampleStdDev() / Math.sqrt(n));
        return new TestResult("one-sample t test", t, pOfT(t, n - 1, alternative), n - 1);
    }

    /** Welch's t test of equal means for two samples with unequal variances (Welch-Satterthwaite degrees of freedom). */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(n + m) time, O(1) memory",
            accuracy = "statistic and degrees of freedom to 1e-12; p-value relative 1e-12 against Commons Math 3.6.1 TTest")
    public static TestResult welchTTest(Vec x, Vec y, Alternative alternative) {
        noNaN(x, "the first sample");
        noNaN(y, "the second sample");
        if (x.length() < 2 || y.length() < 2) {
            throw new MathException("Welch's t test needs at least two values in each sample");
        }
        Summary a = Moments.summary(x);
        Summary b = Moments.summary(y);
        double va = a.sampleVariance() / x.length();
        double vb = b.sampleVariance() / y.length();
        double t = (a.mean() - b.mean()) / Math.sqrt(va + vb);
        double df = (va + vb) * (va + vb) / (va * va / (x.length() - 1) + vb * vb / (y.length() - 1));
        return new TestResult("Welch two-sample t test", t, pOfT(t, df, alternative), df);
    }

    /** Paired t test of {@code x - y}: t = mean(d) / (sd(d) / sqrt(n)), d = x - y, n - 1 degrees of freedom. */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(n) time, O(n) memory",
            accuracy = "against scipy.stats.ttest_rel to 1e-12 absolute")
    public static TestResult pairedTTest(Vec x, Vec y, Alternative alternative) {
        noNaN(x, "the first sample");
        noNaN(y, "the second sample");
        if (x.length() != y.length()) {
            throw new MathException("a paired t test needs two samples of one length, got " + x.length() + " and " + y.length());
        }
        int n = x.length();
        if (n < 2) {
            throw new MathException("a paired t test needs at least two pairs");
        }
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            d[i] = x.get(i) - y.get(i);
        }
        Summary s = Moments.summary(Vec.of(d));
        double t = s.mean() / (s.sampleStdDev() / Math.sqrt(n));
        return new TestResult("paired t", t, pOfT(t, n - 1, alternative), n - 1);
    }

    /** Two-sample t test assuming equal variances: pooled variance, n_x + n_y - 2 degrees of freedom. */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(n + m) time, O(1) memory",
            accuracy = "against scipy.stats.ttest_ind (equal_var) to 1e-12 absolute")
    public static TestResult pooledTTest(Vec x, Vec y, Alternative alternative) {
        noNaN(x, "the first sample");
        noNaN(y, "the second sample");
        int nx = x.length();
        int ny = y.length();
        if (nx < 2 || ny < 2) {
            throw new MathException("a pooled t test needs at least two values in each sample");
        }
        Summary a = Moments.summary(x);
        Summary b = Moments.summary(y);
        double df = nx + ny - 2.0;
        double pooled = ((nx - 1) * a.sampleVariance() + (ny - 1) * b.sampleVariance()) / df;
        double t = (a.mean() - b.mean()) / Math.sqrt(pooled * (1.0 / nx + 1.0 / ny));
        return new TestResult("pooled t", t, pOfT(t, df, alternative), df);
    }

    /** F test of equal variances: F = s_x^2 / s_y^2 with (n_x - 1, n_y - 1) degrees of freedom; two sided is twice the smaller tail, capped at 1. */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(n + m) time, O(1) memory",
            accuracy = "against scipy.stats.f to 1e-12 absolute")
    public static TestResult fTest(Vec x, Vec y, Alternative alternative) {
        noNaN(x, "the first sample");
        noNaN(y, "the second sample");
        if (x.length() < 2 || y.length() < 2) {
            throw new MathException("an F test needs at least two values in each sample");
        }
        double vx = Moments.summary(x).sampleVariance();
        double vy = Moments.summary(y).sampleVariance();
        if (vy == 0) {
            throw new MathException("an F test needs a second sample with some spread (its variance is zero)");
        }
        double f = vx / vy;
        double d1 = x.length() - 1.0;
        double d2 = y.length() - 1.0;
        Distribution d = Distributions.fDist(d1, d2);
        double lower = d.cdf(f);
        double p = switch (alternative) {
            case LESS -> lower;
            case GREATER -> 1 - lower;
            case TWO_SIDED -> Math.min(1, 2 * Math.min(lower, 1 - lower));
        };
        return new TestResult("F", f, p, d1);
    }

    /**
     * z test of the mean against {@code mu0}: z = (mean - mu0) / (sigma / sqrt(n)); {@code sigma} NaN takes the sample standard deviation (n - 1),
     * otherwise it is the known standard deviation (greater than zero). The degrees of freedom are NaN.
     */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(n) time, O(1) memory",
            accuracy = "against scipy.stats.norm to 1e-12 absolute")
    public static TestResult zTest(Vec x, double mu0, double sigma, Alternative alternative) {
        noNaN(x, "the sample");
        int n = x.length();
        if (n < 2) {
            throw new MathException("a z test needs at least two values");
        }
        Summary s = Moments.summary(x);
        double sd = Double.isNaN(sigma) ? s.sampleStdDev() : sigma;
        if (!(sd > 0)) {
            throw new MathException("a z test needs a standard deviation greater than zero, got " + sd);
        }
        double z = (s.mean() - mu0) / (sd / Math.sqrt(n));
        double p = switch (alternative) {
            case TWO_SIDED -> Math.min(1, 2 * (1 - Special.normalCdf(Math.abs(z))));
            case LESS -> Special.normalCdf(z);
            case GREATER -> 1 - Special.normalCdf(z);
        };
        return new TestResult("z", z, p, Double.NaN);
    }

    /**
     * Pearson's chi-squared test of observed counts against expected counts: sum (O - E)^2 / E with {@code k - 1 - estimated} degrees of
     * freedom ({@code estimated} is the number of parameters fitted from the data to get the expected counts).
     */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(k) time, O(1) memory",
            accuracy = "statistic to 1e-13; p-value relative 1e-12 against Commons Math 3.6.1 ChiSquareTest")
    public static TestResult chiSquaredGoodnessOfFit(Vec observed, Vec expected, int estimated) {
        int k = observed.length();
        if (k != expected.length() || k < 2) {
            throw new MathException("observed and expected counts must have the same length, at least 2: " + k + " and " + expected.length());
        }
        double stat = 0;
        for (int i = 0; i < k; i++) {
            double e = expected.get(i);
            if (!(e > 0)) {
                throw new MathException("every expected count must be positive: " + e + " at " + i);
            }
            double d = observed.get(i) - e;
            stat += d * d / e;
        }
        int df = k - 1 - estimated;
        if (df < 1) {
            throw new MathException("no degrees of freedom left: " + k + " classes, " + estimated + " fitted parameters");
        }
        return new TestResult("chi-squared goodness of fit", stat, Distributions.chiSquared(df).survival(stat), df);
    }

    /** P(D_n &lt; d) of the Kolmogorov-Smirnov statistic by Marsaglia, Tsang and Wang (2003), with their approximation beyond n d^2 = 7.24. */
    private static double ksCdf(int n, double d) {
        double s = d * d * n;
        if (s > 7.24 || (s > 3.76 && n > 99)) {
            return 1 - 2 * Math.exp(-(2.000071 + 0.331 / Math.sqrt(n) + 1.409 / n) * s);
        }
        int k = (int) (n * d) + 1;
        int m = 2 * k - 1;
        double h = k - n * d;
        double[] hm = new double[m * m];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                hm[i * m + j] = i - j + 1 < 0 ? 0 : 1;
            }
        }
        for (int i = 0; i < m; i++) {
            hm[i * m] -= Math.pow(h, i + 1);
            hm[(m - 1) * m + i] -= Math.pow(h, m - i);
        }
        hm[(m - 1) * m] += 2 * h - 1 > 0 ? Math.pow(2 * h - 1, m) : 0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                if (i - j + 1 > 0) {
                    for (int g = 1; g <= i - j + 1; g++) {
                        hm[i * m + j] /= g;
                    }
                }
            }
        }
        double[] q = new double[m * m];
        int[] eq = new int[1];
        matrixPower(hm, 0, q, eq, m, n);
        double p = q[(k - 1) * m + k - 1];
        for (int i = 1; i <= n; i++) {
            p = p * i / n;
            if (p < 1e-140) {
                p *= 1e140;
                eq[0] -= 140;
            }
        }
        return p * Math.pow(10.0, eq[0]);
    }

    private static void matrixPower(double[] a, int ea, double[] v, int[] ev, int m, int n) {
        if (n == 1) {
            System.arraycopy(a, 0, v, 0, m * m);
            ev[0] = ea;
            return;
        }
        matrixPower(a, ea, v, ev, m, n / 2);
        double[] b = new double[m * m];
        multiply(v, v, b, m);
        int eb = 2 * ev[0];
        if (n % 2 == 0) {
            System.arraycopy(b, 0, v, 0, m * m);
            ev[0] = eb;
        } else {
            multiply(a, b, v, m);
            ev[0] = ea + eb;
        }
        if (v[(m / 2) * m + (m / 2)] > 1e140) {
            for (int i = 0; i < m * m; i++) {
                v[i] *= 1e-140;
            }
            ev[0] += 140;
        }
    }

    private static void multiply(double[] a, double[] b, double[] c, int m) {
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                double s = 0;
                for (int k = 0; k < m; k++) {
                    s += a[i * m + k] * b[k * m + j];
                }
                c[i * m + j] = s;
            }
        }
    }

    /** P-value of the one-sided Kolmogorov statistic D for n values: 1 - P(D_n &lt; d), exact for small n d^2. */
    private static double ksPValue(int n, double d) {
        if (d <= 0) {
            return 1;
        }
        double s = d * d * n;
        if (s > 7.24 || (s > 3.76 && n > 99)) {
            return Math.min(1, 2 * Math.exp(-(2.000071 + 0.331 / Math.sqrt(n) + 1.409 / n) * s));
        }
        return Math.min(1, Math.max(0, 1 - ksCdf(n, d)));
    }

    /**
     * Kolmogorov-Smirnov test of a sample against a continuous distribution: D = max |F_n(x) - F(x)|; the p-value is exact (Marsaglia, Tsang
     * and Wang) unless n d^2 is above 7.24, where their closed approximation 2 exp(-(2.000071 + 0.331 / sqrt(n) + 1.409 / n) n d^2) is used.
     */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(n log n + (n d)^3 log n) time, O(n + (n d)^2) memory",
            accuracy = "D exact; p-value to 1e-9 against Commons Math 3.6.1 KolmogorovSmirnovTest(exact) for n up to 25, within 2% of its asymptotic series beyond")
    public static TestResult kolmogorovSmirnov(Vec sample, Distribution reference) {
        noNaN(sample, "the sample");
        int n = sample.length();
        if (n < 1) {
            throw new MathException("a Kolmogorov-Smirnov test needs at least one value");
        }
        double[] x = Sorting.sorted(sample);
        double d = 0;
        for (int i = 0; i < n; i++) {
            double f = reference.cdf(x[i]);
            d = Math.max(d, Math.max((i + 1.0) / n - f, f - (double) i / n));
        }
        return new TestResult("Kolmogorov-Smirnov test", d, ksPValue(n, d), Double.NaN);
    }

    /** Two-sample Kolmogorov-Smirnov test: D = max |F_n(x) - G_m(x)|, p-value by the asymptotic Kolmogorov series with Stephens' correction. */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O((n + m) log(n + m)) time, O(n + m) memory",
            accuracy = "D exact; p-value approximate (about 1e-3 absolute for n m / (n + m) of 10, better for larger samples)")
    public static TestResult kolmogorovSmirnovTwoSample(Vec x, Vec y) {
        noNaN(x, "the first sample");
        noNaN(y, "the second sample");
        int n = x.length();
        int m = y.length();
        if (n < 1 || m < 1) {
            throw new MathException("a two-sample test needs at least one value in each sample");
        }
        double[] a = Sorting.sorted(x);
        double[] b = Sorting.sorted(y);
        int i = 0;
        int j = 0;
        double d = 0;
        while (i < n && j < m) {
            double v = Math.min(a[i], b[j]);
            while (i < n && a[i] == v) {
                i++;
            }
            while (j < m && b[j] == v) {
                j++;
            }
            d = Math.max(d, Math.abs((double) i / n - (double) j / m));
        }
        double ne = (double) n * m / (n + m);
        double lambda = (Math.sqrt(ne) + 0.12 + 0.11 / Math.sqrt(ne)) * d;
        double p = 0;
        if (lambda > 0) {
            for (int k = 1; k <= 100; k++) {
                double term = 2 * ((k & 1) == 1 ? 1 : -1) * Math.exp(-2 * k * k * lambda * lambda);
                p += term;
                if (Math.abs(term) < 1e-16) {
                    break;
                }
            }
            p = Math.min(1, Math.max(0, p));
        } else {
            p = 1;
        }
        return new TestResult("two-sample Kolmogorov-Smirnov test", d, p, Double.NaN);
    }

    /** Jarque-Bera test of normality: n / 6 (S^2 + K^2 / 4) with the moment skewness S and excess kurtosis K; chi-squared with 2 degrees of freedom. */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(n) time, O(1) memory",
            accuracy = "statistic to 1e-10 (the moments of Moments); p-value exp(-JB / 2) is exact for the chi-squared distribution with 2 degrees of freedom")
    public static TestResult jarqueBera(Vec x) {
        noNaN(x, "the sample");
        if (x.length() < 4) {
            throw new MathException("the Jarque-Bera test needs at least four values");
        }
        Summary s = Moments.summary(x);
        double sk = s.populationSkewness();
        double ek = s.populationExcessKurtosis();
        double jb = x.length() / 6.0 * (sk * sk + ek * ek / 4);
        return new TestResult("Jarque-Bera test", jb, Math.exp(-jb / 2), 2);
    }

    private static double xlogy(double x, double y) {
        return x == 0 ? 0 : x * Math.log(y);
    }

    private static double lrCoverage(int trials, int exceptions, double p) {
        double pi = (double) exceptions / trials;
        double ll0 = xlogy(trials - exceptions, 1 - p) + xlogy(exceptions, p);
        double ll1 = xlogy(trials - exceptions, 1 - pi) + xlogy(exceptions, pi);
        return Math.max(0, -2 * (ll0 - ll1));
    }

    /**
     * Kupiec's proportion-of-failures test: the likelihood ratio of {@code exceptions} in {@code trials} against the expected rate {@code p}
     * (for an exceedance rate of 1 percent, 0.01); chi-squared with one degree of freedom.
     */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(1) time and memory",
            accuracy = "statistic to 1e-13 against the closed form; p-value relative 1e-12")
    public static TestResult kupiecProportionOfFailures(int trials, int exceptions, double p) {
        if (trials < 1 || exceptions < 0 || exceptions > trials) {
            throw new MathException("need 0 <= exceptions <= trials, trials >= 1: " + exceptions + " of " + trials);
        }
        if (!(p > 0 && p < 1)) {
            throw new MathException("the expected rate must lie in (0, 1): " + p);
        }
        double lr = lrCoverage(trials, exceptions, p);
        return new TestResult("Kupiec proportion of failures", lr, Distributions.chiSquared(1).survival(lr), 1);
    }

    private static double lrIndependence(Vec hits) {
        int[][] c = new int[2][2];
        for (int i = 1; i < hits.length(); i++) {
            double a = hits.get(i - 1);
            double b = hits.get(i);
            if ((a != 0 && a != 1) || (b != 0 && b != 1)) {
                throw new MathException("the exceedances must be 0 or 1: " + a + ", " + b);
            }
            c[(int) a][(int) b]++;
        }
        double n00 = c[0][0];
        double n01 = c[0][1];
        double n10 = c[1][0];
        double n11 = c[1][1];
        double total = n00 + n01 + n10 + n11;
        if (total < 1) {
            throw new MathException("the independence test needs at least two observations");
        }
        double pi = (n01 + n11) / total;
        double pi01 = n00 + n01 > 0 ? n01 / (n00 + n01) : 0;
        double pi11 = n10 + n11 > 0 ? n11 / (n10 + n11) : 0;
        double ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi);
        double ll1 = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11);
        return Math.max(0, -2 * (ll0 - ll1));
    }

    private static int count(Vec hits) {
        int e = 0;
        for (int i = 0; i < hits.length(); i++) {
            double v = hits.get(i);
            if (v != 0 && v != 1) {
                throw new MathException("the exceedances must be 0 or 1: " + v + " at " + i);
            }
            e += (int) v;
        }
        return e;
    }

    /** Christoffersen's independence test: whether an exceedance (1) follows an exceedance more often than a non-exceedance (0) does; chi-squared with one degree of freedom. */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(n) time, O(1) memory",
            accuracy = "statistic to 1e-13 against the closed form on the transition counts; p-value relative 1e-12")
    public static TestResult christoffersenIndependence(Vec hits) {
        double lr = lrIndependence(hits);
        return new TestResult("Christoffersen independence", lr, Distributions.chiSquared(1).survival(lr), 1);
    }

    /** Christoffersen's conditional coverage test: the Kupiec statistic plus the independence statistic; chi-squared with two degrees of freedom. */
    @MathFunction(family = "HypothesisTests", since = "0.1.0", complexity = "O(n) time, O(1) memory",
            accuracy = "sum of the two statistics above; p-value exp(-LR / 2), exact for 2 degrees of freedom")
    public static TestResult christoffersenConditionalCoverage(Vec hits, double p) {
        if (!(p > 0 && p < 1)) {
            throw new MathException("the expected rate must lie in (0, 1): " + p);
        }
        int e = count(hits);
        double lr = lrCoverage(hits.length(), e, p) + lrIndependence(hits);
        return new TestResult("Christoffersen conditional coverage", lr, Math.exp(-lr / 2), 2);
    }
}
