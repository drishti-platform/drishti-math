/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.series;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.fft.Fft;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Objects;

/**
 * Time series tools on a vector of observations in time order: exponentially weighted averages and variances, differencing, rolling windows,
 * returns, cumulative sums and returns, drawdown, resampling onto other times, autocorrelation, partial autocorrelation, autoregression by Yule-Walker, and the periodogram. Rolling windows return only the windows
 * that lie wholly inside the data, so the result has {@code n - w + 1} values and value {@code i} belongs to the window ending at
 * observation {@code i + w - 1}.
 */
public final class Series {
    private Series() {
    }

    private static void finite(Vec x) {
        for (int i = 0; i < x.length(); i++) {
            if (!Double.isFinite(x.get(i))) {
                throw new IllegalArgumentException("the series has a value that is not finite at index " + i);
            }
        }
    }

    /** Exponentially weighted moving average {@code s_0 = x_0}, {@code s_t = alpha x_t + (1 - alpha) s_{t-1}} with {@code alpha} in (0, 1]; NaN propagates. */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n) time, O(n) memory (the result)", accuracy = "one multiply-add per step, error below n eps relative for positive data")
    public static double[] ewma(Vec x, double alpha) {
        if (!(alpha > 0 && alpha <= 1)) {
            throw new IllegalArgumentException("alpha must be in (0, 1]: " + alpha);
        }
        int n = x.length();
        double[] s = new double[n];
        for (int t = 0; t < n; t++) {
            s[t] = t == 0 ? x.get(0) : alpha * x.get(t) + (1.0 - alpha) * s[t - 1];
        }
        return s;
    }

    /**
     * The exponentially weighted variance forecast {@code h_{t+1} = lambda h_t + (1 - lambda) r_t^2} (the recursion of the RiskMetrics
     * family), {@code lambda} in [0, 1). Returns {@code n + 1} values: {@code h_0 = initial} and one forecast after each return, the last
     * being the forecast for the period after the data. A NaN {@code initial} means the mean square of the first {@code min(n, 30)} returns.
     */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n) time, O(n) memory (the result)", accuracy = "one multiply-add per step; all terms positive, so the relative error is below n eps")
    public static double[] ewmaVariance(Vec returns, double lambda, double initial) {
        if (!(lambda >= 0 && lambda < 1)) {
            throw new IllegalArgumentException("lambda must be in [0, 1): " + lambda);
        }
        int n = returns.length();
        double h0 = initial;
        if (Double.isNaN(h0)) {
            int m = Math.min(n, 30);
            double s = 0;
            for (int i = 0; i < m; i++) {
                s += returns.get(i) * returns.get(i);
            }
            h0 = m == 0 ? Double.NaN : s / m;
        }
        double[] h = new double[n + 1];
        h[0] = h0;
        for (int t = 0; t < n; t++) {
            h[t + 1] = lambda * h[t] + (1.0 - lambda) * returns.get(t) * returns.get(t);
        }
        return h;
    }

    /** The {@code order}-th difference at {@code lag}: apply {@code y_t = x_t - x_{t-lag}} {@code order} times; {@code n - lag * order} values (none when the series is too short). */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n order) time, O(n) memory", accuracy = "one subtraction per value and pass: exact when the operands are within a factor of two")
    public static double[] difference(Vec x, int lag, int order) {
        if (lag < 1 || order < 0) {
            throw new IllegalArgumentException("lag must be at least 1 and order not negative: " + lag + ", " + order);
        }
        double[] a = x.toArray();
        int len = a.length;
        for (int o = 0; o < order; o++) {
            len = Math.max(0, len - lag);
            for (int i = 0; i < len; i++) {
                a[i] = a[i + lag] - a[i];
            }
        }
        return java.util.Arrays.copyOf(a, len);
    }

    private static void window(int n, int w) {
        if (w < 1 || w > n) {
            throw new IllegalArgumentException("the window must be between 1 and the series length " + n + ": " + w);
        }
    }

    /** The mean of every window of {@code w} consecutive values; the running sum is recomputed exactly every {@code w} steps, so rounding does not accumulate. Values must be finite. */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n) time, O(n) memory (the result)", accuracy = "within 2 w eps of the window's own mean relative to the largest value in it")
    public static double[] rollingMean(Vec x, int w) {
        window(x.length(), w);
        finite(x);
        int m = x.length() - w + 1;
        double[] out = new double[m];
        double sum = 0;
        for (int i = 0; i < m; i++) {
            if (i % w == 0) {
                sum = 0;
                for (int k = 0; k < w; k++) {
                    sum += x.get(i + k);
                }
            } else {
                sum += x.get(i + w - 1) - x.get(i - 1);
            }
            out[i] = sum / w;
        }
        return out;
    }

    /** The variance of every window of {@code w} values with divisor {@code w - ddof}, by the exact update of mean and sum of squares about the mean, recomputed from scratch every {@code w} steps. Values must be finite. */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n) time, O(n) memory (the result)", accuracy = "within 4 w eps of the two-pass variance of the window relative to the variance plus the squared mean change within it")
    public static double[] rollingVariance(Vec x, int w, int ddof) {
        window(x.length(), w);
        if (ddof < 0 || ddof >= w) {
            throw new IllegalArgumentException("ddof must be in [0, w): " + ddof);
        }
        finite(x);
        int m = x.length() - w + 1;
        double[] out = new double[m];
        double ref = 0; // deviations from the first value of the block are tracked, so a large level costs no digits
        double mean = 0;
        double m2 = 0;
        for (int i = 0; i < m; i++) {
            if (i % w == 0) {
                ref = x.get(i);
                mean = 0;
                for (int k = 0; k < w; k++) {
                    mean += x.get(i + k) - ref;
                }
                mean /= w;
                m2 = 0;
                for (int k = 0; k < w; k++) {
                    double d = x.get(i + k) - ref - mean;
                    m2 += d * d;
                }
            } else {
                double add = x.get(i + w - 1) - ref;
                double rem = x.get(i - 1) - ref;
                double nm = mean + (add - rem) / w;
                m2 += (add - rem) * (add - nm + rem - mean);
                mean = nm;
            }
            out[i] = Math.max(m2, 0.0) / (w - ddof);
        }
        return out;
    }

    /** The largest value of every window of {@code w} values (a monotone queue, each value enters and leaves once). Values must not be NaN. */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n) time, O(w) memory beyond the result", accuracy = "exact (values are selected, never computed)")
    public static double[] rollingMax(Vec x, int w) {
        return extreme(x, w, true);
    }

    /** The smallest value of every window of {@code w} values. Values must not be NaN. */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n) time, O(w) memory beyond the result", accuracy = "exact (values are selected, never computed)")
    public static double[] rollingMin(Vec x, int w) {
        return extreme(x, w, false);
    }

    private static double[] extreme(Vec x, int w, boolean max) {
        window(x.length(), w);
        for (int i = 0; i < x.length(); i++) {
            if (Double.isNaN(x.get(i))) {
                throw new IllegalArgumentException("the series has a NaN at index " + i);
            }
        }
        int m = x.length() - w + 1;
        double[] out = new double[m];
        ArrayDeque<Integer> q = new ArrayDeque<>();
        for (int i = 0; i < x.length(); i++) {
            while (!q.isEmpty() && (max ? x.get(q.peekLast()) <= x.get(i) : x.get(q.peekLast()) >= x.get(i))) {
                q.pollLast();
            }
            q.addLast(i);
            if (q.peekFirst() <= i - w) {
                q.pollFirst();
            }
            if (i >= w - 1) {
                out[i - w + 1] = x.get(q.peekFirst());
            }
        }
        return out;
    }

    private static double[] autocovariance(Vec x, int maxLag) {
        int n = x.length();
        if (maxLag < 0 || maxLag >= n) {
            throw new IllegalArgumentException("maxLag must be in [0, n): " + maxLag + " for " + n + " values");
        }
        double[] c = x.toArray();
        double m = 0;
        for (double v : c) {
            m += v;
        }
        m /= n;
        double corr = 0;
        for (double v : c) {
            corr += v - m;
        }
        m += corr / n;
        for (int i = 0; i < n; i++) {
            c[i] -= m;
        }
        double[] g = new double[maxLag + 1];
        for (int k = 0; k <= maxLag; k++) {
            double s = 0;
            for (int t = k; t < n; t++) {
                s += c[t] * c[t - k];
            }
            g[k] = s / n;
        }
        return g;
    }

    /** The sample autocorrelations at lags 0 to {@code maxLag} (lag 0 is 1): autocovariance with divisor {@code n} at every lag over the variance; all NaN for a constant series. */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n maxLag) time, O(n) memory", accuracy = "against an independent numpy computation on seeded data to 1e-12 absolute; the divisor n at every lag keeps the autocorrelation matrix positive semidefinite")
    public static double[] autocorrelation(Vec x, int maxLag) {
        double[] g = autocovariance(x, maxLag);
        double[] r = new double[g.length];
        for (int k = 0; k < r.length; k++) {
            r[k] = g[0] > 0 ? g[k] / g[0] : Double.NaN;
        }
        return r;
    }

    /** The partial autocorrelations at lags 0 to {@code maxLag} (lag 0 is 1) by the Durbin-Levinson recursion on the sample autocorrelations. */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n maxLag + maxLag^2) time, O(n) memory", accuracy = "against numpy solving each Yule-Walker system on seeded data to 1e-11 absolute")
    public static double[] partialAutocorrelation(Vec x, int maxLag) {
        double[] rho = autocorrelation(x, maxLag);
        double[] pacf = new double[maxLag + 1];
        pacf[0] = 1.0;
        double[] phi = new double[maxLag + 1];
        double[] prev = new double[maxLag + 1];
        for (int k = 1; k <= maxLag; k++) {
            double num = rho[k];
            double den = 1.0;
            for (int j = 1; j < k; j++) {
                num -= prev[j] * rho[k - j];
                den -= prev[j] * rho[j];
            }
            double a = num / den;
            phi[k] = a;
            for (int j = 1; j < k; j++) {
                phi[j] = prev[j] - a * prev[k - j];
            }
            pacf[k] = a;
            System.arraycopy(phi, 0, prev, 0, k + 1);
        }
        return pacf;
    }

    /**
     * Fits an autoregression of the given order by the Yule-Walker equations (Durbin-Levinson on the autocovariances with divisor
     * {@code n}), which always give a stationary model; the noise variance is {@code gamma_0 prod (1 - phi_kk^2)}. Fails in words for a constant series.
     */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n order + order^2) time, O(n) memory", accuracy = "against numpy solving the Yule-Walker system on seeded data to 1e-11 absolute; on 20000 simulated values the coefficients are within three standard errors of the generating ones")
    public static ArFit autoregression(Vec x, int order) {
        if (order < 1) {
            throw new IllegalArgumentException("the order must be at least 1: " + order);
        }
        double[] g = autocovariance(x, order);
        if (!(g[0] > 0)) {
            throw new MathException("the series is constant: there is nothing to fit");
        }
        double[] prev = new double[order + 1];
        double[] phi = new double[order + 1];
        double v = g[0];
        for (int k = 1; k <= order; k++) {
            double num = g[k];
            for (int j = 1; j < k; j++) {
                num -= prev[j] * g[k - j];
            }
            double a = num / v;
            phi[k] = a;
            for (int j = 1; j < k; j++) {
                phi[j] = prev[j] - a * prev[k - j];
            }
            v *= 1.0 - a * a;
            System.arraycopy(phi, 0, prev, 0, k + 1);
        }
        double mean = 0;
        for (int i = 0; i < x.length(); i++) {
            mean += x.get(i);
        }
        mean /= x.length();
        double c = 0;
        for (int i = 0; i < x.length(); i++) {
            c += x.get(i) - mean;
        }
        mean += c / x.length();
        double[] coef = new double[order];
        System.arraycopy(phi, 1, coef, 0, order);
        return new ArFit(mean, coef, v);
    }

    /**
     * The periodogram {@code |X_k|^2 / n} of the mean-removed series at frequencies {@code k / n} cycles per observation, {@code k = 0 ... n / 2},
     * by the FFT (any length). The variance of the series (divisor n) is {@code 1 / n} times the sum over all {@code n} frequencies (Parseval): twice each value for
     * {@code 1 <= k < n / 2} and once the value at {@code k = n / 2} of an even length. A cycle of period {@code P} observations shows as a peak at {@code k = n / P}.
     */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n log n) time, O(n) memory", accuracy = "FFT accuracy: 4 log2(n) eps relative to the total power; against numpy rfft on seeded data to 1e-12 relative")
    public static double[] periodogram(Vec x) {
        int n = x.length();
        if (n < 2) {
            throw new IllegalArgumentException("a periodogram needs at least 2 values: " + n);
        }
        finite(x);
        double[] re = x.toArray();
        double m = 0;
        for (double v : re) {
            m += v;
        }
        m /= n;
        for (int i = 0; i < n; i++) {
            re[i] -= m;
        }
        double[] im = new double[n];
        Fft.forward(re, im);
        double[] out = new double[n / 2 + 1];
        for (int k = 0; k < out.length; k++) {
            out[k] = (re[k] * re[k] + im[k] * im[k]) / n;
        }
        return out;
    }

    /** The period, in observations, of the strongest cycle: {@code n / k} for the largest periodogram value at {@code k >= 1} (the first on a tie). The resolution is the spacing of the {@code n / k}; NaN for fewer than 4 values. */
    @MathFunction(family = "Series", since = "0.1.0", complexity = "O(n log n) time, O(n) memory", accuracy = "exact for a cycle whose period divides n; otherwise within the frequency spacing 1 / n")
    public static double dominantPeriod(Vec x) {
        if (x.length() < 4) {
            return Double.NaN;
        }
        double[] p = periodogram(x);
        int best = 1;
        for (int k = 2; k < p.length; k++) {
            if (p[k] > p[best]) {
                best = k;
            }
        }
        return (double) x.length() / best;
    }

    private static void positivePrices(Vec p) {
        for (int i = 0; i < p.length(); i++) {
            double v = p.get(i);
            if (!(v > 0) || !Double.isFinite(v)) {
                throw new IllegalArgumentException("a return needs positive finite prices (index " + i + " is " + v + ")");
            }
        }
    }

    /** PREVIEW: Simple returns of a price series, {@code r[i] = p[i + 1] / p[i] - 1}: {@code n - 1} values (none for fewer than two prices). Prices must be positive and finite. */
    @MathFunction(family = "Series", since = "0.4.0", complexity = "O(n) time, O(n) memory (the result)",
            accuracy = "one subtraction and one division per value; against exact BigDecimal references to 1e-12 relative")
    public static double[] simpleReturns(Vec prices) {
        positivePrices(prices);
        double[] r = new double[Math.max(0, prices.length() - 1)];
        for (int i = 0; i < r.length; i++) {
            r[i] = (prices.get(i + 1) - prices.get(i)) / prices.get(i);
        }
        return r;
    }

    /** PREVIEW: Log returns of a price series, {@code r[i] = ln(p[i + 1] / p[i])}: {@code n - 1} values (none for fewer than two prices). Prices must be positive and finite. */
    @MathFunction(family = "Series", since = "0.4.0", complexity = "O(n) time, O(n) memory (the result)",
            accuracy = "log1p of the simple return while the two prices are within a factor of two, so small returns keep their digits; against exact BigDecimal references to 1e-12 relative")
    public static double[] logReturns(Vec prices) {
        positivePrices(prices);
        double[] r = new double[Math.max(0, prices.length() - 1)];
        for (int i = 0; i < r.length; i++) {
            double a = prices.get(i);
            double b = prices.get(i + 1);
            r[i] = b >= 0.5 * a && b <= 2.0 * a ? Math.log1p((b - a) / a) : Math.log(b / a);
        }
        return r;
    }

    /** A running compensated (Neumaier) sum; once the plain sum is not finite it is the value, so an infinity stays one and a NaN stays NaN. */
    private static final class Running {
        private double sum;
        private double carry;
        private double plain;

        double add(double v) {
            plain += v;
            double t = sum + v;
            carry += Math.abs(sum) >= Math.abs(v) ? (sum - t) + v : (v - t) + sum;
            sum = t;
            double r = sum + carry;
            return Double.isFinite(r) ? r : plain;
        }
    }

    /** PREVIEW: The running compensated sum {@code c_i = x_0 + ... + x_i}; a NaN makes every later value NaN. */
    @MathFunction(family = "Series", since = "0.4.0", complexity = "O(n) time, O(n) memory (the result)",
            accuracy = "Neumaier compensation: each value within a few units in the last place of the exact running sum unless the terms cancel heavily")
    public static double[] cumulativeSum(Vec x) {
        double[] out = new double[x.length()];
        Running s = new Running();
        for (int i = 0; i < out.length; i++) {
            out[i] = s.add(x.get(i));
        }
        return out;
    }

    /**
     * PREVIEW: The cumulative return of simple returns, {@code c_i = (1 + r_0) ... (1 + r_i) - 1}. A return of -1 ends at -1 for good; a return below -1
     * (met before that) is refused. Returns must be finite.
     */
    @MathFunction(family = "Series", since = "0.4.0", complexity = "O(n) time, O(n) memory (the result)",
            accuracy = "the compensated sum of log1p, then expm1: small returns keep their digits; against exact BigDecimal references to 1e-12 relative")
    public static double[] cumulativeReturns(Vec returns) {
        finite(returns);
        double[] out = new double[returns.length()];
        Running s = new Running();
        for (int i = 0; i < out.length; i++) {
            double r = returns.get(i);
            if (r == -1) {
                Arrays.fill(out, i, out.length, -1.0);
                return out;
            }
            if (r < -1) {
                throw new IllegalArgumentException("a simple return below -100% at index " + i + ": " + r);
            }
            out[i] = Math.expm1(s.add(Math.log1p(r)));
        }
        return out;
    }

    /**
     * PREVIEW: The drawdown of a series. With {@code absolute} false the values must be positive (a price, a wealth index) and
     * {@code dd_i = x_i / max(x_0 ... x_i) - 1}; with {@code absolute} true (any sign, a cumulative profit and loss) {@code dd_i = x_i - max(x_0 ... x_i)}.
     * The maximum drawdown is the most negative value (0 when there is none), with the indexes of its peak and trough (-1 when there is none; the
     * first on a tie). Values must be finite.
     */
    @MathFunction(family = "Series", since = "0.4.0", complexity = "O(n) time, O(n) memory (the result)",
            accuracy = "one subtraction and at most one division per value; against exact BigDecimal references to 1e-12 relative")
    public static Drawdown drawdown(Vec x, boolean absolute) {
        finite(x);
        int n = x.length();
        double[] dd = new double[n];
        double high = Double.NEGATIVE_INFINITY;
        double worst = 0;
        int highAt = -1;
        int peak = -1;
        int trough = -1;
        for (int i = 0; i < n; i++) {
            double v = x.get(i);
            if (!absolute && !(v > 0)) {
                throw new IllegalArgumentException("a relative drawdown needs positive values (index " + i + " is " + v + ")");
            }
            if (v > high) {
                high = v;
                highAt = i;
            }
            dd[i] = absolute ? v - high : (v - high) / high;
            if (dd[i] < worst) {
                worst = dd[i];
                peak = highAt;
                trough = i;
            }
        }
        return new Drawdown(dd, worst, peak, trough);
    }

    /**
     * PREVIEW: Resamples a series observed at times {@code t} (strictly increasing) onto the times {@code at}: {@link ResampleMethod#LINEAR} interpolates
     * between the observations, {@link ResampleMethod#PREVIOUS} carries the last observation at or before each time forward. Outside the observed
     * span (and with no observations) the value is NaN: nothing is invented.
     */
    @MathFunction(family = "Series", since = "0.4.0", complexity = "O(n + m log n) time for n observations and m new times, O(m) memory (the result)",
            accuracy = "exact at the observation times; between them one linear interpolation, against exact BigDecimal references to 1e-12 relative")
    public static double[] resample(Vec t, Vec values, Vec at, ResampleMethod method) {
        Objects.requireNonNull(method, "method");
        int n = t.length();
        if (values.length() != n) {
            throw new IllegalArgumentException("there are " + n + " times and " + values.length() + " values");
        }
        for (int i = 1; i < n; i++) {
            if (!(t.get(i) > t.get(i - 1))) {
                throw new IllegalArgumentException("the times must be strictly increasing (index " + i + ")");
            }
        }
        double[] out = new double[at.length()];
        for (int k = 0; k < out.length; k++) {
            double x = at.get(k);
            if (n == 0 || !(x >= t.get(0) && x <= t.get(n - 1))) {
                out[k] = Double.NaN;
                continue;
            }
            int lo = 0;
            int hi = n - 1;
            while (lo < hi) {
                int mid = (lo + hi + 1) >>> 1;
                if (t.get(mid) <= x) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            if (method == ResampleMethod.PREVIOUS || t.get(lo) == x || lo == n - 1) {
                out[k] = values.get(lo);
            } else {
                out[k] = values.get(lo) + (x - t.get(lo)) / (t.get(lo + 1) - t.get(lo)) * (values.get(lo + 1) - values.get(lo));
            }
        }
        return out;
    }
}
