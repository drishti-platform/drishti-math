/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.sim;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.linalg.Decompose;
import com.ash.drishtiplatform.math.linalg.SymmetricEigen;
import com.ash.drishtiplatform.math.random.RandomStream;
import com.ash.drishtiplatform.math.random.Sobol;

/**
 * Simulation building blocks on numbers: standard normal matrices from a stream, factor (PCA) draws, bootstrap resampling, Brownian paths
 * (sequential or bridge) and the exact transitions of two generic stochastic processes (geometric Brownian motion and a mean-reverting
 * Gaussian process). Every function takes the standard normals as a matrix, so a pseudo-random stream and a Sobol sequence
 * (a {@link Sobol} sequence mapped through the normal quantile) drive the same code.
 */
public final class Simulate {
    private Simulate() {
    }

    /** A {@code rows x cols} matrix of standard normal numbers, row by row, one stream number each. */
    @MathFunction(family = "Simulate", since = "0.1.0", complexity = "O(rows cols) time and memory", accuracy = "exact given the stream (the normal quantile of each uniform number)")
    public static Mat standardNormals(RandomStream stream, int rows, int cols) {
        if (rows < 0 || cols < 0 || (long) rows * cols > Integer.MAX_VALUE - 8) {
            throw new IllegalArgumentException("the matrix would be " + rows + " x " + cols);
        }
        double[] out = new double[rows * cols];
        stream.fillGaussian(out);
        return Mat.rowMajor(out, rows, cols);
    }

    /**
     * The loadings {@code A} (p x k) of the {@code k} largest principal components of a covariance matrix: column j is
     * {@code sqrt(lambda_j) v_j}, so {@code A A^T} is the covariance matrix restricted to those components, and {@code mean + A z} with
     * standard normal {@code z} (length k) has that covariance. The factor works for any positive semi-definite matrix, including
     * one of deficient rank, where a Cholesky factor does not exist.
     */
    @MathFunction(family = "Simulate", since = "0.1.0", complexity = "O(p^3) time, O(p^2) memory (Jacobi eigen decomposition)",
            accuracy = "A A^T reproduces the covariance matrix to 8 p eps ||C|| when all components are kept; tiny negative eigenvalues of rounding are treated as zero")
    public static Mat pcaLoadings(Mat covariance, int components) {
        int p = covariance.rows();
        if (components < 1 || components > p) {
            throw new IllegalArgumentException("the number of components must lie in 1.." + p + ": " + components);
        }
        SymmetricEigen e = Decompose.symmetricEigen(covariance);
        double[] w = e.values();
        Mat v = e.vectors();
        double[] out = new double[p * components];
        for (int j = 0; j < components; j++) {
            int src = p - 1 - j; // eigenvalues ascend
            double s = Math.sqrt(Math.max(w[src], 0.0));
            for (int i = 0; i < p; i++) {
                out[i * components + j] = s * v.get(i, src);
            }
        }
        return Mat.rowMajor(out, p, components);
    }

    /** Draws {@code mean + A z} for every row {@code z} of {@code normals} ({@code count x k}); the result is {@code count x p}. */
    @MathFunction(family = "Simulate", since = "0.1.0", complexity = "O(count p k) time, O(count p) memory", accuracy = "exact (left to right sums)")
    public static Mat factorDraws(Mat normals, Vec mean, Mat loadings) {
        int p = mean.length();
        int k = loadings.cols();
        if (loadings.rows() != p || normals.cols() != k) {
            throw new MathException("loadings are " + loadings.rows() + " x " + k + ", the mean has " + p + " values and the normals have " + normals.cols() + " columns");
        }
        int n = normals.rows();
        double[] out = new double[n * p];
        for (int r = 0; r < n; r++) {
            for (int i = 0; i < p; i++) {
                double s = 0;
                for (int j = 0; j < k; j++) {
                    s += loadings.get(i, j) * normals.get(r, j);
                }
                out[r * p + i] = mean.get(i) + s;
            }
        }
        return Mat.rowMajor(out, n, p);
    }

    /**
     * Bootstrap indices into a sample of {@code n}: {@code count} indices drawn with replacement, one stream number each
     * ({@code floor(u n)}). With {@code blockLength > 1} the circular block bootstrap: blocks of consecutive indices (wrapping around the
     * end) starting at uniformly drawn positions, the last block cut to fit, which keeps the serial dependence of a time series.
     */
    @MathFunction(family = "Simulate", since = "0.1.0", complexity = "O(count) time and memory",
            accuracy = "exact given the stream; the index floor(u n) has probability within 2^-53 n of 1/n")
    public static int[] resampleIndices(RandomStream stream, int n, int count, int blockLength) {
        if (n < 1 || count < 0 || blockLength < 1) {
            throw new IllegalArgumentException("need n >= 1, count >= 0 and blockLength >= 1: " + n + ", " + count + ", " + blockLength);
        }
        int[] out = new int[count];
        for (int i = 0; i < count; ) {
            int start = (int) (stream.nextDouble() * n);
            for (int k = 0; k < blockLength && i < count; k++, i++) {
                out[i] = (start + k) % n;
            }
        }
        return out;
    }

    /** The values of {@code data} at {@link #resampleIndices} drawn from the stream: one resample of {@code count} values. */
    @MathFunction(family = "Simulate", since = "0.1.0", complexity = "O(count) time and memory", accuracy = "exact given the stream")
    public static double[] resample(Vec data, RandomStream stream, int count, int blockLength) {
        int[] idx = resampleIndices(stream, data.length(), count, blockLength);
        double[] out = new double[count];
        for (int i = 0; i < count; i++) {
            out[i] = data.get(idx[i]);
        }
        return out;
    }

    /**
     * Standard Brownian motion on the grid {@code 0 < t_1 < ... < t_m} from standard normals: row {@code r} of {@code normals}
     * ({@code paths x m}) gives the path {@code W(t_1) ... W(t_m)} of row {@code r} of the result, with {@code W(0) = 0}. The two orders
     * give paths of the same distribution ({@code cov(W(s), W(t)) = min(s, t)}) from different numbers; see {@link PathOrder}.
     */
    @MathFunction(family = "Simulate", since = "0.1.0", complexity = "O(paths m) time and memory",
            accuracy = "the covariance of the paths given by the unit normals is min(s, t) to 4 eps, in both orders (tested exactly)")
    public static Mat brownianPaths(Mat normals, Vec times, PathOrder order) {
        int m = times.length();
        if (normals.cols() != m) {
            throw new MathException("the normals have " + normals.cols() + " columns for " + m + " times");
        }
        double[] t = new double[m + 1];
        for (int i = 0; i < m; i++) {
            t[i + 1] = times.get(i);
            if (!(t[i + 1] > t[i]) || !Double.isFinite(t[i + 1])) {
                throw new MathException("the times must be finite, positive and strictly increasing (time " + i + " is " + t[i + 1] + ")");
            }
        }
        int paths = normals.rows();
        double[] out = new double[paths * m];
        if (order == PathOrder.SEQUENTIAL) {
            double[] sd = new double[m];
            for (int i = 0; i < m; i++) {
                sd[i] = Math.sqrt(t[i + 1] - t[i]);
            }
            for (int r = 0; r < paths; r++) {
                double w = 0;
                for (int i = 0; i < m; i++) {
                    w += sd[i] * normals.get(r, i);
                    out[r * m + i] = w;
                }
            }
        } else {
            int[][] plan = bridgePlan(m);
            double[] w = new double[m + 1];
            for (int r = 0; r < paths; r++) {
                w[0] = 0;
                w[m] = Math.sqrt(t[m]) * normals.get(r, 0);
                for (int k = 1; k < plan.length; k++) {
                    int l = plan[k][0];
                    int mid = plan[k][1];
                    int rt = plan[k][2];
                    double span = t[rt] - t[l];
                    double mean = ((t[rt] - t[mid]) * w[l] + (t[mid] - t[l]) * w[rt]) / span;
                    w[mid] = mean + Math.sqrt((t[mid] - t[l]) * (t[rt] - t[mid]) / span) * normals.get(r, k);
                }
                System.arraycopy(w, 1, out, r * m, m);
            }
        }
        return Mat.rowMajor(out, paths, m);
    }

    /** The bisection order of a bridge over indices {@code 0..m}: row k is {@code {left, middle, right}} for the k-th normal (row 0 is the endpoint {@code {0, m, m}}). */
    private static int[][] bridgePlan(int m) {
        int[][] plan = new int[m][];
        plan[0] = new int[] {0, m, m};
        int[] ql = new int[2 * m + 2];
        int[] qr = new int[2 * m + 2];
        int head = 0;
        int tail = 0;
        ql[tail] = 0;
        qr[tail++] = m;
        int k = 1;
        while (head < tail) {
            int l = ql[head];
            int r = qr[head++];
            if (r - l < 2) {
                continue;
            }
            int mid = (l + r) >>> 1;
            plan[k++] = new int[] {l, mid, r};
            ql[tail] = l;
            qr[tail++] = mid;
            ql[tail] = mid;
            qr[tail++] = r;
        }
        return plan;
    }

    /**
     * Geometric Brownian motion {@code dS = mu S dt + sigma S dW} sampled exactly at the times: {@code S(t) = s0 exp((mu - sigma^2/2) t + sigma W(t))}
     * with the Brownian paths of {@link #brownianPaths}. No time-stepping error at any grid.
     */
    @MathFunction(family = "Simulate", since = "0.1.0", complexity = "O(paths m) time and memory",
            accuracy = "exact transition: E[S(t)] = s0 e^(mu t) and Var[ln S(t)] = sigma^2 t hold for the quantiles of the generating normals (tested against the closed forms)")
    public static Mat geometricBrownianPaths(Mat normals, Vec times, double s0, double drift, double volatility, PathOrder order) {
        if (!(s0 > 0) || volatility < 0 || !Double.isFinite(drift) || !Double.isFinite(volatility)) {
            throw new IllegalArgumentException("need s0 > 0, a finite drift and a non-negative volatility");
        }
        Mat w = brownianPaths(normals, times, order);
        int m = times.length();
        double[] out = new double[w.rows() * m];
        for (int r = 0; r < w.rows(); r++) {
            for (int i = 0; i < m; i++) {
                double t = times.get(i);
                out[r * m + i] = s0 * Math.exp((drift - 0.5 * volatility * volatility) * t + volatility * w.get(r, i));
            }
        }
        return Mat.rowMajor(out, w.rows(), m);
    }

    /**
     * The mean-reverting Gaussian process {@code dX = a (m(t) - X) dt + sigma dW} (Ornstein-Uhlenbeck; with a time-dependent level it is
     * the Vasicek and Hull-White form) sampled exactly at the times, with the level {@code m} constant on each step:
     * {@code X(t_{i+1}) = m_i + (X(t_i) - m_i) e^(-a dt) + sigma sqrt((1 - e^(-2 a dt)) / (2 a)) z}. {@code levels} holds one level per
     * step (the level in force from {@code t_i} to {@code t_{i+1}}, {@code t_0 = 0}). With speed {@code a = 0} it is Brownian motion whose drift is the level.
     */
    @MathFunction(family = "Simulate", since = "0.1.0", complexity = "O(paths m) time and memory",
            accuracy = "exact transition: mean and variance of every step equal the closed forms (tested); one-step variance computed with expm1 for small a dt")
    public static Mat meanRevertingPaths(Mat normals, Vec times, double x0, double speed, Vec levels, double volatility) {
        int m = times.length();
        if (normals.cols() != m || levels.length() != m) {
            throw new MathException("the normals have " + normals.cols() + " columns, there are " + m + " times and " + levels.length() + " levels");
        }
        if (!(speed >= 0) || volatility < 0 || !Double.isFinite(x0) || !Double.isFinite(volatility)) {
            throw new IllegalArgumentException("need speed >= 0, volatility >= 0 and a finite start");
        }
        double[] decay = new double[m];
        double[] sd = new double[m];
        double prev = 0;
        for (int i = 0; i < m; i++) {
            double t = times.get(i);
            if (!(t > prev) || !Double.isFinite(t)) {
                throw new MathException("the times must be finite, positive and strictly increasing (time " + i + " is " + t + ")");
            }
            double dt = t - prev;
            decay[i] = Math.exp(-speed * dt);
            sd[i] = volatility * (speed == 0 ? Math.sqrt(dt) : Math.sqrt(-Math.expm1(-2 * speed * dt) / (2 * speed)));
            prev = t;
        }
        int paths = normals.rows();
        double[] out = new double[paths * m];
        for (int r = 0; r < paths; r++) {
            double x = x0;
            for (int i = 0; i < m; i++) {
                double level = levels.get(i);
                x = speed == 0 ? x + level * (i == 0 ? times.get(0) : times.get(i) - times.get(i - 1)) + sd[i] * normals.get(r, i)
                        : level + (x - level) * decay[i] + sd[i] * normals.get(r, i);
                out[r * m + i] = x;
            }
        }
        return Mat.rowMajor(out, paths, m);
    }
}
