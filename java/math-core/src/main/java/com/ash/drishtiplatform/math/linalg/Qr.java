/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;

/**
 * The QR factorisation {@code A = Q R} of an {@code m x n} matrix by Householder reflections. {@code Q} is {@code m x k} with orthonormal
 * columns and {@code R} is {@code k x n} upper triangular, {@code k = min(m, n)} (the thin form). Q is never formed unless asked: it is kept as
 * the reflections, and {@link #applyQt} and {@link #leastSquares} use them directly.
 */
public final class Qr {
    private final double[] qr;
    private final double[] tau;
    private final int m;
    private final int n;

    private Qr(double[] qr, double[] tau, int m, int n) {
        this.qr = qr;
        this.tau = tau;
        this.m = m;
        this.n = n;
    }

    /** Number of rows of A. */
    public int rows() {
        return m;
    }

    /** Number of columns of A. */
    public int cols() {
        return n;
    }

    /** The factor R as a {@code k x n} row-major view (zero below the diagonal). */
    public Mat r() {
        int k = Math.min(m, n);
        double[] r = new double[k * n];
        for (int i = 0; i < k; i++) {
            for (int j = i; j < n; j++) {
                r[i * n + j] = qr[i * n + j];
            }
        }
        return Mat.rowMajor(r, k, n);
    }

    /** The thin factor Q as an {@code m x k} row-major view, formed by applying the reflections to the first k columns of the identity. */
    public Mat q() {
        int k = Math.min(m, n);
        double[] q = new double[m * k];
        for (int j = 0; j < k; j++) {
            double[] e = new double[m];
            e[j] = 1.0;
            applyQ(e);
            for (int i = 0; i < m; i++) {
                q[i * k + j] = e[i];
            }
        }
        return Mat.rowMajor(q, m, k);
    }

    /** {@code Q^T b} for a vector of length m, as a new array of length m (the full orthogonal factor). */
    public double[] applyQt(Vec b) {
        if (b.length() != m) {
            throw new IllegalArgumentException("b has " + b.length() + " values, the matrix has " + m + " rows");
        }
        double[] y = b.toArray();
        for (int k = 0; k < Math.min(m, n); k++) {
            reflect(k, y);
        }
        return y;
    }

    private void applyQ(double[] y) {
        for (int k = Math.min(m, n) - 1; k >= 0; k--) {
            reflect(k, y);
        }
    }

    /** y := (I - tau v v^T) y with v = (0..0, 1, qr[k+1..m-1][k]). A reflection is its own transpose and inverse. */
    private void reflect(int k, double[] y) {
        if (tau[k] == 0.0) {
            return;
        }
        double s = y[k];
        for (int i = k + 1; i < m; i++) {
            s += qr[i * n + k] * y[i];
        }
        s *= tau[k];
        y[k] -= s;
        for (int i = k + 1; i < m; i++) {
            y[i] -= s * qr[i * n + k];
        }
    }

    /**
     * The minimum of {@code ||A x - b||_2} for {@code m >= n}: {@code R x = (Q^T b)[0..n)} by back substitution. Fails in words when R has a
     * diagonal element not above {@code m eps ||R||_F} (rank deficient to working precision).
     */
    public LeastSquares leastSquares(Vec b) {
        if (m < n) {
            throw new IllegalArgumentException("least squares needs at least as many rows as columns, the matrix is " + m + " x " + n);
        }
        double[] c = applyQt(b);
        double big = 0.0;
        for (int i = 0; i < n; i++) {
            for (int j = i; j < n; j++) {
                big += qr[i * n + j] * qr[i * n + j];
            }
        }
        big = Math.sqrt(big);
        double[] x = new double[n];
        for (int i = n - 1; i >= 0; i--) {
            double d = qr[i * n + i];
            if (!(Math.abs(d) > m * Math.ulp(1.0) * big)) {
                throw new MathException("the matrix is rank deficient: the diagonal element R[" + i + "][" + i + "] is " + d
                        + " against ||R||_F = " + big);
            }
            double s = c[i];
            for (int j = i + 1; j < n; j++) {
                s -= qr[i * n + j] * x[j];
            }
            x[i] = s / d;
        }
        double rn = m > n ? Reduce.norm2(Vec.of(c, n, m - n, 1)) : 0.0;
        return new LeastSquares(x, rn);
    }

    static Qr factor(Mat a) {
        int m = a.rows();
        int n = a.cols();
        double[] qr = a.toRowMajorArray();
        int k = Math.min(m, n);
        double[] tau = new double[k];
        for (int c = 0; c < k; c++) {
            double norm = Reduce.norm2(Vec.of(qr, c * n + c, m - c, n));
            if (Double.isNaN(norm) || Double.isInfinite(norm)) {
                throw new MathException("the matrix holds a NaN or an infinite value in column " + c);
            }
            if (norm == 0.0) {
                continue;
            }
            double alpha = qr[c * n + c];
            double beta = alpha >= 0 ? -norm : norm;
            double v0 = alpha - beta;
            for (int i = c + 1; i < m; i++) {
                qr[i * n + c] /= v0;
            }
            tau[c] = (beta - alpha) / beta;
            qr[c * n + c] = beta;
            for (int j = c + 1; j < n; j++) {
                double s = qr[c * n + j];
                for (int i = c + 1; i < m; i++) {
                    s += qr[i * n + c] * qr[i * n + j];
                }
                s *= tau[c];
                qr[c * n + j] -= s;
                for (int i = c + 1; i < m; i++) {
                    qr[i * n + j] -= s * qr[i * n + c];
                }
            }
        }
        return new Qr(qr, tau, m, n);
    }
}
