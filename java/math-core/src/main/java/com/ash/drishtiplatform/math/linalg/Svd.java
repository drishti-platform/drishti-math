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
 * The thin singular value decomposition {@code A = U diag(s) V^T} of an {@code m x n} matrix by the one-sided Jacobi (Hestenes) method:
 * with {@code k = min(m, n)}, U is {@code m x k}, V is {@code n x k}, the singular values {@code s} are non-negative and descending.
 * Columns of U that belong to a zero singular value are zero vectors (they are not needed to rebuild A). One-sided Jacobi is chosen because
 * it computes small singular values to high relative accuracy.
 */
public final class Svd {
    private static final int MAX_SWEEPS = 60;
    private final double[] u;
    private final double[] s;
    private final double[] v;
    private final int m;
    private final int n;

    private Svd(double[] u, double[] s, double[] v, int m, int n) {
        this.u = u;
        this.s = s;
        this.v = v;
        this.m = m;
        this.n = n;
    }

    /** The singular values, descending. */
    public double[] values() {
        return s.clone();
    }

    /** U as an {@code m x k} row-major view. */
    public Mat u() {
        return Mat.rowMajor(u.clone(), m, s.length);
    }

    /** V (not its transpose) as an {@code n x k} row-major view. */
    public Mat v() {
        return Mat.rowMajor(v.clone(), n, s.length);
    }

    /** The 2-norm condition number {@code s_max / s_min}; positive infinity when the smallest singular value is zero. */
    public double condition() {
        if (s.length == 0) {
            return 1.0;
        }
        double lo = s[s.length - 1];
        return lo == 0.0 ? Double.POSITIVE_INFINITY : s[0] / lo;
    }

    /** The numerical rank: the number of singular values above {@code max(m, n) * eps * s_max}. */
    public int rank() {
        return rank(Math.max(m, n) * Math.ulp(1.0) / 2 * (s.length == 0 ? 0.0 : s[0]));
    }

    /** The number of singular values strictly above {@code tolerance}. */
    public int rank(double tolerance) {
        int r = 0;
        while (r < s.length && s[r] > tolerance) {
            r++;
        }
        return r;
    }

    /**
     * The minimum-norm least squares solution {@code x = V diag(1/s) U^T b} using the singular values above {@code tolerance} only, so a rank
     * deficient or ill-conditioned system has a stable answer.
     */
    public double[] solve(Vec b, double tolerance) {
        if (b.length() != m) {
            throw new IllegalArgumentException("b has " + b.length() + " values, the matrix has " + m + " rows");
        }
        int k = s.length;
        double[] x = new double[n];
        for (int j = 0; j < rank(tolerance); j++) {
            double c = 0.0;
            for (int i = 0; i < m; i++) {
                c += u[i * k + j] * b.get(i);
            }
            c /= s[j];
            for (int i = 0; i < n; i++) {
                x[i] += c * v[i * k + j];
            }
        }
        return x;
    }

    static Svd factor(Mat a) {
        if (a.rows() < a.cols()) {
            Svd t = factor(a.transpose());
            return new Svd(t.v, t.s, t.u, a.rows(), a.cols());
        }
        int m = a.rows();
        int n = a.cols();
        // columns of the working matrix W (copy of A) are rotated until pairwise orthogonal; V accumulates the rotations
        double[][] w = new double[n][m];
        double[][] v = new double[n][n];
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < m; i++) {
                double x = a.get(i, j);
                if (Double.isNaN(x) || Double.isInfinite(x)) {
                    throw new MathException("the matrix holds a NaN or an infinite value at (" + i + ", " + j + ")");
                }
                w[j][i] = x;
            }
            v[j][j] = 1.0;
        }
        double eps = Math.ulp(1.0) / 2;
        double fro = 0.0;
        for (int j = 0; j < n; j++) {
            double c = Reduce.norm2(Vec.of(w[j]));
            fro += c * c;
        }
        double negligible = eps * Math.sqrt(fro); // a column this short is rounding noise
        // de Rijk / Demmel-Veselic stopping rule: columns count as orthogonal at a relative cosine of sqrt(m) u, because the computed dot
        // product itself carries an error of that order; a tighter test (a bare u) can chase rounding noise and never be met
        double tol = Math.sqrt(m) * eps;
        int sweep = 0;
        for (; sweep < MAX_SWEEPS; sweep++) {
            boolean rotated = false;
            for (int p = 0; p < n - 1; p++) {
                for (int q = p + 1; q < n; q++) {
                    double alpha = Reduce.dot(Vec.of(w[p]), Vec.of(w[p]));
                    double beta = Reduce.dot(Vec.of(w[q]), Vec.of(w[q]));
                    double gamma = Reduce.dot(Vec.of(w[p]), Vec.of(w[q]));
                    if (gamma == 0.0 || alpha <= negligible * negligible || beta <= negligible * negligible || Math.abs(gamma) <= tol * Math.sqrt(alpha * beta)) {
                        continue;
                    }
                    rotated = true;
                    double zeta = (beta - alpha) / (2.0 * gamma);
                    double t = Math.signum(zeta == 0.0 ? 1.0 : zeta) / (Math.abs(zeta) + Math.sqrt(1.0 + zeta * zeta));
                    double c = 1.0 / Math.sqrt(1.0 + t * t);
                    double sn = c * t;
                    for (int i = 0; i < m; i++) {
                        double wp = w[p][i];
                        double wq = w[q][i];
                        w[p][i] = c * wp - sn * wq;
                        w[q][i] = sn * wp + c * wq;
                    }
                    for (int i = 0; i < n; i++) {
                        double vp = v[p][i];
                        double vq = v[q][i];
                        v[p][i] = c * vp - sn * vq;
                        v[q][i] = sn * vp + c * vq;
                    }
                }
            }
            if (!rotated) {
                break;
            }
        }
        if (sweep == MAX_SWEEPS) {
            throw new MathException("the one-sided Jacobi iteration did not converge in " + MAX_SWEEPS + " sweeps");
        }
        double[] norms = new double[n];
        Integer[] order = new Integer[n];
        for (int j = 0; j < n; j++) {
            norms[j] = Reduce.norm2(Vec.of(w[j]));
            order[j] = j;
        }
        java.util.Arrays.sort(order, (x, y) -> {
            int c = Double.compare(norms[y], norms[x]);
            return c != 0 ? c : Integer.compare(x, y);
        });
        double[] us = new double[m * n];
        double[] vs = new double[n * n];
        double[] ss = new double[n];
        for (int k = 0; k < n; k++) {
            int j = order[k];
            ss[k] = norms[j];
            for (int i = 0; i < m; i++) {
                us[i * n + k] = norms[j] == 0.0 ? 0.0 : w[j][i] / norms[j];
            }
            for (int i = 0; i < n; i++) {
                vs[i * n + k] = v[j][i];
            }
        }
        return new Svd(us, ss, vs, m, n);
    }
}
