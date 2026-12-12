/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Mat;

/**
 * The eigen decomposition {@code A = V diag(w) V^T} of a symmetric matrix by the cyclic Jacobi method: eigenvalues ascending, eigenvectors the
 * columns of V (orthonormal). Jacobi is chosen for its accuracy (small eigenvalues keep their relative accuracy for well-scaled matrices)
 * and its simplicity; it costs a few more flops than tridiagonal QL.
 */
public final class SymmetricEigen {
    private final double[] w;
    private final double[] v;
    private final int n;
    private final int sweeps;

    private SymmetricEigen(double[] w, double[] v, int n, int sweeps) {
        this.w = w;
        this.v = v;
        this.n = n;
        this.sweeps = sweeps;
    }

    /** The order of the matrix. */
    public int order() {
        return n;
    }

    /** The eigenvalues in ascending order. */
    public double[] values() {
        return w.clone();
    }

    /** The eigenvectors as the columns of an {@code n x n} row-major view, in the order of {@link #values()}. */
    public Mat vectors() {
        return Mat.rowMajor(v.clone(), n, n);
    }

    /** The number of sweeps the iteration needed (a diagnostic; typically 6 to 10). */
    public int sweeps() {
        return sweeps;
    }

    static SymmetricEigen factor(Mat a) {
        int n = a.rows();
        if (a.cols() != n) {
            throw new IllegalArgumentException("the matrix must be square, it is " + n + " x " + a.cols());
        }
        double[] s = new double[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= i; j++) {
                double x = a.get(i, j);
                if (Double.isNaN(x) || Double.isInfinite(x)) {
                    throw new MathException("the matrix holds a NaN or an infinite value at (" + i + ", " + j + ")");
                }
                s[i * n + j] = x;
                s[j * n + i] = x;
            }
        }
        double[] v = new double[n * n];
        for (int i = 0; i < n; i++) {
            v[i * n + i] = 1.0;
        }
        double eps = Math.ulp(1.0) / 2;
        int sweep = 0;
        for (; sweep < 60; sweep++) {
            boolean rotated = false;
            for (int p = 0; p < n - 1; p++) {
                for (int q = p + 1; q < n; q++) {
                    rotated |= rotate(s, v, n, p, q, eps);
                }
            }
            if (!rotated) {
                break;
            }
        }
        if (sweep == 60) {
            throw new MathException("the Jacobi iteration did not converge in 60 sweeps");
        }
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        java.util.Arrays.sort(order, (x, y) -> {
            int c = Double.compare(s[x * n + x], s[y * n + y]);
            return c != 0 ? c : Integer.compare(x, y);
        });
        double[] w = new double[n];
        double[] vs = new double[n * n];
        for (int k = 0; k < n; k++) {
            int src = order[k];
            w[k] = s[src * n + src];
            for (int i = 0; i < n; i++) {
                vs[i * n + k] = v[i * n + src];
            }
        }
        return new SymmetricEigen(w, vs, n, sweep);
    }

    /** One Jacobi rotation that zeroes {@code s[p][q]}, applied to S (both sides) and accumulated in V. */
    private static boolean rotate(double[] s, double[] v, int n, int p, int q, double eps) {
        double apq = s[p * n + q];
        if (Math.abs(apq) <= eps * Math.sqrt(Math.abs(s[p * n + p]) * Math.abs(s[q * n + q]))) {
            s[p * n + q] = 0.0;
            s[q * n + p] = 0.0;
            return false;
        }
        double theta = (s[q * n + q] - s[p * n + p]) / (2.0 * apq);
        double t = Math.signum(theta == 0.0 ? 1.0 : theta) / (Math.abs(theta) + Math.sqrt(theta * theta + 1.0));
        if (Double.isInfinite(theta)) {
            t = 0.0;
        }
        double c = 1.0 / Math.sqrt(t * t + 1.0);
        double sn = t * c;
        for (int k = 0; k < n; k++) {
            double skp = s[k * n + p];
            double skq = s[k * n + q];
            s[k * n + p] = c * skp - sn * skq;
            s[k * n + q] = sn * skp + c * skq;
        }
        for (int k = 0; k < n; k++) {
            double spk = s[p * n + k];
            double sqk = s[q * n + k];
            s[p * n + k] = c * spk - sn * sqk;
            s[q * n + k] = sn * spk + c * sqk;
        }
        s[p * n + q] = 0.0;
        s[q * n + p] = 0.0;
        for (int k = 0; k < n; k++) {
            double vkp = v[k * n + p];
            double vkq = v[k * n + q];
            v[k * n + p] = c * vkp - sn * vkq;
            v[k * n + q] = sn * vkp + c * vkq;
        }
        return true;
    }
}
