/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;

/**
 * The LU factorisation with partial (row) pivoting, {@code P A = L U}: L unit lower triangular, U upper triangular, P a row permutation.
 * Exactly singular matrices (a pivot that is exactly zero) are reported by {@link #isSingular()}; nearly singular ones are not detected here.
 */
public final class Lu {
    private final double[] lu;
    private final int[] perm;
    private final int sign;
    private final int n;
    private final boolean singular;

    Lu(double[] lu, int[] perm, int sign, int n, boolean singular) {
        this.lu = lu;
        this.perm = perm;
        this.sign = sign;
        this.n = n;
        this.singular = singular;
    }

    /** The order of the matrix. */
    public int order() {
        return n;
    }

    /** True when a pivot was exactly zero. */
    public boolean isSingular() {
        return singular;
    }

    /** L (below the diagonal, unit diagonal implied) and U (on and above it) in one row-major view. */
    public Mat packed() {
        return Mat.rowMajor(lu, n, n);
    }

    /** Row {@code i} of the permuted matrix is row {@code permutation()[i]} of A. */
    public int[] permutation() {
        return perm.clone();
    }

    /** The determinant of A: the sign of the permutation times the product of the diagonal of U (zero when singular). */
    public double determinant() {
        if (singular) {
            return 0.0;
        }
        double d = sign;
        for (int i = 0; i < n; i++) {
            d *= lu[i * n + i];
        }
        return d;
    }

    /** Solves {@code A x = b}; fails in words when the matrix is exactly singular. */
    public double[] solve(Vec b) {
        if (b.length() != n) {
            throw new IllegalArgumentException("b has " + b.length() + " values, the matrix has order " + n);
        }
        if (singular) {
            throw new MathException("the matrix is singular: a pivot is exactly zero");
        }
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            double s = b.get(perm[i]);
            for (int k = 0; k < i; k++) {
                s -= lu[i * n + k] * x[k];
            }
            x[i] = s;
        }
        for (int i = n - 1; i >= 0; i--) {
            double s = x[i];
            for (int k = i + 1; k < n; k++) {
                s -= lu[i * n + k] * x[k];
            }
            x[i] = s / lu[i * n + i];
        }
        return x;
    }

    static Lu factor(Mat a) {
        int n = a.rows();
        if (a.cols() != n) {
            throw new IllegalArgumentException("the matrix must be square, it is " + n + " x " + a.cols());
        }
        double[] m = a.toRowMajorArray();
        int[] perm = new int[n];
        for (int i = 0; i < n; i++) {
            perm[i] = i;
        }
        int sign = 1;
        boolean singular = false;
        for (int k = 0; k < n; k++) {
            int p = k;
            double best = Math.abs(m[k * n + k]);
            for (int i = k + 1; i < n; i++) {
                double v = Math.abs(m[i * n + k]);
                if (v > best) {
                    best = v;
                    p = i;
                }
            }
            if (p != k) {
                for (int j = 0; j < n; j++) {
                    double t = m[k * n + j];
                    m[k * n + j] = m[p * n + j];
                    m[p * n + j] = t;
                }
                int t = perm[k];
                perm[k] = perm[p];
                perm[p] = t;
                sign = -sign;
            }
            double pivot = m[k * n + k];
            if (pivot == 0.0) {
                singular = true;
                continue;
            }
            for (int i = k + 1; i < n; i++) {
                double f = m[i * n + k] / pivot;
                m[i * n + k] = f;
                for (int j = k + 1; j < n; j++) {
                    m[i * n + j] -= f * m[k * n + j];
                }
            }
        }
        return new Lu(m, perm, sign, n, singular);
    }
}
