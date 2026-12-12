/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;

/** The Cholesky factor {@code L} (lower triangular, positive diagonal) of a symmetric positive definite matrix, {@code A = L * L^T}. */
public final class Cholesky {
    private final double[] l;
    private final int n;

    Cholesky(double[] l, int n) {
        this.l = l;
        this.n = n;
    }

    /** The order of the matrix. */
    public int order() {
        return n;
    }

    /** The factor L as a row-major view (the strict upper triangle is zero). */
    public Mat l() {
        return Mat.rowMajor(l, n, n);
    }

    /** The natural logarithm of the determinant of A, {@code 2 * sum log L[i][i]}. */
    public double logDeterminant() {
        double s = 0.0;
        for (int i = 0; i < n; i++) {
            s += Math.log(l[i * n + i]);
        }
        return 2.0 * s;
    }

    /** Solves {@code A x = b} by a forward and a backward substitution, each summing left to right. */
    public double[] solve(Vec b) {
        if (b.length() != n) {
            throw new IllegalArgumentException("b has " + b.length() + " values, the matrix has order " + n);
        }
        double[] y = b.toArray();
        for (int i = 0; i < n; i++) {
            double s = y[i];
            for (int k = 0; k < i; k++) {
                s -= l[i * n + k] * y[k];
            }
            y[i] = s / l[i * n + i];
        }
        for (int i = n - 1; i >= 0; i--) {
            double s = y[i];
            for (int k = i + 1; k < n; k++) {
                s -= l[k * n + i] * y[k];
            }
            y[i] = s / l[i * n + i];
        }
        return y;
    }

    static Cholesky factor(Mat a) {
        int n = a.rows();
        if (a.cols() != n) {
            throw new IllegalArgumentException("the matrix must be square, it is " + n + " x " + a.cols());
        }
        double[] l = new double[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= i; j++) {
                double s = com.ash.drishtiplatform.math.core.Reduce.dot(Vec.of(l, i * n, j, 1), Vec.of(l, j * n, j, 1));
                double v = a.get(i, j) - s;
                if (j < i) {
                    l[i * n + j] = v / l[j * n + j];
                } else {
                    if (!(v > 0.0)) {
                        throw new MathException("the matrix is not positive definite: the pivot of row " + i + " is " + v);
                    }
                    l[i * n + i] = Math.sqrt(v);
                }
            }
        }
        return new Cholesky(l, n);
    }
}
