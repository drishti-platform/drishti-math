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
 * The Cholesky factorisation with complete pivoting of a symmetric positive semi-definite matrix: {@code P A P^T = L L^T} where L is
 * {@code n x r} lower trapezoidal and {@code r} is the numerical rank. Unlike {@link Cholesky} it accepts singular matrices, and it
 * stops at the rank instead of failing. Rows of {@code L L^T} are in the pivoted order given by {@link #permutation()}.
 */
public final class PivotedCholesky {
    private final double[] l;
    private final int[] perm;
    private final int n;
    private final int rank;

    private PivotedCholesky(double[] l, int[] perm, int n, int rank) {
        this.l = l;
        this.perm = perm;
        this.n = n;
        this.rank = rank;
    }

    /** The numerical rank r. */
    public int rank() {
        return rank;
    }

    /** Pivoted row {@code i} of {@code L} belongs to row {@code permutation()[i]} of A. */
    public int[] permutation() {
        return perm.clone();
    }

    /** The factor L as an {@code n x rank} row-major view (zero above the diagonal). */
    public Mat l() {
        return Mat.rowMajor(l.clone(), n, rank);
    }

    /**
     * Multiplies {@code L z} for a vector z of length {@code rank} and returns the result in the order of A (the pivoting undone): the way a
     * correlated draw is made from independent normals when A is a covariance matrix that is only semi-definite.
     */
    public double[] times(Vec z) {
        if (z.length() != rank) {
            throw new IllegalArgumentException("z has " + z.length() + " values, the rank is " + rank);
        }
        double[] r = new double[n];
        for (int i = 0; i < n; i++) {
            r[perm[i]] = rank == 0 ? 0.0 : Reduce.dot(Vec.of(l, i * rank, Math.min(i + 1, rank), 1), z.slice(0, Math.min(i + 1, rank)));
        }
        return r;
    }

    static PivotedCholesky factor(Mat a, double tolerance) {
        int n = a.rows();
        if (a.cols() != n) {
            throw new IllegalArgumentException("the matrix must be square, it is " + n + " x " + a.cols());
        }
        double[] d = new double[n];
        int[] perm = new int[n];
        double big = 0.0;
        for (int i = 0; i < n; i++) {
            d[i] = a.get(i, i);
            perm[i] = i;
            if (Double.isNaN(d[i])) {
                throw new MathException("the matrix holds a NaN on the diagonal at " + i);
            }
            big = Math.max(big, d[i]);
        }
        double tol = tolerance >= 0 ? tolerance : n * Math.ulp(1.0) / 2 * big;
        double[] l = new double[n * n];
        int r = 0;
        for (int k = 0; k < n; k++) {
            int j = k;
            for (int i = k + 1; i < n; i++) {
                if (d[i] > d[j]) {
                    j = i;
                }
            }
            if (!(d[j] > tol)) {
                break;
            }
            if (j != k) {
                swapRows(l, n, k, j);
                double t = d[k];
                d[k] = d[j];
                d[j] = t;
                int p = perm[k];
                perm[k] = perm[j];
                perm[j] = p;
            }
            double pivot = Math.sqrt(d[k]);
            l[k * n + k] = pivot;
            for (int i = k + 1; i < n; i++) {
                double s = Reduce.dot(Vec.of(l, i * n, k, 1), Vec.of(l, k * n, k, 1));
                double x = (a.get(perm[i], perm[k]) - s) / pivot;
                l[i * n + k] = x;
                d[i] -= x * x;
            }
            r++;
        }
        double[] lr = new double[n * r];
        for (int i = 0; i < n; i++) {
            System.arraycopy(l, i * n, lr, i * r, Math.min(r, n));
        }
        return new PivotedCholesky(lr, perm, n, r);
    }

    private static void swapRows(double[] l, int n, int a, int b) {
        for (int c = 0; c < n; c++) {
            double t = l[a * n + c];
            l[a * n + c] = l[b * n + c];
            l[b * n + c] = t;
        }
    }
}
