/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg.sparse;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;

/** Sparse products on {@link Csr} and the conjugate gradient solver for symmetric positive definite systems. */
public final class Sparse {
    private Sparse() {
    }

    /** {@code y := A x}; each row sums its products left to right in increasing column order. */
    @MathFunction(family = "Sparse", since = "0.1.0", complexity = "O(nnz) time, O(cols) memory",
            accuracy = "each element: relative error <= nnz(row) eps * sum |a x|; equal to the dense product on small known matrices")
    public static void multiply(Csr a, Vec x, MutableVec y) {
        if (a.cols() != x.length() || a.rows() != y.length()) {
            throw new IllegalArgumentException("multiply shapes: A is " + a.rows() + " x " + a.cols() + ", x has " + x.length() + ", y has " + y.length());
        }
        double[] xs = x.toArray();
        for (int i = 0; i < a.rows(); i++) {
            y.set(i, a.rowTimes(i, xs));
        }
    }

    /** {@code C := A B} for a sparse A and a dense B (each column of B is one {@link #multiply}). */
    @MathFunction(family = "Sparse", since = "0.1.0", complexity = "O(nnz * cols(B)) time, O(rows(B)) memory",
            accuracy = "each column equals the sparse-times-vector product of that column")
    public static void multiplyDense(Csr a, Mat b, MutableMat c) {
        if (a.cols() != b.rows() || a.rows() != c.rows() || b.cols() != c.cols()) {
            throw new IllegalArgumentException("multiplyDense shapes: A is " + a.rows() + " x " + a.cols() + ", B is " + b.rows() + " x " + b.cols()
                    + ", C is " + c.rows() + " x " + c.cols());
        }
        for (int j = 0; j < b.cols(); j++) {
            double[] col = b.col(j).toArray();
            for (int i = 0; i < a.rows(); i++) {
                c.set(i, j, a.rowTimes(i, col));
            }
        }
    }

    /**
     * Solves {@code A x = b} for a symmetric positive definite A by the (optionally Jacobi preconditioned) conjugate gradient method, starting
     * from zero. Fails in words when a direction of non-positive curvature shows A is not positive definite.
     */
    @MathFunction(family = "Sparse", since = "0.1.0", complexity = "O(nnz) per iteration, at most n iterations in exact arithmetic, O(n) memory",
            accuracy = "the recomputed residual meets the tolerance on seeded Laplacian and random diagonally dominant systems")
    public static CgResult conjugateGradient(Csr a, Vec b, CgOptions options) {
        int n = a.rows();
        if (a.cols() != n || b.length() != n) {
            throw new IllegalArgumentException("conjugateGradient needs a square matrix and b of its order: A is " + a.rows() + " x " + a.cols()
                    + ", b has " + b.length());
        }
        int cap = options.maxIterations() > 0 ? options.maxIterations() : Math.max(n, 1);
        double[] inv = new double[n];
        double[] diag = a.diagonal();
        for (int i = 0; i < n; i++) {
            if (options.jacobiPreconditioner() && !(diag[i] > 0)) {
                throw new MathException("the Jacobi preconditioner needs a positive diagonal; element " + i + " is " + diag[i]);
            }
            inv[i] = options.jacobiPreconditioner() ? 1.0 / diag[i] : 1.0;
        }
        double[] bs = b.toArray();
        double bnorm = Reduce.norm2(Vec.of(bs));
        double[] x = new double[n];
        double[] r = bs.clone();
        double[] z = new double[n];
        double[] p = new double[n];
        double[] ap = new double[n];
        for (int i = 0; i < n; i++) {
            z[i] = inv[i] * r[i];
            p[i] = z[i];
        }
        double rz = Reduce.dot(Vec.of(r), Vec.of(z));
        int it = 0;
        while (it < cap && Reduce.norm2(Vec.of(r)) > options.tolerance() * bnorm) {
            for (int i = 0; i < n; i++) {
                ap[i] = a.rowTimes(i, p);
            }
            double pap = Reduce.dot(Vec.of(p), Vec.of(ap));
            if (!(pap > 0)) {
                throw new MathException("the matrix is not positive definite: a search direction has curvature " + pap);
            }
            double alpha = rz / pap;
            for (int i = 0; i < n; i++) {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
                z[i] = inv[i] * r[i];
            }
            double rzNew = Reduce.dot(Vec.of(r), Vec.of(z));
            double beta = rzNew / rz;
            rz = rzNew;
            for (int i = 0; i < n; i++) {
                p[i] = z[i] + beta * p[i];
            }
            it++;
        }
        double[] res = new double[n];
        for (int i = 0; i < n; i++) {
            res[i] = bs[i] - a.rowTimes(i, x);
        }
        double rn = Reduce.norm2(Vec.of(res));
        return new CgResult(x, it, rn, rn <= options.tolerance() * bnorm * 1.0000001 || bnorm == 0.0);
    }
}
