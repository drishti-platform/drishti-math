/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Vec;

/**
 * Dense decompositions and the solves built on them: Cholesky (plain and pivoted), LU, QR with least squares, symmetric eigen, SVD, and the
 * repair of a matrix to the nearest correlation matrix.
 */
public final class Decompose {
    private Decompose() {
    }

    /**
     * Cholesky factorisation {@code A = L L^T} of a symmetric positive definite matrix; only the lower triangle of A is read. Fails in words
     * with the row whose pivot is not positive (this includes NaN input).
     */
    @MathFunction(family = "Decompose", since = "0.1.0", complexity = "O(n^3 / 3) time, O(n^2) memory (the factor)",
            accuracy = "backward error ||A - L L^T||_F <= 8 n eps ||A||_F, tested on seeded random matrices")
    public static Cholesky cholesky(Mat a) {
        return Cholesky.factor(a);
    }

    /** LU factorisation with partial pivoting {@code P A = L U} of a square matrix; the input is not changed. */
    @MathFunction(family = "Decompose", since = "0.1.0", complexity = "O(2 n^3 / 3) time, O(n^2) memory (the factors)",
            accuracy = "backward error ||P A - L U||_F <= 8 n eps ||A||_F on well-scaled matrices, tested on seeded random matrices")
    public static Lu lu(Mat a) {
        return Lu.factor(a);
    }

    /** Solves {@code A x = b} for a square A by LU with partial pivoting; fails in words when A is exactly singular. */
    @MathFunction(family = "Decompose", since = "0.1.0", complexity = "O(2 n^3 / 3) time, O(n^2) memory",
            accuracy = "relative residual ||A x - b|| / (||A|| ||x||) <= 8 n eps on well-conditioned systems")
    public static double[] solve(Mat a, Vec b) {
        return Lu.factor(a).solve(b);
    }

    /** Householder QR factorisation {@code A = Q R} of an m x n matrix; the input is not changed. */
    @MathFunction(family = "Decompose", since = "0.1.0", complexity = "O(2 m n^2 - 2 n^3 / 3) time, O(m n) memory",
            accuracy = "||A - Q R||_F <= 8 m n eps ||A||_F and ||Q^T Q - I||_F <= 8 m n eps, tested on seeded random matrices")
    public static Qr qr(Mat a) {
        return Qr.factor(a);
    }

    /** The minimiser of {@code ||A x - b||_2} for m >= n by QR; fails in words when A is rank deficient (use {@link Svd#solve} then). */
    @MathFunction(family = "Decompose", since = "0.1.0", complexity = "O(2 m n^2) time, O(m n) memory",
            accuracy = "the residual is orthogonal to the columns of A to 8 m n eps ||A|| ||r||; known-answer and Commons Math cross-checks")
    public static LeastSquares leastSquares(Mat a, Vec b) {
        return Qr.factor(a).leastSquares(b);
    }

    /** Eigenvalues (ascending) and orthonormal eigenvectors of a symmetric matrix by cyclic Jacobi; only the lower triangle is read. */
    @MathFunction(family = "Decompose", since = "0.1.0", complexity = "O(n^3) per sweep, 6 to 10 sweeps, O(n^2) memory",
            accuracy = "||A V - V diag(w)||_F <= 30 n eps ||A||_F and ||V^T V - I||_F <= 30 n eps; eigenvalues agree with Commons Math to 1e-12")
    public static SymmetricEigen symmetricEigen(Mat a) {
        return SymmetricEigen.factor(a);
    }

    /** The thin singular value decomposition of an m x n matrix by one-sided Jacobi. */
    @MathFunction(family = "Decompose", since = "0.1.0", complexity = "O(m n^2) per sweep, 6 to 12 sweeps, O(m n) memory",
            accuracy = "||A - U diag(s) V^T||_F <= 30 max(m, n) eps ||A||_F; singular values agree with Commons Math to 1e-12")
    public static Svd svd(Mat a) {
        return Svd.factor(a);
    }

    /**
     * Cholesky with complete pivoting of a symmetric positive semi-definite matrix: {@code P A P^T = L L^T} with L of the numerical rank
     * columns. The rank is where the largest remaining diagonal element is not above {@code tolerance}; a negative tolerance means
     * {@code n eps} times the largest diagonal element.
     */
    @MathFunction(family = "Decompose", since = "0.1.0", complexity = "O(n^2 r) time for rank r, O(n^2) memory",
            accuracy = "||P A P^T - L L^T||_F <= 8 n eps ||A||_F on seeded random semi-definite matrices of known rank")
    public static PivotedCholesky pivotedCholesky(Mat a, double tolerance) {
        return PivotedCholesky.factor(a, tolerance);
    }

    /**
     * Repairs a symmetric matrix that is not positive semi-definite to the nearest correlation matrix (unit diagonal, eigenvalues at least
     * the floor) in the Frobenius norm by Higham's alternating projections with Dykstra's correction. A matrix that is already a valid
     * correlation matrix comes back unchanged to rounding.
     */
    @MathFunction(family = "Decompose", since = "0.1.0", complexity = "O(n^3) per iteration (one eigen decomposition), linear convergence, O(n^2) memory",
            accuracy = "Higham's 3 x 3 example to 1e-4; result has unit diagonal to 1e-15 and a Cholesky factor whenever the floor is positive")
    public static RepairedCorrelation nearestCorrelation(Mat a, RepairOptions options) {
        return NearestCorrelation.repair(a, options);
    }
}
