/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Vec;

/** Dense decompositions and the solves built on them: Cholesky and LU in this release (QR, eigen, SVD follow). */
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
}
