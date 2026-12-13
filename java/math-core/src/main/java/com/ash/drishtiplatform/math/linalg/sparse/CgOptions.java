/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg.sparse;

/**
 * Options of {@link Sparse#conjugateGradient}.
 *
 * @param tolerance stop when {@code ||b - A x|| <= tolerance * ||b||}
 * @param maxIterations the iteration cap (a value of 0 or less means the order of the matrix)
 * @param jacobiPreconditioner divide by the diagonal of A (which must be positive) to scale the system
 */
public record CgOptions(double tolerance, int maxIterations, boolean jacobiPreconditioner) {
    /** The defaults: relative residual 1e-10, the order of the matrix as the cap, with the Jacobi preconditioner. */
    public static CgOptions defaults() {
        return new CgOptions(1e-10, 0, true);
    }
}
