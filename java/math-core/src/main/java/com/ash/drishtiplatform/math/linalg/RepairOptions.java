/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;


/**
 * Options of {@link Decompose#nearestCorrelation}.
 *
 * @param minEigenvalue the smallest eigenvalue the result may have; with a positive value the result can be factored by Cholesky
 * @param tolerance stop when the relative change of the iterate between two iterations is below this
 * @param maxIterations the iteration cap; reaching it is reported in the result, not an error
 */
public record RepairOptions(double minEigenvalue, double tolerance, int maxIterations) {
    /** The defaults: smallest eigenvalue 1e-8, tolerance 1e-10, at most 500 iterations. */
    public static RepairOptions defaults() {
        return new RepairOptions(1e-8, 1e-10, 500);
    }
}
