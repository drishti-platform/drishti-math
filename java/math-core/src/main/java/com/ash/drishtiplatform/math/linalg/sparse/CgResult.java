/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg.sparse;

/**
 * The result of the conjugate gradient solver.
 *
 * @param x the solution
 * @param iterations the iterations used
 * @param residualNorm the final {@code ||b - A x||}, recomputed from x (not the recurrence)
 * @param converged true when the tolerance was reached
 */
public record CgResult(double[] x, int iterations, double residualNorm, boolean converged) {
}
