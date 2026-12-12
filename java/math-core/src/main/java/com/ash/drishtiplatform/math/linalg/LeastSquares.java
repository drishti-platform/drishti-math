/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

/**
 * The solution of a least squares problem and the 2-norm of its residual {@code ||A x - b||}.
 *
 * @param x the minimiser, length n
 * @param residualNorm the residual norm
 */
public record LeastSquares(double[] x, double residualNorm) {
}
