/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

/**
 * The result of a minimisation or least-squares fit.
 *
 * @param x the best point found
 * @param value the objective there (for a least-squares fit, half the sum of squared residuals)
 * @param iterations iterations used (all runs)
 * @param evaluations objective evaluations
 * @param converged whether a stopping tolerance was met before the iteration limit
 */
public record MinResult(double[] x, double value, int iterations, int evaluations, boolean converged) {
}
