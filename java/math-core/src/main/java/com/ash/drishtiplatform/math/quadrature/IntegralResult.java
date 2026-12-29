/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quadrature;

/**
 * PREVIEW: The outcome of {@link Quadrature#integrate}.
 *
 * @param value       the integral
 * @param error       the estimated absolute error (the sum over the intervals of |Kronrod 15 - Gauss 7|)
 * @param evaluations the function evaluations used
 * @param intervals   the intervals of the final partition
 * @param converged   true when the error estimate met the tolerance within {@code maxIntervals}
 */
public record IntegralResult(double value, double error, int evaluations, int intervals, boolean converged) {
}
