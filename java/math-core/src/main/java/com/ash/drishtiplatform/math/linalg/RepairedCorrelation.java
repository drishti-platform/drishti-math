/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.Mat;

/**
 * The result of repairing a matrix to the nearest correlation matrix.
 *
 * @param matrix the repaired matrix: symmetric, unit diagonal, smallest eigenvalue at least the requested floor (to rounding)
 * @param iterations the iterations used
 * @param converged false when the iteration cap was reached first
 * @param distance the Frobenius distance from the input (symmetrised) to the result
 */
public record RepairedCorrelation(Mat matrix, int iterations, boolean converged, double distance) {
}
