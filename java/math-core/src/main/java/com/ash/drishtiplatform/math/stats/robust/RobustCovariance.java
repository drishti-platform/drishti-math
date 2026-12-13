/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.robust;

import com.ash.drishtiplatform.math.core.Mat;

/**
 * A robust location and scatter estimate.
 *
 * @param mean the location of each variable
 * @param covariance the scatter matrix (symmetric positive definite)
 * @param weights the final weight of each observation, in (0, 1]: small for observations far from the bulk
 * @param iterations the number of iterations used
 */
public record RobustCovariance(double[] mean, Mat covariance, double[] weights, int iterations) {
}
