/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

/**
 * The result of {@link Optimise#linearProgram} or {@link Optimise#quadraticProgram}.
 *
 * @param status the outcome; {@code x} is empty and {@code value} is NaN unless it is {@link Status#OPTIMAL}
 * @param x the solution
 * @param value the objective at {@code x}
 * @param iterations simplex pivots or active-set steps
 */
public record ConstrainedResult(Status status, double[] x, double value, int iterations) {
}
