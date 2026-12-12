/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

/**
 * Options of {@link Optimise#levenbergMarquardt}.
 *
 * @param fTolerance stop when a step lowers the cost by at most this fraction of it
 * @param xTolerance stop when a step is at most this times {@code 1 + |p|}
 * @param gradientTolerance stop when the largest component of {@code J^T r} is at most this
 * @param maxIterations the iteration limit
 */
public record LmOptions(double fTolerance, double xTolerance, double gradientTolerance, int maxIterations) {
    /** Tolerances 1e-14, 1e-10 and 1e-12, 200 iterations. */
    public static LmOptions defaults() {
        return new LmOptions(1e-14, 1e-10, 1e-12, 200);
    }
}
