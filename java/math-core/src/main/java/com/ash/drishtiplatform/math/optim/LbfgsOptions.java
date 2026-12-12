/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

/**
 * Options of {@link Optimise#lbfgs}.
 *
 * @param memory the number of correction pairs kept
 * @param gradientTolerance the search stops when the largest gradient component is at most this times {@code max(1, |f|)}
 * @param maxIterations the iteration limit
 */
public record LbfgsOptions(int memory, double gradientTolerance, int maxIterations) {
    /** Memory 10, gradient tolerance 1e-8, 500 iterations. */
    public static LbfgsOptions defaults() {
        return new LbfgsOptions(10, 1e-8, 500);
    }
}
