/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

/**
 * The result of {@link Optimise#findRoot}.
 *
 * @param root the root
 * @param value the function there
 * @param iterations iterations used
 * @param converged whether the bracket shrank below the tolerance
 */
public record RootResult(double root, double value, int iterations, boolean converged) {
}
