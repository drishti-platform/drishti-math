/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

/** The gradient of an {@link Objective}. */
@FunctionalInterface
public interface GradientFn {
    /** Writes the gradient at {@code x} into {@code g} (same length as {@code x}). */
    void gradient(double[] x, double[] g);
}
