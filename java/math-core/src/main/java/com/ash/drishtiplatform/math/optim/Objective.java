/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

/** A function of several variables to minimise. It must not keep a reference to {@code x}: the optimiser reuses the array. */
@FunctionalInterface
public interface Objective {
    /** The value at {@code x}. */
    double value(double[] x);
}
