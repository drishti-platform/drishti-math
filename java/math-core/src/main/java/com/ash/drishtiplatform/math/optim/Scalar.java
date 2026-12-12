/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

/** A function of one variable (for root finding and one-dimensional minimisation). */
@FunctionalInterface
public interface Scalar {
    /** The value at {@code x}. */
    double value(double x);
}
