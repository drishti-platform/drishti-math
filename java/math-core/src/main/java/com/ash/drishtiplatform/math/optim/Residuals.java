/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

/** The residual vector {@code r(p)} of a least-squares problem: the model minus the data, one entry per observation. */
@FunctionalInterface
public interface Residuals {
    /** Writes the residuals at the parameters {@code p} into {@code out}. */
    void evaluate(double[] p, double[] out);
}
