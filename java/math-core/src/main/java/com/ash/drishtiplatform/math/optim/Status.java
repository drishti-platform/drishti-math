/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

/** The outcome of a linear or quadratic program. */
public enum Status {
    /** A solution was found. */
    OPTIMAL,
    /** No point satisfies the constraints. */
    INFEASIBLE,
    /** The objective decreases without bound over the feasible set. */
    UNBOUNDED
}
