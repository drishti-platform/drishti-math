/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quant.risk;

/** How a value-at-risk is read from the sorted scenario losses (an option of {@link Var}, never a second function). */
public enum VarRule {
    /** The k-th worst loss, k = ceil(n (1 - c)) (at least 1): the smallest loss level that at most n (1 - c) scenarios exceed or equal. */
    KTH_WORST,
    /** The k-th and (k+1)-th worst losses blended linearly, k = floor(n (1 - c)); equal to {@link #KTH_WORST} when n (1 - c) is a whole number. */
    INTERPOLATED
}
