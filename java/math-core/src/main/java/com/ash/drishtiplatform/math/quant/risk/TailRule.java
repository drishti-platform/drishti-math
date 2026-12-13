/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quant.risk;

/** How the expected shortfall averages the tail of the sorted scenario losses (an option of {@link Var}). */
public enum TailRule {
    /** The mean of the k worst losses, k = ceil(n (1 - c)): the tail count of {@link VarRule#KTH_WORST}. */
    WORST_K,
    /** The mean of the tail of probability mass exactly 1 - c: the floor(n (1 - c)) worst losses and the fraction of the next, divided by n (1 - c). */
    FRACTIONAL
}
