/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

/** What the weights of a weighted variance mean. */
public enum WeightKind {
    /** Counts of repeated observations: the divisor is {@code sum(w) - ddof}. */
    FREQUENCY,
    /** Reliabilities (importance): the unbiased divisor is {@code sum(w) - sum(w^2) / sum(w)}. */
    RELIABILITY
}
