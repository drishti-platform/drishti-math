/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

/** Whether a shape statistic uses the moment definition or the small-sample correction. */
public enum Bias {
    /** The moment forms {@code g1 = m3 / m2^1.5} and {@code g2 = m4 / m2^2 - 3}, with {@code m_k} the central moment divided by n. */
    POPULATION,
    /** The adjusted forms {@code G1} and {@code G2} (the ones of Excel's SKEW and KURT and of Commons Math). */
    SAMPLE
}
