/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

/** How equal values share their ranks. */
public enum TieRule {
    /** The mean of the positions the equal values occupy (the default of statistics: ranks 2, 3 of two equal values both get 2.5). */
    AVERAGE,
    /** The lowest position of the group (competition ranking: 1, 2, 2, 4). */
    MIN,
    /** The highest position of the group. */
    MAX,
    /** Distinct ranks in the order of appearance (stable). */
    ORDINAL
}
