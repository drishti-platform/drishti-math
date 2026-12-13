/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.test;

/** The alternative hypothesis of a test: how the p-value is read from the statistic. */
public enum Alternative {
    /** The parameter differs from the null value in either direction. */
    TWO_SIDED,
    /** The parameter is smaller than the null value. */
    LESS,
    /** The parameter is larger than the null value. */
    GREATER
}
