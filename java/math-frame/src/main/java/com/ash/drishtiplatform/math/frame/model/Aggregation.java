/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame.model;

/** The aggregate a pivot applies to the cells of one output position. */
public enum Aggregation {
    /** Sum of the non-null values. */
    SUM,
    /** Mean of the non-null values. */
    MEAN,
    /** Smallest value. */
    MIN,
    /** Largest value. */
    MAX,
    /** First value in row order. */
    FIRST,
    /** Last value in row order. */
    LAST,
    /** Number of non-null values. */
    COUNT
}
