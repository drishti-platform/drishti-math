/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame.model;

/**
 * One sort key.
 *
 * @param column     the column
 * @param descending true to sort downward
 */
public record SortKey(String column, boolean descending) {
    /** Ascending on the column. */
    public static SortKey asc(String column) {
        return new SortKey(column, false);
    }

    /** Descending on the column. */
    public static SortKey desc(String column) {
        return new SortKey(column, true);
    }
}
