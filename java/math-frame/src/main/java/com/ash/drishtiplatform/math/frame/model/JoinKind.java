/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame.model;

/** How a join treats left rows without a match. */
public enum JoinKind {
    /** Only rows with a match. */
    INNER,
    /** Every left row; nulls on the right where nothing matches. */
    LEFT
}
