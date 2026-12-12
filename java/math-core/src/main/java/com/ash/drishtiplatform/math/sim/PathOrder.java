/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.sim;

/** The order in which the normal numbers of a path are used (an option of {@link Simulate#brownianPaths}). */
public enum PathOrder {
    /** The k-th number drives the k-th increment: the textbook construction. */
    SEQUENTIAL,
    /**
     * The Brownian bridge: the first number fixes the endpoint, the next the midpoint, then the midpoints of the halves, and so on. The
     * paths have the same distribution; with a low-discrepancy sequence the first coordinates (the best ones) carry the most variance.
     */
    BRIDGE
}
