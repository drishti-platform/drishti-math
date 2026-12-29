/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.series;

/** PREVIEW: How {@link Series#resample} values a time between two observations. */
public enum ResampleMethod {
    /** A straight line between the two observations. */
    LINEAR,
    /** The last observation at or before the time. */
    PREVIOUS
}
