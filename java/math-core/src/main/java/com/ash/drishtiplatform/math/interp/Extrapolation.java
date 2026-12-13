/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.interp;

/** What a curve or surface does outside its nodes (an option of {@link Interpolate#curve}). */
public enum Extrapolation {
    /** Refuse: a {@link com.ash.drishtiplatform.math.core.MathException}. */
    ERROR,
    /** Hold the value of the end node (slope zero). */
    FLAT,
    /** Continue along the tangent at the end node (for {@link InterpolationKind#LOG_LINEAR}, along the line in {@code ln y}). */
    LINEAR
}
