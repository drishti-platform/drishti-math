/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.interp;

/** How the values between the nodes of a curve are interpolated (an option of {@link Interpolate#curve}). */
public enum InterpolationKind {
    /** Straight lines between the nodes: continuous, with kinks at the nodes. */
    LINEAR,
    /** Straight lines in {@code ln y} between the nodes (constant growth rate between nodes); every value must be positive. */
    LOG_LINEAR,
    /** The cubic spline with continuous second derivative and zero second derivative at both ends. */
    NATURAL_CUBIC,
    /** The cubic spline with continuous second derivative whose third derivative is also continuous at the second and last-but-one node (the default of scipy's CubicSpline); reproduces every cubic. */
    NOT_A_KNOT_CUBIC,
    /** The monotone piecewise cubic Hermite interpolant (PCHIP, Fritsch-Butland slopes): never overshoots the data, keeps the sign of the slopes, first derivative continuous. */
    MONOTONE_CUBIC
}
