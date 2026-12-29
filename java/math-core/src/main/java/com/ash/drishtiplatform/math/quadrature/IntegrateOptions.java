/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quadrature;

/**
 * PREVIEW: The stopping rule of {@link Quadrature#integrate}: the run stops when {@code error <= max(tolerance, relTolerance |value|)}.
 *
 * @param tolerance    the absolute tolerance, 0 for none
 * @param relTolerance the relative tolerance, 0 for none (one of the two must be positive)
 * @param maxIntervals the most intervals of the partition (200 is a good start)
 */
public record IntegrateOptions(double tolerance, double relTolerance, int maxIntervals) {
}
