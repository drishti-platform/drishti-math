/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

/**
 * PREVIEW: A histogram of equal-width bins (see {@link Moments#histogram}).
 *
 * @param edges   the {@code bins + 1} edges, ascending
 * @param counts  the number of values in each bin
 * @param outside the number of values below the first edge or above the last
 */
public record Histogram(double[] edges, double[] counts, int outside) {
}
