/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import org.junit.jupiter.api.Test;

class HistogramBoundsTest {
    @Test
    void aGivenBoundIsKeptWhenItEqualsTheData() {
        var x = Vec.of(new double[] {5, 5});
        assertArrayEquals(new double[] {5, 5.5, 6}, Moments.histogram(x, 2, 5, Double.NaN).edges());
        assertArrayEquals(new double[] {4, 4.5, 5}, Moments.histogram(x, 2, Double.NaN, 5).edges());
        assertArrayEquals(new double[] {4.5, 5, 5.5}, Moments.histogram(x, 2, Double.NaN, Double.NaN).edges());
    }

    @Test
    void aRangeWiderThanTheLargestDoubleStillHasFiniteEdges() {
        var h = Moments.histogram(Vec.of(new double[] {-1e308, -1.0, 1e308}), 4, Double.NaN, Double.NaN);
        assertArrayEquals(new double[] {-1e308, -5e307, 0, 5e307, 1e308}, h.edges());
        assertArrayEquals(new double[] {1, 1, 0, 1}, h.counts());
    }
}
