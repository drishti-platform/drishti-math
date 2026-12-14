/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.test;

import static com.ash.drishtiplatform.math.stats.test.Alternative.GREATER;
import static com.ash.drishtiplatform.math.stats.test.Alternative.TWO_SIDED;
import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import org.junit.jupiter.api.Test;

/** Paired and pooled t, F and z tests against scipy 1.18.1 (absolute 1e-12). */
class TwoSampleTestsTest {
    private static final Vec X = Vec.of(3.1, 2.4, 5.6, 4.8, 3.9, 4.4, 2.9, 5.1);
    private static final Vec Y = Vec.of(2.8, 3.3, 4.1, 3.6, 2.2, 3.9, 3.0, 2.7);
    private static final double TOL = 1e-12;

    @Test
    void pairedT() {
        assertEquals(0.06609972027098948, HypothesisTests.pairedTTest(X, Y, TWO_SIDED).pValue(), TOL);
        assertEquals(0.03304986013549474, HypothesisTests.pairedTTest(X, Y, GREATER).pValue(), TOL);
        assertEquals("paired t", HypothesisTests.pairedTTest(X, Y, TWO_SIDED).name());
        assertEquals(7, HypothesisTests.pairedTTest(X, Y, TWO_SIDED).degreesOfFreedom());
    }

    @Test
    void pooledT() {
        assertEquals(0.09735013900118537, HypothesisTests.pooledTTest(X, Y, TWO_SIDED).pValue(), TOL);
        assertEquals(0.04867506950059269, HypothesisTests.pooledTTest(X, Y, GREATER).pValue(), TOL);
        assertEquals(14, HypothesisTests.pooledTTest(X, Y, TWO_SIDED).degreesOfFreedom());
        assertEquals("pooled t", HypothesisTests.pooledTTest(X, Y, TWO_SIDED).name());
    }

    @Test
    void welchAnchorsTheExistingFunction() {
        assertEquals(0.10312102120431124, HypothesisTests.welchTTest(X, Y, TWO_SIDED).pValue(), TOL);
    }

    @Test
    void fTest() {
        TestResult r = HypothesisTests.fTest(X, Y, TWO_SIDED);
        assertEquals(3.1352739726027403, r.statistic(), TOL);
        assertEquals(0.15468136301314567, r.pValue(), TOL);
        assertEquals("F", r.name());
    }

    @Test
    void zTest() {
        assertEquals(0.09706693222143509, HypothesisTests.zTest(X, 3.5, Double.NaN, GREATER).pValue(), TOL);
        assertEquals(0.06878194695495148, HypothesisTests.zTest(X, 3.5, 1.0, GREATER).pValue(), TOL);
        assertTrue(Double.isNaN(HypothesisTests.zTest(X, 3.5, 1.0, GREATER).degreesOfFreedom()));
        assertEquals("z", HypothesisTests.zTest(X, 3.5, 1.0, GREATER).name());
    }

    @Test
    void badInputIsRefusedInWords() {
        assertThrows(MathException.class, () -> HypothesisTests.pairedTTest(X, Vec.of(1, 2), TWO_SIDED));
        assertThrows(MathException.class, () -> HypothesisTests.pairedTTest(Vec.of(1), Vec.of(2), TWO_SIDED));
        assertThrows(MathException.class, () -> HypothesisTests.pooledTTest(Vec.of(1), Y, TWO_SIDED));
        assertThrows(MathException.class, () -> HypothesisTests.fTest(X, Vec.of(2, 2, 2), TWO_SIDED));
        assertThrows(MathException.class, () -> HypothesisTests.zTest(X, 3.5, 0.0, GREATER));
        assertThrows(MathException.class, () -> HypothesisTests.zTest(X, 3.5, -1.0, GREATER));
        assertThrows(MathException.class, () -> HypothesisTests.pooledTTest(Vec.of(1, Double.NaN), Y, TWO_SIDED));
    }
}
