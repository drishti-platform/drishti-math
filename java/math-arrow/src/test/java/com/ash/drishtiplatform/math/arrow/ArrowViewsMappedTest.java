/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.arrow;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.memory.Lease;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.memory.SpanReduce;
import org.junit.jupiter.api.Test;

/** The views over a mapped Arrow file: a span of one chunk per batch, a matrix over a fixed-size list, and the one copy. */
class ArrowViewsMappedTest {

    @Test
    void aSpanHasOneChunkPerBatchAndEqualsTheValues() throws Exception {
        try (MappedArrowFile f = MappedArrowFile.open(MappedArrowFileTest.fixture("plain.arrow")); Lease lease = Lease.open("test")) {
            Span s = ArrowViews.span(f, "X", lease);
            assertEquals(7, s.length());
            assertEquals(0 + 1 + 2 + 3 + 4 + 5 + 6, SpanReduce.sum(s));
            lease.close();
            assertThrows(MathException.class, () -> s.get(0));
        }
    }

    @Test
    void aMatrixIsTheListColumnRowByRow() throws Exception {
        try (MappedArrowFile f = MappedArrowFile.open(MappedArrowFileTest.fixture("plain.arrow"))) {
            Mat m = ArrowViews.mat(f, "V", 1);
            assertEquals(3, m.rows());
            assertEquals(2, m.cols());
            assertEquals(5.0, m.get(1, 0));
            assertEquals(-5.0, m.get(1, 1));
            assertEquals(0, ArrowViews.mat(f, "V", 2).rows());
        }
    }

    @Test
    void nullsAreRefusedByViewsAndCopiedAsNaN() throws Exception {
        try (MappedArrowFile f = MappedArrowFile.open(MappedArrowFileTest.fixture("all_types.arrow")); Lease lease = Lease.open("test")) {
            MathException e = assertThrows(MathException.class, () -> ArrowViews.span(f, "F", lease));
            assertTrue(e.getMessage().contains("nullsAsNaN"));
            double[] d = ArrowViews.nullsAsNaN(f, "F", 1);
            assertEquals(10.5, d[0]);
            assertTrue(Double.isNaN(d[1]));
            assertTrue(Double.isNaN(d[2]));
            assertTrue(assertThrows(MathException.class, () -> ArrowViews.span(f, "I", lease)).getMessage().contains("not float64"));
        }
    }
}
