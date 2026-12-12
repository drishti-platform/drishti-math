/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.arrow;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Lease;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.memory.SpanReduce;
import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.Float8Vector;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

class ArrowViewsTest {
    private BufferAllocator alloc;

    @BeforeEach
    void open() {
        alloc = new RootAllocator(64L << 20);
    }

    @AfterEach
    void close() {
        alloc.close(); // fails the test when a vector was left open
    }

    private Float8Vector column(String name, double[] v) {
        Float8Vector c = new Float8Vector(name, alloc);
        c.allocateNew(v.length);
        for (int i = 0; i < v.length; i++) {
            c.set(i, v[i]);
        }
        c.setValueCount(v.length);
        return c;
    }

    @Test
    void theViewReadsTheArrowBufferWithoutACopy() {
        try (Float8Vector c = column("pnl", new double[] {1.5, -2.5, 3.25})) {
            Vec v = ArrowViews.vec(c);
            assertEquals(3, v.length());
            assertEquals(-2.5, v.get(1));
            c.set(1, 99.0); // the view sees the change: it is the same memory
            assertEquals(99.0, v.get(1));
        }
    }

    @Test
    void severalBatchesAreOneSpanWithTheSameSumAsOneArray() {
        SplittableRandom r = new SplittableRandom(5);
        double[] all = new double[3000];
        for (int i = 0; i < all.length; i++) {
            all[i] = r.nextDouble() - 0.5;
        }
        int[] sizes = {1000, 7, 1500, 493};
        List<Float8Vector> batches = new ArrayList<>();
        int at = 0;
        for (int s : sizes) {
            batches.add(column("pnl", java.util.Arrays.copyOfRange(all, at, at + s)));
            at += s;
        }
        try {
            Span span = ArrowViews.span(Lease.open("batches"), batches);
            assertEquals(3000, span.length());
            assertEquals(4, span.chunkCount());
            assertEquals(Reduce.sum(Vec.of(all)), SpanReduce.sum(span));
            assertEquals(all[1010], span.get(1010));
        } finally {
            batches.forEach(Float8Vector::close);
        }
    }

    @Test
    void aColumnWithNullsIsRefusedInWordsOrCopiedWithNaN() {
        try (Float8Vector c = new Float8Vector("x", alloc)) {
            c.allocateNew(3);
            c.set(0, 1.0);
            c.setNull(1);
            c.set(2, 3.0);
            c.setValueCount(3);
            MathException e = assertThrows(MathException.class, () -> ArrowViews.vec(c));
            assertTrue(e.getMessage().contains("1 nulls"), e.getMessage());
            double[] copy = ArrowViews.nullsAsNaN(c);
            assertEquals(1.0, copy[0]);
            assertTrue(Double.isNaN(copy[1]));
            assertEquals(3.0, copy[2]);
        }
    }

    @Test
    void aClosedLeaseRefusesTheSpan() {
        try (Float8Vector c = column("x", new double[] {1, 2})) {
            Lease lease = Lease.open("a record batch");
            Span s = ArrowViews.span(lease, List.of(c));
            assertEquals(2.0, s.get(1));
            lease.close();
            assertThrows(MathException.class, () -> s.get(1));
        }
    }

    @Test
    void roundTripsThroughArrowAndAcceptsAnEmptyColumn() {
        try (Float8Vector c = ArrowViews.toArrow(Vec.of(0.1, 0.2, 0.3), "out", alloc)) {
            assertEquals("out", c.getName());
            assertEquals(3, c.getValueCount());
            assertArrayEquals(new double[] {0.1, 0.2, 0.3}, ArrowViews.vec(c).toArray());
        }
        try (Float8Vector e = column("e", new double[0])) {
            assertEquals(0, ArrowViews.vec(e).length());
        }
    }
}
