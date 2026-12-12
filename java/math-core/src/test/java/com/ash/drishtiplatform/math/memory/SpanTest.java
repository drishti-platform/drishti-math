/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.memory;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

class SpanTest {
    static Span chunked(double[] all, int... sizes) {
        Vec[] v = new Vec[sizes.length];
        int at = 0;
        for (int i = 0; i < sizes.length; i++) {
            v[i] = Vec.of(Arrays.copyOfRange(all, at, at + sizes[i]));
            at += sizes[i];
        }
        assertEquals(all.length, at);
        return Span.of(v);
    }

    @Test
    void addressesAcrossChunksAndDropsEmptyChunks() {
        double[] all = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        Span s = Span.of(Vec.of(0, 1, 2), Vec.of(), Vec.of(3, 4, 5, 6, 7), Vec.of(8, 9));
        assertEquals(10, s.length());
        assertEquals(3, s.chunkCount());
        assertEquals(3, s.chunkStart(1));
        assertEquals(8, s.chunkStart(2));
        for (int i = 0; i < 10; i++) {
            assertEquals(all[i], s.get(i));
        }
        assertThrows(IndexOutOfBoundsException.class, () -> s.get(10));
        assertThrows(IndexOutOfBoundsException.class, () -> s.get(-1));
    }

    @Test
    void readCrossesChunkBorders() {
        double[] all = new double[1000];
        for (int i = 0; i < all.length; i++) {
            all[i] = i * 0.5;
        }
        Span s = chunked(all, 1, 99, 300, 1, 599);
        for (int from : new int[] {0, 1, 99, 100, 399, 400, 401, 990}) {
            for (int n : new int[] {0, 1, 2, 7, 10}) {
                if (from + n <= 1000) {
                    assertArrayEquals(Arrays.copyOfRange(all, from, from + n), s.toArray(from, n), "from " + from + " n " + n);
                }
            }
        }
        assertArrayEquals(all, s.toArray(0, 1000));
        assertThrows(IndexOutOfBoundsException.class, () -> s.toArray(995, 10));
    }

    @Test
    void sliceKeepsTheSameValuesAndTheLease() {
        double[] all = new double[50];
        for (int i = 0; i < 50; i++) {
            all[i] = i;
        }
        Lease lease = Lease.open("test");
        Span whole = Span.of(lease, Vec.of(Arrays.copyOfRange(all, 0, 20)), Vec.of(Arrays.copyOfRange(all, 20, 50)));
        Span part = whole.slice(15, 35);
        assertEquals(20, part.length());
        assertArrayEquals(Arrays.copyOfRange(all, 15, 35), part.toArray(0, 20));
        assertEquals(0, whole.slice(7, 7).length());
        lease.close();
        assertThrows(MathException.class, () -> part.get(0));
        assertThrows(IndexOutOfBoundsException.class, () -> whole.slice(0, 51));
    }

    @Test
    void aClosedLeaseRefusesEveryAccessInWords() {
        Lease lease = Lease.open("the batch of today");
        Span s = Span.of(lease, Vec.of(1, 2, 3));
        assertEquals(2.0, s.get(1));
        lease.close();
        lease.close(); // harmless
        MathException e = assertThrows(MathException.class, () -> s.get(1));
        assertTrue(e.getMessage().contains("the batch of today"), e.getMessage());
        assertThrows(MathException.class, () -> s.chunk(0));
        assertThrows(MathException.class, () -> s.toArray(0, 1));
    }

    @Test
    void leaseRunsCloseActionsNewestFirstOnceAndKeepsGoingAfterAFailure() {
        StringBuilder order = new StringBuilder();
        Lease lease = Lease.open("x");
        lease.onClose(() -> order.append('a')).onClose(() -> {
            order.append('b');
            throw new IllegalStateException("boom");
        }).onClose(() -> order.append('c'));
        assertThrows(IllegalStateException.class, lease::close);
        lease.close();
        assertEquals("cba", order.toString());
        lease.onClose(() -> order.append('d')); // already closed: runs at once
        assertEquals("cbad", order.toString());
    }

    @Test
    void mutableSpanWritesAcrossChunksAndSharesStorageWithItsReadOnlyView() {
        MutableSpan m = MutableSpan.ofArrays(new double[3], new double[4], new double[2]);
        m.write(2, new double[] {1, 2, 3, 4, 5}, 0, 5);
        assertArrayEquals(new double[] {0, 0, 1, 2, 3, 4, 5, 0, 0}, m.asSpan().toArray(0, 9));
        m.set(8, 9);
        assertEquals(9.0, m.get(8));
        m.fill(7);
        assertEquals(7.0, m.asSpan().get(4));
        assertThrows(IndexOutOfBoundsException.class, () -> m.set(9, 1));
        assertThrows(IndexOutOfBoundsException.class, () -> m.write(8, new double[2], 0, 2));
    }
}
