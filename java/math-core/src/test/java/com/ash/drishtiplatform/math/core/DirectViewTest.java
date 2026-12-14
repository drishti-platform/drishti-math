/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import org.junit.jupiter.api.Test;

/** The accessor native code reads operands through: what it returns for each layout and storage, and that it never copies. */
class DirectViewTest {
    private static DoubleBuffer direct(int n) {
        return ByteBuffer.allocateDirect(n * 8).order(ByteOrder.nativeOrder()).asDoubleBuffer();
    }

    @Test
    void aHeapViewHasNone() {
        assertTrue(Mat.rowMajor(new double[6], 2, 3).direct().isEmpty());
        assertTrue(Vec.of(1, 2, 3).direct().isEmpty());
        assertTrue(Mat.rowMajor(DoubleBuffer.allocate(6), 2, 3).direct().isEmpty());
    }

    @Test
    void aDirectRowMajorAndColumnMajorViewAreDescribed() {
        DoubleBuffer b = direct(12);
        DirectView r = Mat.rowMajor(b, 3, 4).direct().orElseThrow();
        assertTrue(r.rowMajor());
        assertEquals(4, r.ld());
        assertEquals(12, r.extent());
        DirectView c = Mat.colMajor(b, 3, 4).direct().orElseThrow();
        assertFalse(c.rowMajor());
        assertEquals(3, c.ld());
        assertEquals(12, c.extent());
    }

    @Test
    void aTransposeFlipsTheLayoutAndCopiesNothing() {
        DoubleBuffer b = direct(12);
        Mat m = Mat.rowMajor(b, 3, 4);
        DirectView t = m.transpose().direct().orElseThrow();
        assertFalse(t.rowMajor());
        assertEquals(4, t.ld());
    }

    @Test
    void thePositionOfTheBufferIsTheOffsetOfTheView() {
        DoubleBuffer b = direct(20);
        b.position(5);
        DirectView v = Mat.rowMajor(b, 3, 4).direct().orElseThrow();
        assertEquals(5, v.buffer().position());
        assertEquals(5, b.position(), "the caller's buffer is never moved");
    }

    @Test
    void aVectorWithAStrideAndARowOfAMatrix() {
        DoubleBuffer b = direct(12);
        Mat m = Mat.rowMajor(b, 3, 4);
        DirectView col = m.col(1).direct().orElseThrow();
        assertEquals(4, col.ld());
        assertEquals(9, col.extent());
        assertEquals(1, col.buffer().position());
        DirectView row = m.row(2).direct().orElseThrow();
        assertEquals(1, row.ld());
        assertEquals(8, row.buffer().position());
    }

    @Test
    void aViewBlasCannotTakeHasNone() {
        DoubleBuffer b = direct(16);
        assertTrue(Mat.rowMajor(b, 4, 4).diagonal().direct().isPresent(), "a diagonal is a strided vector");
        Mat both = new Mat(new Buf(b), 0, 2, 2, 8, 2);                 // both strides above one: every other element of every other row
        assertTrue(both.direct().isEmpty());
        assertTrue(both.col(0).direct().isPresent());
    }

    @Test
    void aWritableViewNeedsAWritableBuffer() {
        DoubleBuffer b = direct(6);
        assertTrue(MutableMat.rowMajor(b, 2, 3).direct().isPresent());
        assertTrue(MutableVec.of(b).direct().isPresent());
        assertTrue(Mat.rowMajor(b.asReadOnlyBuffer(), 2, 3).direct().isPresent(), "a read-only view reads in place");
        assertTrue(MutableMat.rowMajor(b, 2, 3).asMat().direct().isPresent());
    }

    @Test
    void theOtherByteOrderIsNotDirect() {
        DoubleBuffer other = ByteBuffer.allocateDirect(48).order(ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN ? ByteOrder.LITTLE_ENDIAN : ByteOrder.BIG_ENDIAN).asDoubleBuffer();
        assertTrue(Mat.rowMajor(other, 2, 3).direct().isEmpty());
        assertTrue(Vec.of(other).direct().isEmpty());
    }

    @Test
    void emptyViewsHaveNone() {
        assertTrue(Mat.rowMajor(direct(0), 0, 3).direct().isEmpty());
        assertTrue(Vec.of(direct(0)).direct().isEmpty());
    }
}
