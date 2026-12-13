/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import com.ash.drishtiplatform.math.spi.DrishtiMath;
import com.ash.drishtiplatform.math.spi.MathHealth;

import com.ash.drishtiplatform.math.spi.MathHealth;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class VecMatTest {
    @Test
    void viewKindsReadTheSameValues() {
        double[] v = {1, 2, 3, 4, 5, 6};
        ByteBuffer direct = ByteBuffer.allocateDirect(48).order(ByteOrder.nativeOrder());
        for (int i = 0; i < 6; i++) {
            direct.putDouble(i * 8, v[i]);
        }
        Vec[] views = {Vec.of(v), Vec.of(direct.asDoubleBuffer()), Vec.ofBytes(direct), Vec.of(DoubleBuffer.wrap(v))};
        for (Vec x : views) {
            assertArrayEquals(v, x.toArray());
        }
        assertArrayEquals(new double[] {2, 4, 6}, Vec.of(v).slice(1, 6).strided(2).toArray());
    }

    @Test
    void bufferPositionIsKeptAndNotMoved() {
        DoubleBuffer b = DoubleBuffer.wrap(new double[] {9, 1, 2, 3});
        b.position(1);
        Vec x = Vec.of(b);
        assertEquals(3, x.length());
        assertEquals(1.0, x.get(0));
        assertEquals(1, b.position());
    }

    @Test
    void aViewMustFitItsStorage() {
        assertThrows(IllegalArgumentException.class, () -> Vec.of(new double[4], 1, 4, 1));
        assertThrows(IllegalArgumentException.class, () -> Vec.of(new double[4], 0, 3, 2));
        assertThrows(IndexOutOfBoundsException.class, () -> Vec.of(1.0, 2.0).get(2));
        assertThrows(IllegalArgumentException.class, () -> Mat.rowMajor(new double[5], 2, 3));
    }

    @Test
    void readOnlyViewsCannotBeWrittenThrough() {
        double[] a = {1, 2, 3};
        MutableVec w = MutableVec.of(a);
        Vec r = w.asVec();
        w.set(1, 20);
        assertEquals(20.0, r.get(1));
        assertThrows(IllegalArgumentException.class, () -> MutableVec.of(DoubleBuffer.wrap(a).asReadOnlyBuffer()));
        assertThrows(IndexOutOfBoundsException.class, () -> w.set(3, 0));
    }

    @Test
    void matrixStridesGiveRowMajorColumnMajorAndTranspose() {
        Mat r = Mat.ofRows(new double[] {1, 2, 3}, new double[] {4, 5, 6});
        Mat c = Mat.colMajor(new double[] {1, 4, 2, 5, 3, 6}, 2, 3);
        assertArrayEquals(r.toRowMajorArray(), c.toRowMajorArray());
        Mat t = r.transpose();
        assertEquals(3, t.rows());
        assertEquals(6.0, t.get(2, 1));
        assertArrayEquals(new double[] {2, 5}, r.col(1).toArray());
        assertArrayEquals(new double[] {4, 5, 6}, r.row(1).toArray());
        assertArrayEquals(new double[] {1, 5}, r.diagonal().toArray());
    }

    @Test
    void healthIsUpWithTheJavaProvider() {
        MathHealth h = DrishtiMath.health();
        assertEquals(MathHealth.State.UP, h.state());
        assertTrue(h.reasons().isEmpty());
        assertNotNull(h.checkedAt());
        assertEquals("java", DrishtiMath.providers().get(0).name());
    }

    @Test
    void worstHealthWinsAndKeepsEveryReason() {
        MathHealth w = MathHealth.worst(java.util.List.of(MathHealth.up(), MathHealth.degraded("native absent"), MathHealth.down("bad")));
        assertEquals(MathHealth.State.DOWN, w.state());
        assertEquals(java.util.List.of("native absent", "bad"), w.reasons());
    }
}
