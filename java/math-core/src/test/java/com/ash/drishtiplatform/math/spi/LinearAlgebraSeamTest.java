/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.linalg.Decompose;
import org.junit.jupiter.api.Test;

/** The linear-algebra seam with no native module on the class path: the Java kernels serve, the registry is empty, the switch is harmless. */
class LinearAlgebraSeamTest {
    private static final Mat SPD = Mat.ofRows(new double[] {4, 2, 0}, new double[] {2, 5, 1}, new double[] {0, 1, 3});

    @Test
    void javaServesAndTheRegistryIsEmpty() {
        LinearAlgebra la = DrishtiMath.linearAlgebra();
        assertEquals("java", la.name());
        assertFalse(la.isNative());
        assertTrue(DrishtiMath.natives().isEmpty());
        assertEquals(MathHealth.State.UP, DrishtiMath.health().state());
    }

    @Test
    void theSeamGivesTheSameBitsAsTheDirectCalls() {
        LinearAlgebra la = DrishtiMath.linearAlgebra();
        assertArrayEquals(Decompose.cholesky(SPD).l().toRowMajorArray(), la.cholesky(SPD).toRowMajorArray());
        assertArrayEquals(Decompose.symmetricEigen(SPD).values(), la.symmetricEigen(SPD).values());
        assertArrayEquals(Decompose.svd(SPD).values(), la.svd(SPD).values());
        assertArrayEquals(Decompose.qr(SPD).r().toRowMajorArray(), la.qr(SPD).r().toRowMajorArray());
        LuFactors lu = la.lu(SPD);
        assertArrayEquals(Decompose.lu(SPD).permutation(), lu.permutation());
        assertFalse(lu.singular());
        MutableMat c = MutableMat.zeros(3, 3);
        la.gemm(1.0, SPD, SPD, 0.0, c);
        MutableMat d = MutableMat.zeros(3, 3);
        com.ash.drishtiplatform.math.linalg.Blas.gemm(1.0, SPD, SPD, 0.0, d);
        assertArrayEquals(d.asMat().toRowMajorArray(), c.asMat().toRowMajorArray());
        MutableVec y = MutableVec.zeros(3);
        la.gemv(1.0, SPD, Vec.of(1, 1, 1), 0.0, y);
        assertArrayEquals(new double[] {6, 8, 4}, y.asVec().toArray());
        assertEquals(32.0, la.dot(Vec.of(1, 2, 3), Vec.of(4, 5, 6)));
        la.axpy(2.0, Vec.of(1, 1, 1), y);
        assertArrayEquals(new double[] {8, 10, 6}, y.asVec().toArray());
    }

    @Test
    void javaRefusesWhatItShould() {
        LinearAlgebra la = DrishtiMath.linearAlgebra();
        assertThrows(MathException.class, () -> la.cholesky(Mat.ofRows(new double[] {1, 2}, new double[] {2, 1})));
        assertThrows(IllegalArgumentException.class, () -> la.lu(Mat.ofRows(new double[] {1, 2})));
    }

    @Test
    void theModeSwitchIsHarmlessWithoutANative() {
        DrishtiMath.Mode start = DrishtiMath.mode();
        try {
            assertEquals(MathHealth.State.UP, DrishtiMath.setMode(DrishtiMath.Mode.JAVA).state());
            assertEquals("java", DrishtiMath.linearAlgebra().name());
            assertEquals(MathHealth.State.UP, DrishtiMath.setMode(DrishtiMath.Mode.AUTO).state());
        } finally {
            DrishtiMath.setMode(start);
        }
    }

    @Test
    void modeFfmWithoutAPreviewProviderServesJavaAndSaysWhy() {
        DrishtiMath.Mode start = DrishtiMath.mode();
        try {
            MathHealth h = DrishtiMath.setMode(DrishtiMath.Mode.FFM);
            assertEquals(MathHealth.State.DEGRADED, h.state());
            assertTrue(h.reasons().get(0).contains("no preview provider"), h.reasons().toString());
            assertEquals("java", DrishtiMath.linearAlgebra().name());
            assertEquals("java", DrishtiMath.arrayBlas().name());
        } finally {
            DrishtiMath.setMode(start);
        }
    }

    @Test
    void theStartModeIsReadFromTheProperty() {
        String old = System.getProperty("drishti.math.native");
        try {
            for (String[] c : new String[][] {{"java", "JAVA"}, {" FFM ", "FFM"}, {"auto", "AUTO"}, {"other", "AUTO"}}) {
                System.setProperty("drishti.math.native", c[0]);
                assertEquals(DrishtiMath.Mode.valueOf(c[1]), DrishtiMath.startMode(), c[0]);
            }
        } finally {
            if (old == null) {
                System.clearProperty("drishti.math.native");
            } else {
                System.setProperty("drishti.math.native", old);
            }
        }
    }

    @Test
    void javaIsTheOnlyProviderHere() {
        assertEquals(1, DrishtiMath.providers().size());
        assertTrue(DrishtiMath.providers().get(0) instanceof LinearAlgebraProvider);
        assertNull(((LinearAlgebraProvider) DrishtiMath.providers().get(0)).nativeInfo());
    }
}
