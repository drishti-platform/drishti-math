/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.ash.drishtiplatform.math.core.DirectView;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.util.SplittableRandom;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * Operands in direct buffers are read in place (the DirectView accessor of core) and give the answers of the copying path and of the Java kernels, for
 * every layout, offset and stride; any mix with a heap operand, and an output that overlaps an input, take the copying path. Skipped, saying why,
 * where the bundled library cannot load.
 */
class ZeroCopyTest {
    private static final LinearAlgebra JAVA = DrishtiMath.javaLinearAlgebra();
    private static LinearAlgebra nativeKernels;

    @BeforeAll
    static void load() {
        assumeTrue(DrishtiMath.mode() == DrishtiMath.Mode.AUTO, "the java-only lane: every native is switched off");
        OpenBlasProvider p = new OpenBlasProvider();
        assumeTrue(p.linearAlgebra() != null, () -> "OpenBLAS is not loaded here: " + p.nativeInfo().reason());
        nativeKernels = new OpenBlasLinearAlgebra();
    }

    private static DoubleBuffer direct(double[] values, int offset) {
        DoubleBuffer b = ByteBuffer.allocateDirect((values.length + offset + 3) * 8).order(ByteOrder.nativeOrder()).asDoubleBuffer();
        b.position(offset);
        b.put(values);
        b.position(offset);
        b.limit(offset + values.length);
        return b;
    }

    private static double[] random(long seed, int n) {
        return Parity.random(new SplittableRandom(seed), n);
    }

    @Test
    void theAddressOfAViewIsTheBaseAndThePosition() {
        DoubleBuffer b = direct(random(1, 40), 0);
        DirectView at0 = Mat.rowMajor(b, 4, 10).direct().orElseThrow();
        b.position(7);
        DirectView at7 = Mat.rowMajor(b, 3, 10).direct().orElseThrow();
        assertEquals(56, OpenBlasKernels.start(at7) - OpenBlasKernels.start(at0));
        assertTrue(OpenBlasKernels.overlap(at0, at7));
        assertFalse(OpenBlasKernels.overlap(Mat.rowMajor(direct(random(2, 10), 0), 1, 10).direct().orElseThrow(), at0));
    }

    @Test
    void gemmOverEveryLayoutAndOffsetAgreesWithJava() {
        int m = 7;
        int k = 5;
        int n = 6;
        double[] ad = random(11, m * k);
        double[] bd = random(12, k * n);
        for (boolean aRows : new boolean[] {true, false}) {
            for (boolean bRows : new boolean[] {true, false}) {
                for (int offset : new int[] {0, 3}) {
                    Mat a = aRows ? Mat.rowMajor(direct(ad, offset), m, k) : Mat.colMajor(direct(ad, offset), m, k);
                    Mat b = bRows ? Mat.rowMajor(direct(bd, offset), k, n) : Mat.colMajor(direct(bd, offset), k, n);
                    MutableMat c = MutableMat.zeros(m, n);
                    MutableMat cd = colMajorDirect(m, n, offset);
                    MutableMat want = MutableMat.zeros(m, n);
                    nativeKernels.gemm(1.5, a, b, 0.0, cd);
                    JAVA.gemm(1.5, a, b, 0.0, want);
                    String what = "A " + (aRows ? "rows" : "cols") + ", B " + (bRows ? "rows" : "cols") + ", offset " + offset;
                    assertNull(Parity.close(what, cd.asMat().toRowMajorArray(), want.asMat().toRowMajorArray()), what);
                    nativeKernels.gemm(1.5, a, b, 0.0, c);            // a heap output: the copying path, the same numbers
                    assertNull(Parity.close(what + " heap C", c.asMat().toRowMajorArray(), want.asMat().toRowMajorArray()), what);
                }
            }
        }
    }

    private static MutableMat colMajorDirect(int m, int n, int offset) {
        DoubleBuffer b = direct(new double[m * n], offset);
        return MutableMat.colMajor(b, m, n);
    }

    @Test
    void aBetaIsAppliedToADirectOutputInPlace() {
        double[] ad = random(21, 16);
        double[] cd = random(22, 16);
        Mat a = Mat.colMajor(direct(ad, 1), 4, 4);
        MutableMat c = MutableMat.colMajor(direct(cd, 2), 4, 4);
        MutableMat want = MutableMat.colMajor(cd.clone(), 4, 4);
        nativeKernels.gemm(2.0, a, a, 0.5, c);
        JAVA.gemm(2.0, a, a, 0.5, want);
        assertNull(Parity.close("beta", c.asMat().toRowMajorArray(), want.asMat().toRowMajorArray()));
    }

    @Test
    void gemvDotAndAxpyOverStridedDirectVectors() {
        int m = 6;
        int n = 4;
        double[] ad = random(31, m * n);
        double[] xd = random(32, n * 3);
        for (boolean rows : new boolean[] {true, false}) {
            Mat a = rows ? Mat.rowMajor(direct(ad, 2), m, n) : Mat.colMajor(direct(ad, 2), m, n);
            Vec x = Vec.of(direct(xd, 1)).slice(0, 10).strided(3);               // an increment of 3
            MutableVec y = MutableVec.of(direct(random(33, m), 0));
            MutableVec want = MutableVec.of(random(33, m));
            nativeKernels.gemv(1.25, a, x, 0.5, y);
            JAVA.gemv(1.25, a, x, 0.5, want);
            assertNull(Parity.close("gemv " + rows, y.asVec().toArray(), want.asVec().toArray()));
        }
        Vec p = Vec.of(direct(xd, 0)).strided(2);
        Vec q = Vec.of(direct(random(34, 12), 3)).strided(2);
        assertEquals(JAVA.dot(p, q), nativeKernels.dot(p, q), 1e-12);
        MutableVec y = MutableVec.of(direct(random(35, 6), 0));
        MutableVec want = MutableVec.of(random(35, 6));
        nativeKernels.axpy(0.75, Vec.of(direct(xd, 2)).slice(0, 6), y);
        JAVA.axpy(0.75, Vec.of(java.util.Arrays.copyOf(xd, 6)), want);
        assertNull(Parity.close("axpy", y.asVec().toArray(), want.asVec().toArray()));
    }

    @Test
    void aMixOfHeapAndDirectTakesTheCopyingPath() {
        double[] ad = random(41, 12);
        double[] bd = random(42, 12);
        Mat a = Mat.rowMajor(direct(ad, 0), 3, 4);
        Mat b = Mat.rowMajor(bd, 4, 3);
        MutableMat c = colMajorDirect(3, 3, 0);
        MutableMat want = MutableMat.zeros(3, 3);
        nativeKernels.gemm(1.0, a, b, 0.0, c);
        JAVA.gemm(1.0, a, b, 0.0, want);
        assertNull(Parity.close("mixed", c.asMat().toRowMajorArray(), want.asMat().toRowMajorArray()));
    }

    @Test
    void anOutputOverlappingAnInputIsStillRight() {
        double[] d = random(51, 16);
        DoubleBuffer shared = direct(d, 0);
        Mat a = Mat.colMajor(shared, 4, 4);
        MutableMat c = MutableMat.colMajor(shared, 4, 4);            // C is A: BLAS would be undefined, the copying path is not
        MutableMat want = MutableMat.colMajor(d.clone(), 4, 4);
        JAVA.gemm(1.0, Mat.colMajor(d.clone(), 4, 4), Mat.colMajor(d.clone(), 4, 4), 0.0, want);
        nativeKernels.gemm(1.0, a, a, 0.0, c);
        assertNull(Parity.close("overlap", c.asMat().toRowMajorArray(), want.asMat().toRowMajorArray()));
    }

    @Test
    void theGuardedKernelsServeADirectProductNatively() {
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(nativeKernels, JAVA, 0);
        Mat a = Mat.rowMajor(direct(random(61, 100 * 100), 0), 100, 100);
        MutableMat c = colMajorDirect(100, 100, 0);
        MutableMat want = MutableMat.zeros(100, 100);
        g.gemm(1.0, a, a.transpose(), 0.0, c);
        JAVA.gemm(1.0, a, a.transpose(), 0.0, want);
        assertNull(g.tripped());
        assertNull(Parity.close("guarded", c.asMat().toRowMajorArray(), want.asMat().toRowMajorArray()));
    }
}
