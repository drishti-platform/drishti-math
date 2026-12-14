/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import java.util.SplittableRandom;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * The native kernels against the Java ones on seeded random data: products to a relative 1e-12, factorisations by their backward errors. Skipped,
 * saying why, where the bundled library cannot load (an unsupported platform, or no unpack folder named). LAPACKE being present in the pinned jar is
 * itself tested here: every factorisation below runs through it.
 */
class OpenBlasParityTest {
    private static final LinearAlgebra JAVA = DrishtiMath.javaLinearAlgebra();
    private static LinearAlgebra nativeKernels;

    @BeforeAll
    static void load() {
        assumeTrue(DrishtiMath.mode() == DrishtiMath.Mode.AUTO, "the java-only lane: every native is switched off");
        OpenBlasProvider p = new OpenBlasProvider();
        assumeTrue(p.linearAlgebra() != null, () -> "OpenBLAS is not loaded here: " + p.nativeInfo().reason());
        nativeKernels = new OpenBlasLinearAlgebra();
    }

    @Test
    void everyKernelAgreesAtManySizesAndSeeds() {
        int[] sizes = {1, 2, 3, 4, 5, 8, 17, 24, 33, 64, 100};
        for (int size : sizes) {
            for (long seed = 1; seed <= 3; seed++) {
                assertNull(Parity.compare(nativeKernels, JAVA, seed * 7919 + size, size), "size " + size + " seed " + seed);
            }
        }
    }

    @Test
    void theGuardedKernelsServeNativeAndAgree() {
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(nativeKernels, JAVA, 0);
        assertNull(g.selfTest());
        assertTrue(g.isNative());
        assertNull(Parity.compare(g, JAVA, 99, 40));
        assertNull(g.tripped());
    }

    @Test
    void aLargerProductAgreesToARelative1e12() {
        int n = 300;
        SplittableRandom r = new SplittableRandom(5);
        Mat a = Mat.rowMajor(Parity.random(r, n * n), n, n);
        Mat b = Mat.rowMajor(Parity.random(r, n * n), n, n);
        MutableMat c1 = MutableMat.zeros(n, n);
        MutableMat c2 = MutableMat.zeros(n, n);
        nativeKernels.gemm(1.0, a, b, 0.0, c1);
        JAVA.gemm(1.0, a, b, 0.0, c2);
        assertNull(Parity.close("gemm 300", c1.asMat().toRowMajorArray(), c2.asMat().toRowMajorArray()));
    }

    @Test
    void betaZeroDoesNotReadTheOutput() {
        Mat a = Mat.ofRows(new double[] {1, 2}, new double[] {3, 4});
        MutableMat c = MutableMat.rowMajor(new double[] {Double.NaN, Double.NaN, Double.NaN, Double.NaN}, 2, 2);
        nativeKernels.gemm(1.0, a, a, 0.0, c);
        assertArrayEquals(new double[] {7, 10, 15, 22}, c.asMat().toRowMajorArray());
    }

    @Test
    void stridedAndTransposedViewsAreHandled() {
        Mat a = Mat.ofRows(new double[] {1, 2, 3}, new double[] {4, 5, 6});
        MutableMat c1 = MutableMat.zeros(3, 3);
        MutableMat c2 = MutableMat.zeros(3, 3);
        nativeKernels.gemm(1.0, a.transpose(), a, 0.0, c1);
        JAVA.gemm(1.0, a.transpose(), a, 0.0, c2);
        assertArrayEquals(c2.asMat().toRowMajorArray(), c1.asMat().toRowMajorArray(), 1e-12);
        Mat s = Mat.colMajor(new double[] {4, 2, 2, 3}, 2, 2);
        assertEquals(JAVA.cholesky(s).get(1, 1), nativeKernels.cholesky(s).get(1, 1), 1e-14);
    }

    @Test
    void notPositiveDefiniteIsRefusedInWords() {
        Mat notPd = Mat.ofRows(new double[] {1, 2}, new double[] {2, 1});
        MathException e = assertThrows(MathException.class, () -> nativeKernels.cholesky(notPd));
        assertTrue(e.getMessage().contains("not positive definite"), e.getMessage());
    }

    @Test
    void anExactlySingularMatrixIsFlagged() {
        Mat s = Mat.ofRows(new double[] {1, 2}, new double[] {2, 4});
        assertTrue(nativeKernels.lu(s).singular());
        assertEquals(JAVA.lu(s).singular(), nativeKernels.lu(s).singular());
    }

    @Test
    void emptyMatricesAreHandled() {
        Mat e = Mat.rowMajor(new double[0], 0, 0);
        assertEquals(0, nativeKernels.cholesky(e).rows());
        assertEquals(0, nativeKernels.lu(e).permutation().length);
        assertEquals(0, nativeKernels.symmetricEigen(e).values().length);
        assertEquals(0, nativeKernels.svd(Mat.rowMajor(new double[0], 0, 3)).values().length);
        assertEquals(0, nativeKernels.qr(Mat.rowMajor(new double[0], 3, 0)).r().rows());
    }
}
