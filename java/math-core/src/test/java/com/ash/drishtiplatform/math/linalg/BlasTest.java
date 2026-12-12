/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;

class BlasTest {
    static double[] random(int n, long seed) {
        SplittableRandom r = new SplittableRandom(seed);
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = r.nextDouble() * 2 - 1;
        }
        return x;
    }

    @Test
    void level1Updates() {
        MutableVec y = MutableVec.of(new double[] {1, 2, 3});
        Blas.axpy(2.0, Vec.of(10, 20, 30), y);
        assertArrayEquals(new double[] {21, 42, 63}, y.asVec().toArray());
        Blas.scal(0.5, y);
        assertArrayEquals(new double[] {10.5, 21, 31.5}, y.asVec().toArray());
        assertThrows(IllegalArgumentException.class, () -> Blas.axpy(1, Vec.of(1), y));
    }

    @Test
    void gemvKnownAnswerAndBetaZeroIgnoresNaN() {
        Mat a = Mat.ofRows(new double[] {1, 2}, new double[] {3, 4}, new double[] {5, 6});
        MutableVec y = MutableVec.of(new double[] {Double.NaN, 1, 1});
        Blas.gemv(1.0, a, Vec.of(1, 1), 0.0, y);
        assertArrayEquals(new double[] {3, 7, 11}, y.asVec().toArray());
        Blas.gemv(2.0, a, Vec.of(1, 1), 1.0, y);
        assertArrayEquals(new double[] {9, 21, 33}, y.asVec().toArray());
    }

    @Test
    void gerRankOneUpdate() {
        MutableMat a = MutableMat.zeros(2, 3);
        Blas.ger(2.0, Vec.of(1, 2), Vec.of(1, 10, 100), a);
        assertArrayEquals(new double[] {2, 20, 200, 4, 40, 400}, a.asMat().toRowMajorArray());
    }

    @Test
    void gemmKnownAnswer() {
        Mat a = Mat.ofRows(new double[] {1, 2, 3}, new double[] {4, 5, 6});
        Mat b = Mat.ofRows(new double[] {7, 8}, new double[] {9, 10}, new double[] {11, 12});
        MutableMat c = MutableMat.zeros(2, 2);
        Blas.gemm(1.0, a, b, 0.0, c);
        assertArrayEquals(new double[] {58, 64, 139, 154}, c.asMat().toRowMajorArray());
        Blas.gemm(1.0, a, b, 1.0, c);
        assertArrayEquals(new double[] {116, 128, 278, 308}, c.asMat().toRowMajorArray());
    }

    @Test
    void gemmCellsAreBitIdenticalToTheDotProductOfRowAndColumn() {
        int m = 37;
        int k = 300; // more than two blocks, and 37 is not a tile multiple
        int n = 41;
        Mat a = Mat.rowMajor(random(m * k, 1), m, k);
        Mat b = Mat.colMajor(random(k * n, 2), k, n);
        MutableMat c = MutableMat.zeros(m, n);
        Blas.gemm(1.0, a, b, 0.0, c);
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double d = Reduce.dot(a.row(i), b.col(j));
                assertEquals(Double.doubleToLongBits(d), Double.doubleToLongBits(c.get(i, j)), "cell " + i + "," + j);
            }
        }
    }

    @Test
    void gemmWithTransposeViewsAndEmptyInner() {
        Mat a = Mat.ofRows(new double[] {1, 2, 3}, new double[] {4, 5, 6});
        MutableMat c = MutableMat.zeros(3, 3);
        Blas.gemm(1.0, a.transpose(), a, 0.0, c); // A^T A
        assertArrayEquals(new double[] {17, 22, 27, 22, 29, 36, 27, 36, 45}, c.asMat().toRowMajorArray());
        MutableMat e = MutableMat.rowMajor(new double[] {Double.NaN, 2, 3, 4}, 2, 2);
        Blas.gemm(1.0, Mat.rowMajor(new double[0], 2, 0), Mat.rowMajor(new double[0], 0, 2), 0.0, e);
        assertArrayEquals(new double[4], e.asMat().toRowMajorArray());
        assertThrows(IllegalArgumentException.class, () -> Blas.gemm(1.0, a, a, 0.0, MutableMat.zeros(2, 2)));
    }
}
