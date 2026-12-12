/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.Vec;
import org.junit.jupiter.api.Test;

class DecomposeTest {
    static final double EPS = Math.ulp(1.0) / 2;

    static double frob(double[] a) {
        double s = 0;
        for (double v : a) {
            s += v * v;
        }
        return Math.sqrt(s);
    }

    /** A random symmetric positive definite matrix B B^T + n I. */
    static Mat spd(int n, long seed) {
        Mat b = Mat.rowMajor(BlasTest.random(n * n, seed), n, n);
        MutableMat c = MutableMat.zeros(n, n);
        Blas.gemm(1.0, b, b.transpose(), 0.0, c);
        for (int i = 0; i < n; i++) {
            c.set(i, i, c.get(i, i) + n);
        }
        return c.asMat();
    }

    @Test
    void choleskyKnownAnswer() {
        Mat a = Mat.ofRows(new double[] {4, 12, -16}, new double[] {12, 37, -43}, new double[] {-16, -43, 98});
        Cholesky f = Decompose.cholesky(a);
        assertArrayEquals(new double[] {2, 0, 0, 6, 1, 0, -8, 5, 3}, f.l().toRowMajorArray());
        assertEquals(Math.log(36.0), f.logDeterminant(), 1e-12); // det = (2 * 1 * 3)^2
        assertArrayEquals(new double[] {1, 2, 3}, f.solve(Vec.of(-20, -43, 192)), 1e-12); // b = A (1, 2, 3)
    }

    @Test
    void choleskySolvesAndFactorsWithinTheBackwardErrorBound() {
        for (int n : new int[] {1, 2, 5, 30, 90}) {
            Mat a = spd(n, 100 + n);
            Cholesky f = Decompose.cholesky(a);
            MutableMat llt = MutableMat.zeros(n, n);
            Blas.gemm(1.0, f.l(), f.l().transpose(), 0.0, llt);
            double[] d = new double[n * n];
            double[] ra = a.toRowMajorArray();
            double[] rl = llt.asMat().toRowMajorArray();
            for (int i = 0; i < d.length; i++) {
                d[i] = ra[i] - rl[i];
            }
            assertTrue(frob(d) <= 8 * n * EPS * frob(ra), "n=" + n);
            double[] x = BlasTest.random(n, 7);
            double[] b = new double[n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    b[i] += ra[i * n + j] * x[j];
                }
            }
            double[] got = f.solve(Vec.of(b));
            for (int i = 0; i < n; i++) {
                assertEquals(x[i], got[i], 1e-10, "n=" + n);
            }
        }
    }

    @Test
    void choleskyReportsWhatFailed() {
        MathException e = assertThrows(MathException.class, () -> Decompose.cholesky(Mat.ofRows(new double[] {1, 2}, new double[] {2, 1})));
        assertTrue(e.getMessage().contains("not positive definite") && e.getMessage().contains("row 1"), e.getMessage());
        assertThrows(MathException.class, () -> Decompose.cholesky(Mat.ofRows(new double[] {Double.NaN})));
        assertThrows(IllegalArgumentException.class, () -> Decompose.cholesky(Mat.rowMajor(new double[6], 2, 3)));
    }

    @Test
    void luKnownAnswerSolveAndDeterminant() {
        Mat a = Mat.ofRows(new double[] {0, 2, 1}, new double[] {1, 1, 1}, new double[] {2, 1, 0});
        Lu f = Decompose.lu(a);
        assertEquals(3.0, f.determinant(), 1e-14);
        // x = (1, 2, 3): b = A x
        double[] b = {7, 6, 4};
        assertArrayEquals(new double[] {1, 2, 3}, Decompose.solve(a, Vec.of(b)), 1e-14);
        assertFalse(f.isSingular());
    }

    @Test
    void luResidualOnRandomMatrices() {
        for (int n : new int[] {1, 3, 20, 80}) {
            Mat a = Mat.rowMajor(BlasTest.random(n * n, 300 + n), n, n);
            Lu f = Decompose.lu(a);
            double[] p = f.packed().toRowMajorArray();
            double[] l = new double[n * n];
            double[] u = new double[n * n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    if (j < i) {
                        l[i * n + j] = p[i * n + j];
                    } else {
                        u[i * n + j] = p[i * n + j];
                    }
                }
                l[i * n + i] = 1.0;
            }
            MutableMat lu = MutableMat.zeros(n, n);
            Blas.gemm(1.0, Mat.rowMajor(l, n, n), Mat.rowMajor(u, n, n), 0.0, lu);
            double[] ra = a.toRowMajorArray();
            double[] rlu = lu.asMat().toRowMajorArray();
            int[] perm = f.permutation();
            double[] d = new double[n * n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    d[i * n + j] = ra[perm[i] * n + j] - rlu[i * n + j];
                }
            }
            assertTrue(frob(d) <= 8 * n * EPS * frob(ra), "n=" + n);
        }
    }

    @Test
    void singularMatrixIsReported() {
        Mat a = Mat.ofRows(new double[] {1, 2}, new double[] {2, 4});
        Lu f = Decompose.lu(a);
        assertTrue(f.isSingular());
        assertEquals(0.0, f.determinant());
        assertThrows(MathException.class, () -> f.solve(Vec.of(1, 2)));
    }
}
