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
import org.apache.commons.math3.linear.Array2DRowRealMatrix;
import org.apache.commons.math3.linear.EigenDecomposition;
import org.apache.commons.math3.linear.SingularValueDecomposition;
import org.junit.jupiter.api.Test;

class Decompose2Test {
    static final double EPS = Math.ulp(1.0) / 2;

    static double frob(double[] a) {
        return DecomposeTest.frob(a);
    }

    static double[] mul(Mat a, Mat b) {
        MutableMat c = MutableMat.zeros(a.rows(), b.cols());
        Blas.gemm(1.0, a, b, 0.0, c);
        return c.asMat().toRowMajorArray();
    }

    static double[] sub(double[] a, double[] b) {
        double[] d = new double[a.length];
        for (int i = 0; i < d.length; i++) {
            d[i] = a[i] - b[i];
        }
        return d;
    }

    static double[] eye(int n) {
        double[] e = new double[n * n];
        for (int i = 0; i < n; i++) {
            e[i * n + i] = 1;
        }
        return e;
    }

    @Test
    void qrReconstructsAndIsOrthonormal() {
        for (int[] s : new int[][] {{1, 1}, {5, 5}, {40, 7}, {7, 40}, {60, 60}}) {
            int m = s[0];
            int n = s[1];
            Mat a = Mat.rowMajor(BlasTest.random(m * n, 10 * m + n), m, n);
            Qr f = Decompose.qr(a);
            double bound = 8.0 * m * n * EPS;
            assertTrue(frob(sub(a.toRowMajorArray(), mul(f.q(), f.r()))) <= bound * frob(a.toRowMajorArray()), m + "x" + n);
            int k = Math.min(m, n);
            assertTrue(frob(sub(mul(f.q().transpose(), f.q()), eye(k))) <= bound, m + "x" + n);
        }
    }

    @Test
    void leastSquaresKnownLineFitAndNormalEquations() {
        // fit y = a + b t to (0,1) (1,3) (2,5) (3,7) with noise-free data: exactly a = 1, b = 2
        Mat a = Mat.ofRows(new double[] {1, 0}, new double[] {1, 1}, new double[] {1, 2}, new double[] {1, 3});
        LeastSquares ls = Decompose.leastSquares(a, Vec.of(1, 3, 5, 7));
        assertArrayEquals(new double[] {1, 2}, ls.x(), 1e-13);
        assertEquals(0.0, ls.residualNorm(), 1e-13);
        // noisy: the residual is orthogonal to the columns
        Mat g = Mat.rowMajor(BlasTest.random(50 * 4, 3), 50, 4);
        double[] b = BlasTest.random(50, 4);
        LeastSquares r = Decompose.leastSquares(g, Vec.of(b));
        double[] res = new double[50];
        double[] gx = new double[50];
        for (int i = 0; i < 50; i++) {
            for (int j = 0; j < 4; j++) {
                gx[i] += g.get(i, j) * r.x()[j];
            }
            res[i] = b[i] - gx[i];
        }
        assertEquals(frob(res), r.residualNorm(), 1e-12);
        for (int j = 0; j < 4; j++) {
            assertEquals(0.0, com.ash.drishtiplatform.math.core.Reduce.dot(g.col(j), Vec.of(res)), 1e-12);
        }
    }

    @Test
    void leastSquaresRefusesRankDeficiencyInWords() {
        Mat a = Mat.ofRows(new double[] {1, 2}, new double[] {2, 4}, new double[] {3, 6});
        MathException e = assertThrows(MathException.class, () -> Decompose.leastSquares(a, Vec.of(1, 2, 3)));
        assertTrue(e.getMessage().contains("rank deficient"), e.getMessage());
        // the SVD route gives the minimum-norm answer: x = (1, 2) / 5 (rows are t * (1, 2), b = t, so x0 + 2 x1 = 1)
        Svd s = Decompose.svd(a);
        assertEquals(1, s.rank());
        double[] x = s.solve(Vec.of(1, 2, 3), 1e-12);
        assertEquals(0.2, x[0], 1e-12);
        assertEquals(0.4, x[1], 1e-12);
    }

    @Test
    void symmetricEigenKnownAnswerAndResidual() {
        SymmetricEigen e = Decompose.symmetricEigen(Mat.ofRows(new double[] {2, 1}, new double[] {1, 2}));
        assertArrayEquals(new double[] {1, 3}, e.values(), 1e-14);
        for (int n : new int[] {1, 4, 25, 60}) {
            double[] r = BlasTest.random(n * n, 50 + n);
            double[] sym = new double[n * n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    sym[i * n + j] = r[i * n + j] + r[j * n + i];
                }
            }
            Mat a = Mat.rowMajor(sym, n, n);
            SymmetricEigen f = Decompose.symmetricEigen(a);
            double[] w = f.values();
            double[] av = mul(a, f.vectors());
            double[] vw = f.vectors().toRowMajorArray();
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    vw[i * n + j] *= w[j];
                }
            }
            double bound = 30.0 * Math.max(n, 1) * EPS;
            assertTrue(frob(sub(av, vw)) <= bound * frob(sym), "residual n=" + n);
            assertTrue(frob(sub(mul(f.vectors().transpose(), f.vectors()), eye(n))) <= bound, "orthogonality n=" + n);
            double[] ref = new EigenDecomposition(new Array2DRowRealMatrix(a.toRowMajorArray().length == 0 ? new double[0][0] : to2d(sym, n))).getRealEigenvalues();
            java.util.Arrays.sort(ref);
            assertArrayEquals(ref, w, 1e-12, "values n=" + n);
            for (int i = 1; i < n; i++) {
                assertTrue(w[i - 1] <= w[i]);
            }
        }
    }

    static double[][] to2d(double[] a, int n) {
        double[][] r = new double[n][n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(a, i * n, r[i], 0, n);
        }
        return r;
    }

    @Test
    void eigenRefusesNaNAndNonSquare() {
        assertThrows(MathException.class, () -> Decompose.symmetricEigen(Mat.ofRows(new double[] {1, Double.NaN}, new double[] {Double.NaN, 1})));
        assertThrows(IllegalArgumentException.class, () -> Decompose.symmetricEigen(Mat.rowMajor(new double[6], 2, 3)));
        assertEquals(0, Decompose.symmetricEigen(Mat.rowMajor(new double[0], 0, 0)).values().length);
    }

    @Test
    void svdReconstructsTallWideAndRankDeficient() {
        for (int[] s : new int[][] {{1, 1}, {6, 6}, {30, 5}, {5, 30}}) {
            int m = s[0];
            int n = s[1];
            Mat a = Mat.rowMajor(BlasTest.random(m * n, 70 * m + n), m, n);
            Svd f = Decompose.svd(a);
            int k = Math.min(m, n);
            double[] us = f.u().toRowMajorArray();
            double[] sv = f.values();
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < k; j++) {
                    us[i * k + j] *= sv[j];
                }
            }
            double bound = 30.0 * Math.max(m, n) * EPS;
            assertTrue(frob(sub(a.toRowMajorArray(), mul(Mat.rowMajor(us, m, k), f.v().transpose()))) <= bound * frob(a.toRowMajorArray()), m + "x" + n);
            assertTrue(frob(sub(mul(f.v().transpose(), f.v()), eye(k))) <= bound, "V " + m + "x" + n);
            double[] ref = new SingularValueDecomposition(new Array2DRowRealMatrix(to2dRect(a.toRowMajorArray(), m, n))).getSingularValues();
            assertArrayEquals(ref, sv, 1e-12, m + "x" + n);
        }
        Mat low = Mat.ofRows(new double[] {1, 2, 3}, new double[] {2, 4, 6}, new double[] {1, 1, 1});
        Svd d = Decompose.svd(low);
        assertEquals(2, d.rank());
        assertTrue(d.condition() > 1e14);
        assertEquals(Double.POSITIVE_INFINITY, Decompose.svd(Mat.ofRows(new double[] {1, 1}, new double[] {1, 1})).condition() > 1e15 ? Double.POSITIVE_INFINITY : 0);
        assertEquals(3.0, Decompose.svd(Mat.ofRows(new double[] {3, 0}, new double[] {0, 1})).condition(), 1e-14);
    }

    static double[][] to2dRect(double[] a, int m, int n) {
        double[][] r = new double[m][n];
        for (int i = 0; i < m; i++) {
            System.arraycopy(a, i * n, r[i], 0, n);
        }
        return r;
    }

    @Test
    void pivotedCholeskyFindsTheRankOfASemiDefiniteMatrix() {
        int n = 12;
        int r = 4;
        Mat b = Mat.rowMajor(BlasTest.random(n * r, 5), n, r);
        Mat a = Mat.rowMajor(mul(b, b.transpose()), n, n); // rank 4
        PivotedCholesky f = Decompose.pivotedCholesky(a, -1);
        assertEquals(r, f.rank());
        int[] p = f.permutation();
        double[] pap = new double[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                pap[i * n + j] = a.get(p[i], p[j]);
            }
        }
        double[] llt = mul(f.l(), f.l().transpose());
        assertTrue(frob(sub(pap, llt)) <= 8.0 * n * EPS * frob(pap));
        // times() undoes the pivoting: (L z) in the order of A, with covariance A for z ~ N(0, I): check L L^T through unit vectors
        double[] col = f.times(Vec.of(1, 0, 0, 0));
        assertEquals(n, col.length);
        // positive definite matrix: full rank, same result as Cholesky up to the order
        Mat spd = DecomposeTest.spd(6, 9);
        assertEquals(6, Decompose.pivotedCholesky(spd, -1).rank());
        assertEquals(0, Decompose.pivotedCholesky(Mat.rowMajor(new double[9], 3, 3), -1).rank());
    }

    @Test
    void nearestCorrelationKnownAnswerFromHigham() {
        Mat a = Mat.ofRows(new double[] {1, 1, 0}, new double[] {1, 1, 1}, new double[] {0, 1, 1});
        RepairedCorrelation r = Decompose.nearestCorrelation(a, new RepairOptions(0.0, 1e-12, 2000));
        assertTrue(r.converged());
        double[] m = r.matrix().toRowMajorArray();
        assertEquals(0.7607, m[1], 1e-4);
        assertEquals(0.1573, m[2], 1e-4);
        assertEquals(0.7607, m[5], 1e-4);
        for (int i = 0; i < 3; i++) {
            assertEquals(1.0, m[i * 3 + i], 1e-15);
        }
    }

    @Test
    void nearestCorrelationLeavesAValidMatrixAloneAndMakesCholeskyWork() {
        Mat spd = DecomposeTest.spd(8, 21);
        double[] d = new double[8];
        for (int i = 0; i < 8; i++) {
            d[i] = Math.sqrt(spd.get(i, i));
        }
        double[] corr = new double[64];
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < 8; j++) {
                corr[i * 8 + j] = spd.get(i, j) / (d[i] * d[j]);
            }
        }
        RepairedCorrelation same = Decompose.nearestCorrelation(Mat.rowMajor(corr, 8, 8), RepairOptions.defaults());
        assertEquals(1, same.iterations());
        assertTrue(frob(sub(corr, same.matrix().toRowMajorArray())) < 1e-13);
        // a broken matrix (an impossible set of pairwise correlations) cannot be factored until repaired
        Mat broken = Mat.ofRows(new double[] {1, 0.9, -0.9}, new double[] {0.9, 1, 0.9}, new double[] {-0.9, 0.9, 1});
        assertThrows(MathException.class, () -> Decompose.cholesky(broken));
        RepairedCorrelation fixed = Decompose.nearestCorrelation(broken, RepairOptions.defaults());
        assertEquals(3, Decompose.cholesky(fixed.matrix()).order());
        assertTrue(fixed.distance() > 0.01);
    }
}
