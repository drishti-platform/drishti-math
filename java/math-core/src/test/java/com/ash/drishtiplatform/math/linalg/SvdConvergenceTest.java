/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.Mat;
import java.util.Random;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Regression: the one-sided Jacobi stopping test must be met on ordinary seeded Gaussian matrices (it once threw "did not converge"). */
class SvdConvergenceTest {
    static final double EPS = Math.ulp(1.0) / 2;

    static void check(Mat a, String what) {
        int m = a.rows();
        int n = a.cols();
        int k = Math.min(m, n);
        Svd f = Decompose.svd(a);
        double[] us = f.u().toRowMajorArray();
        double[] sv = f.values();
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < k; j++) {
                us[i * k + j] *= sv[j];
            }
        }
        double bound = 30.0 * Math.max(m, n) * EPS;
        double fa = Decompose2Test.frob(a.toRowMajorArray());
        assertTrue(Decompose2Test.frob(Decompose2Test.sub(a.toRowMajorArray(), Decompose2Test.mul(Mat.rowMajor(us, m, k), f.v().transpose()))) <= bound * Math.max(fa, 1e-300), "reconstruction " + what);
        assertTrue(Decompose2Test.frob(Decompose2Test.sub(Decompose2Test.mul(f.v().transpose(), f.v()), Decompose2Test.eye(k))) <= bound, "V orthogonality " + what);
        for (int i = 1; i < sv.length; i++) {
            assertTrue(sv[i - 1] >= sv[i] && sv[i] >= 0, "order " + what);
        }
    }

    static Mat gauss(int m, int n, long seed) {
        Random r = new Random(seed);
        double[] d = new double[m * n];
        for (int i = 0; i < d.length; i++) {
            d[i] = r.nextGaussian();
        }
        return Mat.rowMajor(d, m, n);
    }

    @Test
    void seededGaussianMatricesConverge() {
        for (long seed : new long[] {1, 7, 42}) {
            for (int n = 1; n <= 100; n++) {
                check(gauss(24, n, seed * 1000 + n), "24x" + n + " seed " + seed);
                check(gauss(n, n, seed * 1000 + n), n + "x" + n + " seed " + seed);
            }
        }
    }

    @Test
    void illConditionedGradedColumnsConverge() {
        for (long seed : new long[] {1, 2, 3}) {
            Mat g = gauss(24, 12, seed);
            double[] d = g.toRowMajorArray();
            for (int j = 0; j < 12; j++) {
                for (int i = 0; i < 24; i++) {
                    d[i * 12 + j] *= Math.pow(10, -1.5 * j);
                }
            }
            Mat a = Mat.rowMajor(d, 24, 12);
            check(a, "graded seed " + seed);
            assertTrue(Decompose.svd(a).condition() > 1e12);
        }
    }

    @Test
    void rankDeficientAndZeroColumnsConverge() {
        Mat g = gauss(24, 6, 5);
        double[] d = new double[24 * 9];
        for (int i = 0; i < 24; i++) {
            for (int j = 0; j < 6; j++) {
                d[i * 9 + j] = g.get(i, j);
            }
            d[i * 9 + 6] = g.get(i, 0) + g.get(i, 1); // dependent
            d[i * 9 + 7] = 0.0;                        // zero column
            d[i * 9 + 8] = 1e-300 * g.get(i, 2);        // tiny column
        }
        Mat a = Mat.rowMajor(d, 24, 9);
        check(a, "rank deficient");
        assertEquals(6, Decompose.svd(a).rank());
        check(Mat.rowMajor(new double[24 * 4], 24, 4), "zero matrix");
    }
}
