/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;

import org.junit.jupiter.api.Test;

/** The {@code double[]} seam's Java kernels: the reference loop orders, written out longhand, and the entry point's selection. */
class ArrayBlasSeamTest {
    private static double[] fill(int n, int seed) {
        double[] v = new double[n];
        long s = 0x9E3779B97F4A7C15L * seed;
        for (int i = 0; i < n; i++) {
            s ^= s << 13;
            s ^= s >>> 7;
            s ^= s << 17;
            v[i] = ((s >>> 11) * 0x1.0p-53 - 0.5) * Math.pow(10, i % 5);
        }
        return v;
    }

    @Test
    void dotAddsInIndexOrderFromZero() {
        double[] x = fill(1000, 1);
        double[] y = fill(1000, 2);
        double s = 0;
        for (int i = 0; i < x.length; i++) {
            s += x[i] * y[i];
        }
        assertEquals(Double.doubleToRawLongBits(s), Double.doubleToRawLongBits(JavaArrayBlas.INSTANCE.ddot(1000, x, 0, y, 0)));
    }

    @Test
    void gemmEqualsTheLonghandReferenceOrder() {
        int m = 9;
        int n = 13;
        int k = 17;
        double[] a = fill(m * k, 3);
        double[] b = fill(k * n, 4);
        double[] c = new double[m * n];
        JavaArrayBlas.INSTANCE.dgemm(false, false, m, n, k, 1.0, a, 0, m, b, 0, k, 0.0, c, 0, m);
        double[] want = new double[m * n];
        for (int j = 0; j < n; j++) {
            for (int l = 0; l < k; l++) {
                double blj = b[l + j * k];
                if (blj == 0) {
                    continue;
                }
                for (int i = 0; i < m; i++) {
                    want[i + j * m] += blj * a[i + l * m];
                }
            }
        }
        for (int i = 0; i < c.length; i++) {
            assertEquals(Double.doubleToRawLongBits(want[i]), Double.doubleToRawLongBits(c[i]), "cell " + i);
        }
    }

    @Test
    void betaZeroIgnoresNaNInTheOutput() {
        double[] c = {Double.NaN, Double.NaN};
        JavaArrayBlas.INSTANCE.dgemm(false, false, 2, 1, 1, 1.0, new double[] {2, 3}, 0, 2, new double[] {5}, 0, 1, 0.0, c, 0, 2);
        assertArrayEquals(new double[] {10.0, 15.0}, c, 0.0);
    }

    @Test
    void theEntryPointFollowsTheMode() {
        DrishtiMath.Mode before = DrishtiMath.mode();
        try {
            DrishtiMath.setMode(DrishtiMath.Mode.JAVA);
            assertFalse(DrishtiMath.arrayBlas().isNative());
            assertEquals("java", DrishtiMath.arrayBlas().name());
            assertSame(JavaArrayBlas.INSTANCE, DrishtiMath.javaArrayBlas());
        } finally {
            DrishtiMath.setMode(before);
        }
    }
}
