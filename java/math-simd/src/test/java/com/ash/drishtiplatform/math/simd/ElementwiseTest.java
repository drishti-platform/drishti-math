/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.simd;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.spi.MathHealth;
import java.util.Random;
import org.junit.jupiter.api.Test;

/** The kernels give the bits of the scalar twin, cold (interpreted) and hot (JIT-compiled and vectorised), at every length and offset. */
class ElementwiseTest {
    private static double[] data(int n, long seed, boolean positive) {
        Random r = new Random(seed);
        double[] a = new double[n];
        for (int i = 0; i < n; i++) {
            a[i] = positive ? 0.5 + r.nextDouble() * 1e3 : r.nextGaussian() * Math.pow(10, r.nextInt(9) - 4);
        }
        if (n > 5) {
            a[1] = Double.NaN;
            a[2] = Double.POSITIVE_INFINITY;
            a[3] = -0.0;
        }
        return a;
    }

    private static void same(double[] expected, double[] actual, String what) {
        for (int i = 0; i < expected.length; i++) {
            assertEquals(Double.doubleToRawLongBits(expected[i]), Double.doubleToRawLongBits(actual[i]), what + " at " + i);
        }
    }

    @Test
    void everyKernelEqualsItsScalarTwinAtEveryLengthAndOffset() {
        for (int n : new int[] {0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 100, 1023, 4096}) {
            for (int off : new int[] {0, 3}) {
                double[] a = data(n + off, 1, false);
                double[] b = data(n + off, 2, true);
                double[] out = new double[n + off];
                double[] ref = new double[n + off];
                Elementwise.add(a, off, b, off, out, off, n);
                for (int i = 0; i < n; i++) {
                    ref[off + i] = a[off + i] + b[off + i];
                }
                same(ref, out, "add n=" + n);
                Elementwise.sub(a, off, b, off, out, off, n);
                for (int i = 0; i < n; i++) {
                    ref[off + i] = a[off + i] - b[off + i];
                }
                same(ref, out, "sub n=" + n);
                Elementwise.mul(a, off, b, off, out, off, n);
                for (int i = 0; i < n; i++) {
                    ref[off + i] = a[off + i] * b[off + i];
                }
                same(ref, out, "mul n=" + n);
                Elementwise.div(a, off, b, off, out, off, n);
                for (int i = 0; i < n; i++) {
                    ref[off + i] = a[off + i] / b[off + i];
                }
                same(ref, out, "div n=" + n);
                double[] y = b.clone();
                double[] yr = b.clone();
                Elementwise.axpy(0.1, a, off, y, off, n);
                for (int i = 0; i < n; i++) {
                    double p = 0.1 * a[off + i];
                    yr[off + i] = yr[off + i] + p;
                }
                same(yr, y, "axpy n=" + n);
                Elementwise.sqrt(b, off, out, off, n);
                for (int i = 0; i < n; i++) {
                    ref[off + i] = Math.sqrt(b[off + i]);
                }
                same(ref, out, "sqrt n=" + n);
                Elementwise.abs(a, off, out, off, n);
                for (int i = 0; i < n; i++) {
                    ref[off + i] = Math.abs(a[off + i]);
                }
                same(ref, out, "abs n=" + n);
                Elementwise.clamp(a, off, -2.0, 5.0, out, off, n);
                for (int i = 0; i < n; i++) {
                    ref[off + i] = Math.min(Math.max(a[off + i], -2.0), 5.0);
                }
                same(ref, out, "clamp n=" + n);
                Elementwise.scale(3.0, a, off, out, off, n);
                for (int i = 0; i < n; i++) {
                    ref[off + i] = 3.0 * a[off + i];
                }
                same(ref, out, "scale n=" + n);
                Elementwise.exp(a, off, out, off, n);
                for (int i = 0; i < n; i++) {
                    ref[off + i] = StrictMath.exp(a[off + i]);
                }
                same(ref, out, "exp n=" + n);
                Elementwise.log(b, off, out, off, n);
                for (int i = 0; i < n; i++) {
                    ref[off + i] = StrictMath.log(b[off + i]);
                }
                same(ref, out, "log n=" + n);
            }
        }
    }

    @Test
    void hotLoopsAfterJitCompilationKeepTheBitsAndInPlaceWorks() {
        double[] a = data(4096, 3, false);
        double[] b = data(4096, 4, true);
        double[] out = new double[4096];
        double[] ref = new double[4096];
        for (int i = 0; i < 4096; i++) {
            ref[i] = a[i] * b[i] + 0.0;
        }
        for (int rep = 0; rep < 30_000; rep++) {
            Elementwise.mul(a, 0, b, 0, out, 0, 4096);
        }
        for (int i = 0; i < 4096; i++) {
            ref[i] = a[i] * b[i];
        }
        same(ref, out, "mul after warm-up");
        double[] p = a.clone();
        double[] pr = a.clone();
        for (int rep = 0; rep < 30_000; rep++) {
            Elementwise.add(p, 0, b, 0, p, 0, 4096);
        }
        for (int rep = 0; rep < 30_000; rep++) {
            for (int i = 0; i < 4096; i++) {
                pr[i] = pr[i] + b[i];
            }
        }
        same(pr, p, "in-place add after warm-up");
    }

    @Test
    void argumentsAreCheckedOnce() {
        double[] a = new double[8];
        assertThrows(IndexOutOfBoundsException.class, () -> Elementwise.add(a, 4, a, 0, a, 0, 5));
        assertThrows(IndexOutOfBoundsException.class, () -> Elementwise.add(a, 0, a, 0, a, 0, -1));
        assertThrows(IllegalArgumentException.class, () -> Elementwise.clamp(a, 0, 2.0, 1.0, a, 0, 8));
    }

    @Test
    void healthSaysTheModeInWords() {
        assertEquals(MathHealth.State.UP, SimdHealth.health().state());
        assertTrue(SimdHealth.mode().contains("Vector API not enabled"));
    }
}
