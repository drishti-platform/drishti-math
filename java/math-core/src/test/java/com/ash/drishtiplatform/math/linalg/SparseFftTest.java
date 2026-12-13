/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.fft.Fft;
import com.ash.drishtiplatform.math.linalg.sparse.CgOptions;
import com.ash.drishtiplatform.math.linalg.sparse.CgResult;
import com.ash.drishtiplatform.math.linalg.sparse.Csr;
import com.ash.drishtiplatform.math.linalg.sparse.Sparse;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class SparseFftTest {
    /** The 1-D Laplacian: tridiagonal 2, -1. */
    static Csr laplacian(int n) {
        int[] r = new int[3 * n];
        int[] c = new int[3 * n];
        double[] v = new double[3 * n];
        int k = 0;
        for (int i = 0; i < n; i++) {
            r[k] = i; c[k] = i; v[k++] = 2;
            if (i > 0) { r[k] = i; c[k] = i - 1; v[k++] = -1; }
            if (i < n - 1) { r[k] = i; c[k] = i + 1; v[k++] = -1; }
        }
        return Csr.fromTriplets(n, n, java.util.Arrays.copyOf(r, k), java.util.Arrays.copyOf(c, k), java.util.Arrays.copyOf(v, k));
    }

    @Test
    void tripletsAreSortedAndDuplicatesAdded() {
        Csr a = Csr.fromTriplets(2, 3, new int[] {1, 0, 1, 0}, new int[] {2, 1, 0, 1}, new double[] {5, 1, 4, 2});
        assertArrayEquals(new int[] {0, 1, 3}, a.rowPointers());
        assertArrayEquals(new int[] {1, 0, 2}, a.columnIndices());
        assertArrayEquals(new double[] {3, 4, 5}, a.values());
        assertThrows(MathException.class, () -> Csr.fromTriplets(2, 2, new int[] {2}, new int[] {0}, new double[] {1}));
    }

    @Test
    void multiplyMatchesTheDenseProduct() {
        int n = 30;
        Csr a = laplacian(n);
        double[] x = BlasTest.random(n, 1);
        MutableVec y = MutableVec.zeros(n);
        Sparse.multiply(a, Vec.of(x), y);
        double[] dense = new double[n * n];
        for (int i = 0; i < n; i++) {
            dense[i * n + i] = 2;
            if (i > 0) dense[i * n + i - 1] = -1;
            if (i < n - 1) dense[i * n + i + 1] = -1;
        }
        MutableVec z = MutableVec.zeros(n);
        Blas.gemv(1.0, Mat.rowMajor(dense, n, n), Vec.of(x), 0.0, z);
        for (int i = 0; i < n; i++) {
            assertEquals(z.get(i), y.get(i), 1e-14);
        }
        Mat b = Mat.rowMajor(BlasTest.random(n * 3, 2), n, 3);
        MutableMat c = MutableMat.zeros(n, 3);
        Sparse.multiplyDense(a, b, c);
        MutableMat d = MutableMat.zeros(n, 3);
        Blas.gemm(1.0, Mat.rowMajor(dense, n, n), b, 0.0, d);
        assertArrayEquals(d.asMat().toRowMajorArray(), c.asMat().toRowMajorArray(), 1e-14);
    }

    @Test
    void conjugateGradientSolvesTheLaplacianAndRefusesIndefinite() {
        int n = 200;
        Csr a = laplacian(n);
        double[] truth = BlasTest.random(n, 8);
        MutableVec b = MutableVec.zeros(n);
        Sparse.multiply(a, Vec.of(truth), b);
        CgResult r = Sparse.conjugateGradient(a, b.asVec(), CgOptions.defaults());
        assertTrue(r.converged());
        assertTrue(r.iterations() <= n);
        assertEquals(0.0, r.residualNorm(), 1e-9 * Reduce.norm2(b.asVec()));
        assertArrayEquals(truth, r.x(), 1e-6);
        Csr bad = Csr.fromTriplets(2, 2, new int[] {0, 0, 1, 1}, new int[] {0, 1, 0, 1}, new double[] {1, 2, 2, 1}); // eigenvalues 3, -1
        assertThrows(MathException.class, () -> Sparse.conjugateGradient(bad, Vec.of(1, -1), new CgOptions(1e-12, 0, false)));
        CgResult zero = Sparse.conjugateGradient(a, Vec.of(new double[n]), CgOptions.defaults());
        assertEquals(0, zero.iterations());
        assertTrue(zero.converged());
    }

    static double[][] naiveDft(double[] re, double[] im, boolean inverse) {
        int n = re.length;
        double[] or = new double[n];
        double[] oi = new double[n];
        for (int k = 0; k < n; k++) {
            for (int j = 0; j < n; j++) {
                double ang = 2.0 * Math.PI * (((long) j * k) % n) / n * (inverse ? 1 : -1);
                or[k] += re[j] * Math.cos(ang) - im[j] * Math.sin(ang);
                oi[k] += re[j] * Math.sin(ang) + im[j] * Math.cos(ang);
            }
            if (inverse) {
                or[k] /= n;
                oi[k] /= n;
            }
        }
        return new double[][] {or, oi};
    }

    @Test
    void fftMatchesTheDirectTransformForPowersOfTwoAndOtherLengths() {
        double eps = Math.ulp(1.0) / 2;
        for (int n : new int[] {2, 3, 5, 8, 12, 64, 100, 127, 256, 1000}) {
            double[] re = BlasTest.random(n, n);
            double[] im = BlasTest.random(n, n + 1);
            double[][] ref = naiveDft(re, im, false);
            double[] fr = re.clone();
            double[] fi = im.clone();
            Fft.forward(fr, fi);
            double err = 0;
            double nrm = 0;
            for (int k = 0; k < n; k++) {
                err += Math.pow(fr[k] - ref[0][k], 2) + Math.pow(fi[k] - ref[1][k], 2);
                nrm += ref[0][k] * ref[0][k] + ref[1][k] * ref[1][k];
            }
            double lg = Math.log(n) / Math.log(2);
            assertTrue(Math.sqrt(err) <= 4 * lg * eps * Math.sqrt(nrm) + 1e-15, "forward n=" + n + " err " + Math.sqrt(err / nrm));
            Fft.inverse(fr, fi);
            double back = 0;
            double xn = 0;
            for (int k = 0; k < n; k++) {
                back += Math.pow(fr[k] - re[k], 2) + Math.pow(fi[k] - im[k], 2);
                xn += re[k] * re[k] + im[k] * im[k];
            }
            assertTrue(Math.sqrt(back) <= 4 * lg * eps * Math.sqrt(xn) + 1e-15, "roundtrip n=" + n);
        }
    }

    @Test
    void fftAgreesWithCommonsMathOnPowersOfTwoAndInverseMatchesDirect() {
        int n = 128;
        double[] re = BlasTest.random(n, 4);
        double[] im = new double[n];
        org.apache.commons.math3.complex.Complex[] ref = new org.apache.commons.math3.transform.FastFourierTransformer(
                org.apache.commons.math3.transform.DftNormalization.STANDARD).transform(re, org.apache.commons.math3.transform.TransformType.FORWARD);
        Fft.forward(re, im);
        for (int k = 0; k < n; k++) {
            assertEquals(ref[k].getReal(), re[k], 1e-12);
            assertEquals(ref[k].getImaginary(), im[k], 1e-12);
        }
        double[] ir = BlasTest.random(45, 6);
        double[] ii = BlasTest.random(45, 7);
        double[][] ref2 = naiveDft(ir, ii, true);
        Fft.inverse(ir, ii);
        assertArrayEquals(ref2[0], ir, 1e-13);
        assertArrayEquals(ref2[1], ii, 1e-13);
    }

    @Test
    void convolveMatchesTheDirectSumAndEdgeCases() {
        SplittableRandom rnd = new SplittableRandom(3);
        double[] a = new double[37];
        double[] b = new double[20];
        for (int i = 0; i < a.length; i++) a[i] = rnd.nextDouble() - 0.5;
        for (int i = 0; i < b.length; i++) b[i] = rnd.nextDouble() - 0.5;
        double[] c = Fft.convolve(a, b);
        assertEquals(56, c.length);
        for (int k = 0; k < c.length; k++) {
            double s = 0;
            for (int i = 0; i < a.length; i++) {
                if (k - i >= 0 && k - i < b.length) s += a[i] * b[k - i];
            }
            assertEquals(s, c[k], 1e-13);
        }
        assertEquals(0, Fft.convolve(new double[0], b).length);
        double[] one = {3.0};
        double[] z = {0.0};
        Fft.forward(one, z);
        assertEquals(3.0, one[0]);
        assertThrows(IllegalArgumentException.class, () -> Fft.forward(new double[4], new double[3]));
    }
}
