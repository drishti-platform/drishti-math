/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.MathFunction;

/**
 * The discrete Fourier transform of complex data held as two arrays (real parts, imaginary parts), any length: radix-2 decimation in time for
 * powers of two and Bluestein's chirp-z algorithm (which uses radix-2 transforms of the next power of two at least {@code 2n - 1}) otherwise.
 * The forward transform is {@code X_k = sum_j x_j exp(-2 pi i j k / n)}; the inverse carries the factor {@code 1/n}. Twiddle factors are
 * computed directly from {@code sin} and {@code cos} of exactly reduced angles, never by recurrence, so the error does not grow with n beyond
 * {@code log2 n}.
 */
public final class Fft {
    private Fft() {
    }

    /** The forward transform, in place. */
    @MathFunction(family = "Fft", since = "0.1.0", complexity = "O(n log n) time, O(n) memory (O(m) with m < 4n for Bluestein)",
            accuracy = "||X - X_exact||_2 <= 4 log2(n) eps ||X||_2 against an O(n^2) transform with exact angle reduction, n up to 1000")
    public static void forward(double[] re, double[] im) {
        transform(re, im, false);
    }

    /** The inverse transform, in place, scaled by {@code 1/n}. */
    @MathFunction(family = "Fft", since = "0.1.0", complexity = "O(n log n) time, O(n) memory",
            accuracy = "inverse(forward(x)) returns x to 4 log2(n) eps ||x||_2")
    public static void inverse(double[] re, double[] im) {
        transform(re, im, true);
    }

    /** The linear convolution of two real sequences, of length {@code a.length + b.length - 1}, by transforms. */
    @MathFunction(family = "Fft", since = "0.1.0", complexity = "O(m log m) time for m the next power of two of the result length, O(m) memory",
            accuracy = "absolute error <= 12 log2(m) eps ||a||_2 ||b||_2 against the direct O(n^2) sum")
    public static double[] convolve(double[] a, double[] b) {
        if (a.length == 0 || b.length == 0) {
            return new double[0];
        }
        int len = a.length + b.length - 1;
        int m = 1;
        while (m < len) {
            m <<= 1;
        }
        double[] ar = java.util.Arrays.copyOf(a, m);
        double[] ai = new double[m];
        double[] br = java.util.Arrays.copyOf(b, m);
        double[] bi = new double[m];
        pow2(ar, ai, false);
        pow2(br, bi, false);
        for (int k = 0; k < m; k++) {
            double r = ar[k] * br[k] - ai[k] * bi[k];
            ai[k] = ar[k] * bi[k] + ai[k] * br[k];
            ar[k] = r;
        }
        pow2(ar, ai, true);
        return java.util.Arrays.copyOf(ar, len);
    }

    private static void transform(double[] re, double[] im, boolean inverse) {
        if (re.length != im.length) {
            throw new IllegalArgumentException("the real and imaginary arrays differ in length: " + re.length + " and " + im.length);
        }
        int n = re.length;
        if (n <= 1) {
            return;
        }
        if ((n & (n - 1)) == 0) {
            pow2(re, im, inverse);
        } else {
            bluestein(re, im, inverse);
        }
    }

    /** In-place radix-2; the inverse uses the conjugate twiddles and scales by 1/n. */
    private static void pow2(double[] re, double[] im, boolean inverse) {
        int n = re.length;
        for (int i = 1, j = 0; i < n; i++) {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) {
                j ^= bit;
            }
            j ^= bit;
            if (i < j) {
                double t = re[i];
                re[i] = re[j];
                re[j] = t;
                t = im[i];
                im[i] = im[j];
                im[j] = t;
            }
        }
        double[] cos = new double[n / 2];
        double[] sin = new double[n / 2];
        for (int k = 0; k < n / 2; k++) {
            double ang = 2.0 * Math.PI * k / n;
            cos[k] = Math.cos(ang);
            sin[k] = inverse ? Math.sin(ang) : -Math.sin(ang);
        }
        for (int size = 2; size <= n; size <<= 1) {
            int half = size >> 1;
            int step = n / size;
            for (int start = 0; start < n; start += size) {
                for (int k = 0; k < half; k++) {
                    double wr = cos[k * step];
                    double wi = sin[k * step];
                    int a = start + k;
                    int b = a + half;
                    double tr = re[b] * wr - im[b] * wi;
                    double ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
        }
        if (inverse) {
            for (int i = 0; i < n; i++) {
                re[i] /= n;
                im[i] /= n;
            }
        }
    }

    /** Bluestein: X_k = w_k * sum_j (x_j w_j) conj(w_{k-j}) with w_k = exp(-i pi k^2 / n), as one circular convolution of length m. */
    private static void bluestein(double[] re, double[] im, boolean inverse) {
        int n = re.length;
        if (inverse) { // inverse(x) = conj(forward(conj(x))) / n
            for (int i = 0; i < n; i++) {
                im[i] = -im[i];
            }
        }
        int m = 1;
        while (m < 2 * n - 1) {
            m <<= 1;
        }
        double[] wr = new double[n];
        double[] wi = new double[n];
        for (int k = 0; k < n; k++) {
            long k2 = ((long) k * k) % (2L * n);
            double ang = Math.PI * k2 / n;
            wr[k] = Math.cos(ang);
            wi[k] = -Math.sin(ang);
        }
        double[] ar = new double[m];
        double[] ai = new double[m];
        double[] br = new double[m];
        double[] bi = new double[m];
        for (int k = 0; k < n; k++) {
            ar[k] = re[k] * wr[k] - im[k] * wi[k];
            ai[k] = re[k] * wi[k] + im[k] * wr[k];
        }
        br[0] = wr[0];
        bi[0] = -wi[0];
        for (int k = 1; k < n; k++) {
            br[k] = wr[k];
            bi[k] = -wi[k];
            br[m - k] = wr[k];
            bi[m - k] = -wi[k];
        }
        pow2(ar, ai, false);
        pow2(br, bi, false);
        for (int k = 0; k < m; k++) {
            double r = ar[k] * br[k] - ai[k] * bi[k];
            ai[k] = ar[k] * bi[k] + ai[k] * br[k];
            ar[k] = r;
        }
        pow2(ar, ai, true);
        for (int k = 0; k < n; k++) {
            re[k] = ar[k] * wr[k] - ai[k] * wi[k];
            im[k] = ar[k] * wi[k] + ai[k] * wr[k];
        }
        if (inverse) {
            for (int i = 0; i < n; i++) {
                re[i] /= n;
                im[i] = -im[i] / n;
            }
        }
    }
}
