/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.linalg.sparse.CgOptions;
import com.ash.drishtiplatform.math.linalg.sparse.CgResult;
import com.ash.drishtiplatform.math.linalg.sparse.Csr;
import com.ash.drishtiplatform.math.linalg.Decompose;
import com.ash.drishtiplatform.math.fft.Fft;
import com.ash.drishtiplatform.math.linalg.sparse.Sparse;
import com.ash.drishtiplatform.math.linalg.Svd;
import com.ash.drishtiplatform.math.random.Philox4x32;
import com.ash.drishtiplatform.math.stats.series.Series;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.Arrays;

/**
 * Tutorial 11: low-rank structure by the SVD, cycles and convolution by the FFT, and a large sparse system by conjugate gradient. The code
 * between the {@code region} markers is the code shown in {@code docs/tutorials/11-spectra-and-low-rank.md}; {@code DocsExamplesTest} checks the
 * page against it and against {@link #run()}.
 */
public final class SpectraAndLowRank {
    private SpectraAndLowRank() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);
        Philox4x32 gen = new Philox4x32(11, 1);

        // region lowrank
        int m = 40;
        int n = 6;
        double[] a = new double[m * n];
        for (int i = 0; i < m; i++) {
            double level = normal(gen);
            double tilt = normal(gen);
            for (int j = 0; j < n; j++) { // six series driven by two factors, plus a little noise
                a[i * n + j] = 3 * level + tilt * (j - 2.5) + 0.05 * normal(gen);
            }
        }
        Svd svd = Decompose.svd(Mat.rowMajor(a, m, n));
        double[] s = svd.values();
        out.println("singular values " + fmt(s));
        double total = 0;
        for (double v : s) {
            total += v * v;
        }
        out.printf("energy in the first two: %.5f; numerical rank %d, rank above 0.5: %d, condition %.1f%n", (s[0] * s[0] + s[1] * s[1]) / total,
                svd.rank(), svd.rank(0.5), svd.condition());
        double err = 0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double r = 0;
                for (int k = 0; k < 2; k++) {
                    r += svd.u().get(i, k) * s[k] * svd.v().get(j, k);
                }
                err += (a[i * n + j] - r) * (a[i * n + j] - r);
            }
        }
        double dropped = 0;
        for (int k = 2; k < n; k++) {
            dropped += s[k] * s[k];
        }
        out.printf("rank-2 rebuild error %.6f, square root of the dropped energy %.6f (equal, Eckart-Young)%n", Math.sqrt(err), Math.sqrt(dropped));
        // endregion

        // region minnorm
        Mat dup = Mat.ofRows(new double[] {1, 1}, new double[] {2, 2}, new double[] {3, 3}); // two identical columns: no unique fit
        Svd sd = Decompose.svd(dup);
        double[] x = sd.solve(Vec.of(2, 4, 6), 1e-10);
        out.printf("rank %d; the minimum-norm solution of the duplicated-column fit is %.4f %.4f (the weight is shared)%n", sd.rank(), x[0], x[1]);
        // endregion

        // region cycle
        int days = 360;
        double[] series = new double[days];
        for (int t = 0; t < days; t++) {
            series[t] = 0.02 * t + 3 * Math.sin(2 * Math.PI * t / 30.0) + normal(gen); // a trend, a 30-day cycle, noise
        }
        out.printf("dominant period %.1f days%n", Series.dominantPeriod(Vec.of(series)));
        double[] detrended = Series.difference(Vec.of(series), 1, 1);
        out.printf("after one difference: %.1f days; autocorrelation at lag 15 %.3f, at lag 30 %.3f%n", Series.dominantPeriod(Vec.of(detrended)),
                Series.autocorrelation(Vec.of(detrended), 30)[15], Series.autocorrelation(Vec.of(detrended), 30)[30]);
        double[] re = Arrays.copyOf(detrended, 512); // the differenced series, padded with zeros to a power of two
        double[] im = new double[512];
        Fft.forward(re, im);
        int best = 1;
        for (int k = 2; k < 256; k++) {
            if (re[k] * re[k] + im[k] * im[k] > re[best] * re[best] + im[best] * im[best]) {
                best = k;
            }
        }
        out.printf("by hand on the differenced series padded to 512: strongest bin %d, period %.1f (bin spacing 1/512, so the answer is coarse)%n", best, 512.0 / best);
        // endregion

        // region convolve
        double[] big = new double[4000];
        for (int i = 0; i < big.length; i++) {
            big[i] = normal(gen);
        }
        double[] kernel = new double[251];
        Arrays.fill(kernel, 1.0 / 251);
        double[] smooth = Fft.convolve(big, kernel);
        double direct = 0;
        for (int j = 0; j < 251; j++) {
            direct += big[1500 - j] * kernel[j];
        }
        out.printf("%d + %d - 1 = %d values; entry 1500 by FFT %.12f, by the sum %.12f%n", big.length, kernel.length, smooth.length, smooth[1500], direct);
        // endregion

        // region poisson
        int g = 60; // a 60 x 60 grid: 3600 unknowns, the five-point Laplacian
        int order = g * g;
        int[] ri = new int[5 * order];
        int[] ci = new int[5 * order];
        double[] val = new double[5 * order];
        int e = 0;
        for (int i = 0; i < g; i++) {
            for (int j = 0; j < g; j++) {
                int p = i * g + j;
                ri[e] = p;
                ci[e] = p;
                val[e++] = 4;
                int[][] nb = {{i - 1, j}, {i + 1, j}, {i, j - 1}, {i, j + 1}};
                for (int[] q : nb) {
                    if (q[0] >= 0 && q[0] < g && q[1] >= 0 && q[1] < g) {
                        ri[e] = p;
                        ci[e] = q[0] * g + q[1];
                        val[e++] = -1;
                    }
                }
            }
        }
        for (int k = 0; k < e; k++) { // the same grid with a coefficient that varies from node to node: D L D with D = 1, 2, ..., 5, 1, ...
            val[k] *= (1 + ri[k] % 5) * (1 + ci[k] % 5);
        }
        Csr lap = Csr.fromTriplets(order, order, Arrays.copyOf(ri, e), Arrays.copyOf(ci, e), Arrays.copyOf(val, e));
        double[] truth = new double[order];
        for (int i = 0; i < order; i++) {
            truth[i] = Math.sin(i * 0.01);
        }
        MutableVec rhs = MutableVec.zeros(order);
        Sparse.multiply(lap, Vec.of(truth), rhs);
        CgResult plain = Sparse.conjugateGradient(lap, rhs.asVec(), new CgOptions(1e-10, 0, false));
        CgResult jacobi = Sparse.conjugateGradient(lap, rhs.asVec(), CgOptions.defaults());
        double worst = 0;
        for (int i = 0; i < order; i++) {
            worst = Math.max(worst, Math.abs(jacobi.x()[i] - truth[i]));
        }
        out.printf("%d unknowns, %d stored entries (%.2f%% of %d), %d bytes against %d dense%n", order, lap.nonZeros(), 100.0 * lap.nonZeros() / ((double) order * order),
                (long) order * order, 12L * lap.nonZeros() + 4L * (order + 1), 8L * order * order);
        out.printf("conjugate gradient: %d iterations plain, %d with the Jacobi scaling; largest error of the solution %.2e%n", plain.iterations(), jacobi.iterations(), worst);
        // endregion

        out.flush();
        return page.toString().replace("\r\n", "\n");
    }

    private static String fmt(double[] v) {
        StringBuilder sb = new StringBuilder();
        for (double d : v) {
            sb.append(String.format("%.4f ", d));
        }
        return sb.toString().trim();
    }

    private static double normal(Philox4x32 g) {
        double u1 = 1.0 - g.nextDouble();
        return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * g.nextDouble());
    }
}
