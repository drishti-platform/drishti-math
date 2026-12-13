/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.linalg.sparse.CgOptions;
import com.ash.drishtiplatform.math.linalg.sparse.CgResult;
import com.ash.drishtiplatform.math.linalg.sparse.Csr;
import com.ash.drishtiplatform.math.linalg.Decompose;
import com.ash.drishtiplatform.math.fft.Fft;
import com.ash.drishtiplatform.math.linalg.LeastSquares;
import com.ash.drishtiplatform.math.linalg.PivotedCholesky;
import com.ash.drishtiplatform.math.linalg.RepairOptions;
import com.ash.drishtiplatform.math.linalg.RepairedCorrelation;
import com.ash.drishtiplatform.math.linalg.sparse.Sparse;
import com.ash.drishtiplatform.math.linalg.SymmetricEigen;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.Arrays;

/**
 * Tutorial 3: from a broken correlation matrix to something Cholesky accepts, the rank of a semi-definite matrix, least squares, eigen
 * components, a sparse solve and a convolution by FFT. The code between the {@code region} markers is the code shown in
 * {@code docs/tutorials/03-repair-and-factor.md}; {@code DocsExamplesTest} checks the page against it and against {@link #run()}.
 */
public final class RepairAndFactor {
    private RepairAndFactor() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);

        // region repair
        Mat broken = Mat.ofRows(new double[] {1, 0.9, -0.9}, new double[] {0.9, 1, 0.9}, new double[] {-0.9, 0.9, 1});
        try {
            Decompose.cholesky(broken);
        } catch (MathException e) {
            out.println("Cholesky refuses it: " + e.getMessage());
        }
        RepairedCorrelation fixed = Decompose.nearestCorrelation(broken, RepairOptions.defaults());
        out.printf("repaired in %d iterations, converged %b, distance %.4f%n", fixed.iterations(), fixed.converged(), fixed.distance());
        out.println("r(0,1) = " + String.format("%.4f", fixed.matrix().get(0, 1)) + ", r(0,2) = " + String.format("%.4f", fixed.matrix().get(0, 2)));
        out.println("Cholesky accepts it, order " + Decompose.cholesky(fixed.matrix()).order());
        // endregion

        // region rank
        Mat b = Mat.ofRows(new double[] {1, 0}, new double[] {0, 1}, new double[] {1, 1}, new double[] {2, 1});
        double[] cov = new double[16];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                cov[i * 4 + j] = b.row(i).get(0) * b.row(j).get(0) + b.row(i).get(1) * b.row(j).get(1);
            }
        }
        PivotedCholesky pc = Decompose.pivotedCholesky(Mat.rowMajor(cov, 4, 4), -1);
        out.println("a 4 x 4 covariance of rank " + pc.rank() + ", pivot order " + Arrays.toString(pc.permutation()));
        double[] draw = pc.times(Vec.of(1.0, -1.0));
        out.println("the draw for z = (1, -1): " + String.format("%.4f %.4f %.4f %.4f", draw[0], draw[1], draw[2], draw[3]));
        // endregion

        // region lsq
        Mat design = Mat.ofRows(new double[] {1, 0}, new double[] {1, 1}, new double[] {1, 2}, new double[] {1, 3});
        LeastSquares fit = Decompose.leastSquares(design, Vec.of(1.1, 2.9, 5.2, 6.8));
        out.printf("intercept %.4f, slope %.4f, residual norm %.4f%n", fit.x()[0], fit.x()[1], fit.residualNorm());
        // endregion

        // region eigen
        Mat sigma = Mat.ofRows(new double[] {4, 2, 0}, new double[] {2, 3, 1}, new double[] {0, 1, 2});
        SymmetricEigen eig = Decompose.symmetricEigen(sigma);
        double[] w = eig.values();
        out.printf("eigenvalues %.4f %.4f %.4f, the largest explains %.1f%% of the variance%n", w[0], w[1], w[2], 100 * w[2] / (w[0] + w[1] + w[2]));
        out.printf("condition number from the SVD: %.3f%n", Decompose.svd(sigma).condition());
        // endregion

        // region sparse
        int n = 5;
        int[] r = {0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4};
        int[] c = {0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4};
        double[] v = {2, -1, -1, 2, -1, -1, 2, -1, -1, 2, -1, -1, 2};
        Csr lap = Csr.fromTriplets(n, n, r, c, v);
        MutableVec rhs = MutableVec.zeros(n);
        Sparse.multiply(lap, Vec.of(1, 2, 3, 4, 5), rhs);
        CgResult cg = Sparse.conjugateGradient(lap, rhs.asVec(), CgOptions.defaults());
        out.println("stored " + lap.nonZeros() + " of " + n * n + " entries; solution " + Arrays.toString(Arrays.stream(cg.x()).map(Math::rint).toArray())
                + " in " + cg.iterations() + " iterations");
        // endregion

        // region fft
        double[] smooth = {1, 2, 3, 4};
        double[] kernel = {0.5, 0.5};
        double[] avg = Fft.convolve(smooth, kernel);
        out.println("moving average by FFT: " + String.format("%.4f %.4f %.4f %.4f %.4f", avg[0], avg[1], avg[2], avg[3], avg[4]));
        double[] re = {1, 0, 0, 0, 0, 0};
        double[] im = new double[6];
        Fft.forward(re, im);
        out.println("transform of a unit impulse, length 6: all real parts 1.0 = " + Arrays.stream(re).allMatch(x -> Math.abs(x - 1.0) < 1e-15));
        // endregion

        out.flush();
        return page.toString().replace("\r\n", "\n");
    }
}
