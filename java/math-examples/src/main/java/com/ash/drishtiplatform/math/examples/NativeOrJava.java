/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.spi.DrishtiMath;
import com.ash.drishtiplatform.math.spi.EigenFactors;
import com.ash.drishtiplatform.math.spi.LinearAlgebra;
import com.ash.drishtiplatform.math.spi.NativeInfo;
import com.ash.drishtiplatform.math.spi.SvdFactors;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.SplittableRandom;

/**
 * Tutorial 13: the linear-algebra seam, the same calls whether the OpenBLAS module is on the class path or not, the check against the Java kernels,
 * the live switch and the native registry. The code between the {@code region} markers is the code shown in
 * {@code docs/tutorials/13-native-or-java.md}; {@code DocsExamplesTest} checks the page against it and against {@link #run()}. This module has no
 * native library on its class path, so the output is the Java one; with {@code math-native-openblas} added (and the unpack folder named) the
 * numbers are the same and the provider line reads {@code openblas}.
 */
public final class NativeOrJava {
    private NativeOrJava() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);
        DrishtiMath.Mode start = DrishtiMath.mode();
        try {
            // region seam
            LinearAlgebra la = DrishtiMath.linearAlgebra();
            Mat sigma = Mat.ofRows(new double[] {4, 2, 0}, new double[] {2, 5, 1}, new double[] {0, 1, 3});
            out.println("provider: " + la.name() + ", native: " + la.isNative());
            Mat l = la.cholesky(sigma);
            out.printf("Cholesky L: %.4f | %.4f %.4f | %.4f %.4f %.4f%n", l.get(0, 0), l.get(1, 0), l.get(1, 1), l.get(2, 0), l.get(2, 1), l.get(2, 2));
            EigenFactors eig = la.symmetricEigen(sigma);
            out.printf("eigenvalues %.4f %.4f %.4f%n", eig.values()[0], eig.values()[1], eig.values()[2]);
            SvdFactors svd = la.svd(sigma);
            out.printf("singular values %.4f %.4f %.4f%n", svd.values()[0], svd.values()[1], svd.values()[2]);
            try {
                la.cholesky(Mat.ofRows(new double[] {1, 2}, new double[] {2, 1}));
            } catch (MathException e) {
                out.println("refused in words: " + e.getMessage().substring(0, 36));
            }
            // endregion

            // region parity
            SplittableRandom rnd = new SplittableRandom(7);
            double[] av = new double[60 * 40];
            double[] bv = new double[40 * 50];
            for (int i = 0; i < av.length; i++) {
                av[i] = rnd.nextDouble() - 0.5;
            }
            for (int i = 0; i < bv.length; i++) {
                bv[i] = rnd.nextDouble() - 0.5;
            }
            Mat a = Mat.rowMajor(av, 60, 40);
            Mat b = Mat.rowMajor(bv, 40, 50);
            MutableMat viaSeam = MutableMat.zeros(60, 50);
            MutableMat viaJava = MutableMat.zeros(60, 50);
            la.gemm(1.0, a, b, 0.0, viaSeam);
            DrishtiMath.javaLinearAlgebra().gemm(1.0, a, b, 0.0, viaJava);
            double worst = 0.0;
            for (int i = 0; i < 60; i++) {
                for (int j = 0; j < 50; j++) {
                    worst = Math.max(worst, Math.abs(viaSeam.get(i, j) - viaJava.get(i, j)));
                }
            }
            out.println("60 x 40 times 40 x 50: largest difference from the Java kernels is within 1e-12: " + (worst <= 1e-12));
            // endregion

            // region switch
            DrishtiMath.setMode(DrishtiMath.Mode.JAVA);
            out.println("mode java: provider " + la.name() + ", health " + DrishtiMath.health().state());
            DrishtiMath.setMode(DrishtiMath.Mode.AUTO);
            out.println("mode auto: health " + DrishtiMath.health().state() + ", native libraries registered: " + DrishtiMath.natives().size());
            for (NativeInfo n : DrishtiMath.natives()) {
                out.println(n.name() + " " + n.version() + " on " + n.platform() + ", serving " + n.serving() + " " + n.reason());
            }
            // endregion
        } finally {
            DrishtiMath.setMode(start);
        }
        out.flush();
        return page.toString();
    }

    /** Prints the tutorial's output. */
    public static void main(String[] args) {
        System.out.print(run());
    }
}
