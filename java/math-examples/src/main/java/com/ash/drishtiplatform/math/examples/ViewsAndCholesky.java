/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.DrishtiMath;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Sorting;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.linalg.Blas;
import com.ash.drishtiplatform.math.linalg.Cholesky;
import com.ash.drishtiplatform.math.linalg.Decompose;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.math.BigDecimal;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/**
 * Tutorial 1: views, the one summation order, matrix products and a Cholesky solve. The code between the {@code region} markers is the code
 * shown in {@code docs/tutorials/01-views-and-cholesky.md}; {@code DocsExamplesTest} checks that the page shows exactly these lines and
 * exactly the output {@link #run()} prints.
 */
public final class ViewsAndCholesky {
    private ViewsAndCholesky() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);

        // region views
        double[] data = {1.5, 2.5, 3.0, 4.0};
        Vec heap = Vec.of(data);
        ByteBuffer bytes = ByteBuffer.allocateDirect(4 * 8).order(ByteOrder.nativeOrder());
        for (int i = 0; i < data.length; i++) {
            bytes.putDouble(i * 8, data[i]);
        }
        Vec direct = Vec.ofBytes(bytes);
        out.printf("sum: heap %.1f, direct %.1f%n", Reduce.sum(heap), Reduce.sum(direct));
        out.println("every second element: " + Arrays.toString(heap.strided(2).toArray()));
        // endregion

        // region order
        double[] tenths = new double[1_000_000];
        Arrays.fill(tenths, 0.1);
        double naive = 0.0;
        for (double v : tenths) {
            naive += v;
        }
        BigDecimal truth = BigDecimal.ZERO;
        for (double v : tenths) {
            truth = truth.add(new BigDecimal(v));
        }
        double exact = truth.doubleValue();
        double library = Reduce.sum(Vec.of(tenths));
        out.printf("error of a left-to-right loop: %.1e%n", Math.abs(naive - exact));
        out.printf("error of Reduce.sum:           %.1e%n", Math.abs(library - exact));
        // endregion

        // region gemm
        Mat a = Mat.ofRows(new double[] {1, 2, 3}, new double[] {4, 5, 6});
        Mat b = Mat.ofRows(new double[] {7, 8}, new double[] {9, 10}, new double[] {11, 12});
        MutableMat c = MutableMat.zeros(2, 2);
        Blas.gemm(1.0, a, b, 0.0, c);
        out.println("A * B = " + Arrays.toString(c.asMat().toRowMajorArray()));
        out.println("same bits as the dot product of row 0 and column 0: "
                + (Reduce.dot(a.row(0), b.col(0)) == c.get(0, 0)));
        // endregion

        // region cholesky
        Mat spd = Mat.ofRows(new double[] {4, 12, -16}, new double[] {12, 37, -43}, new double[] {-16, -43, 98});
        Cholesky f = Decompose.cholesky(spd);
        out.println("L = " + Arrays.toString(f.l().toRowMajorArray()));
        double[] x = f.solve(Vec.of(-20, -43, 192));
        out.printf("x = [%.6f, %.6f, %.6f]%n", x[0], x[1], x[2]);
        out.printf("log det A = %.6f%n", f.logDeterminant());
        // endregion

        // region sort
        Vec pnl = Vec.of(-3.5, 1.25, -7.0, 0.0, 2.5, -7.0);
        out.println("worst two scenarios: " + Arrays.toString(Sorting.topK(pnl, 2, false)));
        out.println("element at sorted position 3: " + Sorting.select(pnl, 3));
        // endregion

        // region health
        out.println("health: " + DrishtiMath.health().state());
        // endregion

        out.flush();
        return page.toString().replace("\r\n", "\n");
    }
}
