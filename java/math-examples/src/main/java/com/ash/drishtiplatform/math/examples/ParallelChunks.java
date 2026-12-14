/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.parallel.CancelToken;
import com.ash.drishtiplatform.math.parallel.CancelledException;
import com.ash.drishtiplatform.math.parallel.ChunkPool;
import com.ash.drishtiplatform.math.parallel.ParallelReduce;
import com.ash.drishtiplatform.math.simd.Elementwise;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.Arrays;
import java.util.Random;

/**
 * Tutorial 14: parallel chunk execution with the same bits, cancellation, and the element-wise kernels. The code between the {@code region}
 * markers is the code shown in {@code docs/tutorials/14-parallel-chunks.md}; {@code DocsExamplesTest} checks the page against it and against
 * {@link #run()}. Nothing printed depends on timing or on the machine.
 */
public final class ParallelChunks {
    private ParallelChunks() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);

        // region same-bits
        Random random = new Random(13);
        double[] pnl = new double[1_000_003];
        for (int i = 0; i < pnl.length; i++) {
            pnl[i] = random.nextGaussian() * Math.pow(10, random.nextInt(9) - 4); // magnitudes over eight orders
        }
        Span store = Span.of(Vec.of(pnl, 0, 400_000, 1), Vec.of(pnl, 400_000, 333_333, 1), Vec.of(pnl, 733_333, 266_670, 1));
        long serial = Double.doubleToLongBits(Reduce.sum(Vec.of(pnl)));
        for (int threads : new int[] {1, 2, 8, 24}) {
            try (ChunkPool pool = ChunkPool.create(threads)) {
                double total = ParallelReduce.sum(store, pool, CancelToken.none());
                out.printf("%2d threads: same bits as the serial sum: %b%n", threads, Double.doubleToLongBits(total) == serial);
            }
        }
        // endregion

        // region cancel
        Vec chunk = Vec.of(new double[1 << 20]);
        Vec[] parts = new Vec[400];
        Arrays.fill(parts, chunk); // 400 views of one 8 MB array: 419 million values, read-only
        Span big = Span.of(parts);
        CancelToken token = CancelToken.create();
        token.cancel(); // normally another thread does this, for example when the user closes the page
        try (ChunkPool pool = ChunkPool.create(4)) {
            ParallelReduce.sum(big, pool, token);
        } catch (CancelledException e) {
            out.println("stopped: " + e.getMessage());
        }
        // endregion

        // region rows
        int rows = 2_000;
        int cols = 509;
        double[] matrix = new double[rows * cols];
        for (int i = 0; i < matrix.length; i++) {
            matrix[i] = ((i * 31) % 801 - 400) * 0.25;
        }
        double[] w = new double[cols];
        Arrays.fill(w, 0.5);
        double[] y = new double[rows];
        try (ChunkPool pool = ChunkPool.create(8)) {
            ParallelReduce.gemvRows(Span.of(Vec.of(matrix)), rows, cols, Vec.of(w), MutableVec.of(y), pool, CancelToken.none());
        }
        out.printf("row 0 %.2f, row 1999 %.2f, smallest %.2f%n", y[0], y[rows - 1], Arrays.stream(y).min().orElse(Double.NaN));
        // endregion

        // region elementwise
        double[] returns = {0.01, -0.02, 0.015, 0.0};
        double[] growth = new double[returns.length];
        Elementwise.exp(returns, 0, growth, 0, returns.length);
        Elementwise.axpy(100.0, growth, 0, returns, 0, returns.length); // returns[i] = returns[i] + 100 * growth[i]
        out.println("growth " + Arrays.toString(growth) + ", then " + Arrays.toString(returns));
        // endregion

        out.flush();
        return page.toString().replace("\r\n", "\n");
    }
}
