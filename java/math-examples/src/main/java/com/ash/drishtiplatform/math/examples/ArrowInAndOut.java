/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.arrow.ArrowViews;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Lease;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.descriptive.QuantileRule;
import com.ash.drishtiplatform.math.stats.descriptive.Quantiles;
import com.ash.drishtiplatform.math.stats.descriptive.Summary;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.List;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.Float8Vector;

/**
 * Tutorial 10: Arrow columns as views, record batches as one span, nulls, the lease and a result written back to Arrow. The code between the
 * {@code region} markers is the code shown in {@code docs/tutorials/10-arrow-in-and-out.md}; {@code DocsExamplesTest} checks the page against it
 * and against {@link #run()}.
 */
public final class ArrowInAndOut {
    private ArrowInAndOut() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);

        try (BufferAllocator allocator = new RootAllocator(64L << 20)) {
            // region column
            Float8Vector pnl = new Float8Vector("pnl", allocator);
            pnl.allocateNew(1000);
            for (int i = 0; i < 1000; i++) {
                pnl.set(i, Math.sin(i * 0.37) * 1000 + (i % 17) - 8); // a profit-and-loss column of 1000 values, written once
            }
            pnl.setValueCount(1000);
            Vec view = ArrowViews.vec(pnl); // no copy: the view reads the Arrow data buffer itself
            out.printf("length %d, element 5 %.6f, sum %.6f%n", view.length(), view.get(5), Reduce.sum(view));
            pnl.set(5, 12345.0); // the host changes the buffer ...
            out.printf("after the host writes 12345.0 at 5, the view reads %.1f (it is the same memory)%n", view.get(5));
            pnl.set(5, Math.sin(5 * 0.37) * 1000 + 5 - 8);
            // endregion

            // region nulls
            Float8Vector gappy = new Float8Vector("gappy", allocator);
            gappy.allocateNew(6);
            double[] raw = {4.0, 0, 7.0, 0, 5.0, 8.0};
            for (int i = 0; i < 6; i++) {
                if (i == 1 || i == 3) {
                    gappy.setNull(i);
                } else {
                    gappy.set(i, raw[i]);
                }
            }
            gappy.setValueCount(6);
            try {
                ArrowViews.vec(gappy);
            } catch (MathException e) {
                out.println("refused: " + e.getMessage());
            }
            double[] copy = ArrowViews.nullsAsNaN(gappy);
            out.println("nullsAsNaN: " + java.util.Arrays.toString(copy));
            double[] kept = java.util.Arrays.stream(copy).filter(d -> !Double.isNaN(d)).toArray();
            out.printf("mean of the %d values that are present: %.4f%n", kept.length, Moments.mean(Vec.of(kept)));
            // endregion

            // region batches
            Float8Vector[] batch = new Float8Vector[4];
            for (int b = 0; b < 4; b++) { // the same 1000 values as four record batches of 250
                batch[b] = new Float8Vector("pnl", allocator);
                batch[b].allocateNew(250);
                for (int i = 0; i < 250; i++) {
                    batch[b].set(i, pnl.get(b * 250 + i));
                }
                batch[b].setValueCount(250);
            }
            Lease lease = Lease.open("the four batches of pnl");
            Span span = ArrowViews.span(lease, List.of(batch));
            Summary s = Moments.summaryOfSpan(span);
            Summary whole = Moments.summary(view);
            out.printf("%d values in %d chunks: mean %.6f, sd %.6f, min %.3f, max %.3f%n", span.length(), span.chunkCount(), s.mean(),
                    s.sampleStdDev(), s.min(), s.max());
            out.printf("same bits as the one-column summary: %b%n", Double.doubleToLongBits(s.mean()) == Double.doubleToLongBits(whole.mean())
                    && Double.doubleToLongBits(s.sampleVariance()) == Double.doubleToLongBits(whole.sampleVariance()));
            out.printf("1%% and 99%% quantiles (R7) of the batches: %.3f and %.3f%n", Quantiles.quantileOfSpan(span, 0.01, QuantileRule.R7),
                    Quantiles.quantileOfSpan(span, 0.99, QuantileRule.R7));
            // endregion

            // region lease
            lease.close(); // the host is about to release the batches
            try {
                span.get(0);
            } catch (MathException e) {
                out.println("after the lease closed: " + e.getMessage());
            }
            // endregion

            // region back
            Vec scaled = Vec.of(java.util.stream.IntStream.range(0, 1000).mapToDouble(i -> view.get(i) / 1000.0).toArray());
            long before = allocator.getAllocatedMemory();
            Float8Vector result = ArrowViews.toArrow(scaled, "pnl_thousands", allocator);
            out.printf("result column %s: %d values, %d bytes allocated for it%n", result.getName(), result.getValueCount(),
                    allocator.getAllocatedMemory() - before);
            out.printf("first values %.6f %.6f %.6f%n", result.get(0), result.get(1), result.get(2));
            result.close();
            // endregion

            pnl.close();
            gappy.close();
            for (Float8Vector v : batch) {
                v.close();
            }
        }
        out.flush();
        return page.toString().replace("\r\n", "\n");
    }
}
