/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.parallel;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.PairwiseSum;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Reductions over a {@link Span} on a {@link ChunkPool}, with the bits of the serial functions. The terms are cut into blocks of 128 (as in
 * {@link PairwiseSum}); the blocks are cut into <em>segments</em> of {@value #SEGMENT_BLOCKS} blocks (131,072 values), a power of two, from the
 * first term. Each segment is summed by the ordinary pairwise rule into one value; the segment values are then combined, in segment order,
 * by the same binary-counter rule, each as a subtree of its height. A binary counter fed 2^k blocks holds exactly one entry of height k, so
 * the tree is the very tree the serial sum builds: the parallel result is bit-identical to {@code Reduce.sum} (and {@code SpanReduce.sum}) of
 * the same values, for any number of threads, any chunk lengths, and any timing. Memory: one block of 128 values per input and thread, plus
 * one double per segment.
 */
public final class ParallelReduce {
    /** Blocks of 128 values per segment (a power of two); fixed, so the combine tree never depends on the thread count. */
    public static final int SEGMENT_BLOCKS = 1024;

    private static final int B = PairwiseSum.BLOCK;
    /** Rows per task of {@link #gemvRows}. */
    private static final int ROWS_PER_TASK = 64;

    private ParallelReduce() {
    }

    /** The term of a block: reads its values from the inputs and returns the left-to-right sum of the terms of one block. */
    private interface Term {
        double block(double[] x, double[] y, int m);
    }

    /** Sum of the values, bit-identical to {@code Reduce.sum} of the same values in one array. */
    @MathFunction(family = "ParallelReduce", since = "0.1.0", complexity = "O(n/threads) time, O(n/131072) heap",
            accuracy = "bit-identical to Reduce.sum, for any thread count; stops with CancelledException when the token is cancelled")
    public static double sum(Span x, ChunkPool pool, CancelToken token) {
        return sum(x, pool, token, SEGMENT_BLOCKS);
    }

    /** Sum of the absolute values, bit-identical to {@code Reduce.asum} of the same values in one array. */
    @MathFunction(family = "ParallelReduce", since = "0.1.0", complexity = "O(n/threads) time, O(n/131072) heap",
            accuracy = "bit-identical to Reduce.asum, for any thread count")
    public static double asum(Span x, ChunkPool pool, CancelToken token) {
        return pairwise(x, null, (a, b, m) -> {
            double s = 0.0;
            for (int k = 0; k < m; k++) {
                s += Math.abs(a[k]);
            }
            return s;
        }, pool, token, SEGMENT_BLOCKS);
    }

    /** Dot product of two spans of the same length, bit-identical to {@code Reduce.dot}; the chunks of the two need not line up. */
    @MathFunction(family = "ParallelReduce", since = "0.1.0", complexity = "O(n/threads) time, O(n/131072) heap",
            accuracy = "bit-identical to Reduce.dot, for any thread count; no fused multiply-add")
    public static double dot(Span x, Span y, ChunkPool pool, CancelToken token) {
        if (x.length() != y.length()) {
            throw new IllegalArgumentException("the spans differ in length: " + x.length() + " and " + y.length());
        }
        return pairwise(x, y, (a, b, m) -> {
            double s = 0.0;
            for (int k = 0; k < m; k++) {
                s += a[k] * b[k];
            }
            return s;
        }, pool, token, SEGMENT_BLOCKS);
    }

    /** Smallest value; NaN if any value is NaN. An empty span is an error. Exact, so any order gives the same bits. */
    @MathFunction(family = "ParallelReduce", since = "0.1.0", complexity = "O(n/threads) time, O(n/131072) heap", accuracy = "exact")
    public static double min(Span x, ChunkPool pool, CancelToken token) {
        return extreme(x, true, pool, token);
    }

    /** Largest value; NaN if any value is NaN. An empty span is an error. Exact, so any order gives the same bits. */
    @MathFunction(family = "ParallelReduce", since = "0.1.0", complexity = "O(n/threads) time, O(n/131072) heap", accuracy = "exact")
    public static double max(Span x, ChunkPool pool, CancelToken token) {
        return extreme(x, false, pool, token);
    }

    /**
     * {@code y := A x} for a row-major {@code rows x cols} matrix in one span; rows are independent, so they are shared between the threads in
     * fixed groups. Each {@code y[i]} is bit-identical to {@code Reduce.dot} of row {@code i} and {@code x}. Heap: one row of {@code cols} values per thread.
     */
    @MathFunction(family = "ParallelReduce", since = "0.1.0", complexity = "O(rows cols / threads) time, O(cols) heap per thread",
            accuracy = "each element bit-identical to Reduce.dot of its row and x")
    public static void gemvRows(Span a, int rows, int cols, Vec x, MutableVec y, ChunkPool pool, CancelToken token) {
        if (a.length() != (long) rows * cols || x.length() != cols || y.length() != rows) {
            throw new IllegalArgumentException("gemvRows shapes: the span holds " + a.length() + " values for " + rows + " x " + cols
                    + ", x has " + x.length() + ", y has " + y.length());
        }
        int tasks = (rows + ROWS_PER_TASK - 1) / ROWS_PER_TASK;
        AtomicLong next = new AtomicLong();
        pool.runAll(token, (index, stop) -> {
            double[] row = new double[cols];
            Vec rowView = Vec.of(row);
            for (long t; !stop.getAsBoolean() && (t = next.getAndIncrement()) < tasks; ) {
                int from = (int) (t * ROWS_PER_TASK);
                int to = Math.min(rows, from + ROWS_PER_TASK);
                for (int i = from; i < to; i++) {
                    token.throwIfCancelled();
                    a.read((long) i * cols, row, 0, cols);
                    y.set(i, Reduce.dot(rowView, x));
                }
            }
        });
    }

    // Package-private: the segment size is a parameter so the tests can prove the combine rule with segments of 1, 2, 4... blocks.
    static double sum(Span x, ChunkPool pool, CancelToken token, int segmentBlocks) {
        return pairwise(x, null, (a, b, m) -> {
            double s = 0.0;
            for (int k = 0; k < m; k++) {
                s += a[k];
            }
            return s;
        }, pool, token, segmentBlocks);
    }

    static double dot(Span x, Span y, ChunkPool pool, CancelToken token, int segmentBlocks) {
        return pairwise(x, y, (a, b, m) -> {
            double s = 0.0;
            for (int k = 0; k < m; k++) {
                s += a[k] * b[k];
            }
            return s;
        }, pool, token, segmentBlocks);
    }

    private static double pairwise(Span x, Span y, Term term, ChunkPool pool, CancelToken token, int segmentBlocks) {
        if (segmentBlocks < 1 || Integer.bitCount(segmentBlocks) != 1) {
            throw new IllegalArgumentException("segmentBlocks must be a power of two: " + segmentBlocks);
        }
        long n = x.length();
        long segLen = (long) segmentBlocks * B;
        long segments = (n + segLen - 1) / segLen;
        if (segments > Integer.MAX_VALUE - 8) {
            throw new MathException("too many segments: " + segments);
        }
        double[] result = new double[(int) segments];
        AtomicLong next = new AtomicLong();
        pool.runAll(token, (index, stop) -> {
            double[] bx = new double[B];
            double[] by = y == null ? null : new double[B];
            PairwiseSum acc = new PairwiseSum(1);
            double[] one = new double[1];
            for (long s; !stop.getAsBoolean() && (s = next.getAndIncrement()) < segments; ) {
                long from = s * segLen;
                long to = Math.min(n, from + segLen);
                for (long i = from; i < to; i += B) {
                    if (stop.getAsBoolean()) {
                        return;
                    }
                    int m = (int) Math.min(B, to - i);
                    x.read(i, bx, 0, m);
                    if (y != null) {
                        y.read(i, by, 0, m);
                    }
                    one[0] = term.block(bx, by, m);
                    acc.addBlock(one);
                }
                acc.finish(one);
                result[(int) s] = one[0];
            }
        });
        return combine(result, n, segmentBlocks);
    }

    /**
     * Combines the segment values in order with the binary-counter rule of {@link PairwiseSum}: each full segment is a subtree of height
     * log2(segmentBlocks); the last segment, when it holds fewer blocks, is already folded newest to oldest, so it starts the final fold.
     */
    static double combine(double[] seg, long n, int segmentBlocks) {
        if (seg.length == 0) {
            return 0.0;
        }
        long segLen = (long) segmentBlocks * B;
        boolean tailPartial = n % ((long) segLen) != 0 && (n % segLen + B - 1) / B < segmentBlocks;
        int full = tailPartial ? seg.length - 1 : seg.length;
        int height = Integer.numberOfTrailingZeros(segmentBlocks);
        double[] val = new double[64];
        int[] lvl = new int[64];
        int top = 0;
        for (int i = 0; i < full; i++) {
            val[top] = seg[i];
            lvl[top] = height;
            top++;
            while (top >= 2 && lvl[top - 1] == lvl[top - 2]) {
                val[top - 2] = val[top - 2] + val[top - 1];
                lvl[top - 2]++;
                top--;
            }
        }
        double acc;
        int i;
        if (tailPartial) {
            acc = seg[seg.length - 1];
            i = top - 1;
        } else {
            acc = val[top - 1];
            i = top - 2;
        }
        for (; i >= 0; i--) {
            acc = val[i] + acc;
        }
        return acc;
    }

    private static double extreme(Span x, boolean smallest, ChunkPool pool, CancelToken token) {
        long n = x.length();
        if (n == 0) {
            throw new MathException("the span is empty: there is no " + (smallest ? "minimum" : "maximum"));
        }
        long segLen = (long) SEGMENT_BLOCKS * B;
        int segments = (int) ((n + segLen - 1) / segLen);
        double[] result = new double[segments];
        AtomicLong next = new AtomicLong();
        pool.runAll(token, (index, stop) -> {
            double[] blk = new double[B];
            for (long s; !stop.getAsBoolean() && (s = next.getAndIncrement()) < segments; ) {
                long from = s * segLen;
                long to = Math.min(n, from + segLen);
                double best = Double.NaN;
                boolean first = true;
                for (long i = from; i < to; i += B) {
                    if (stop.getAsBoolean()) {
                        return;
                    }
                    int m = (int) Math.min(B, to - i);
                    x.read(i, blk, 0, m);
                    for (int k = 0; k < m; k++) {
                        double v = blk[k];
                        if (Double.isNaN(v)) {
                            best = Double.NaN;
                            first = false;
                            break;
                        }
                        if (first || (smallest ? v < best : v > best)) {
                            best = v;
                            first = false;
                        }
                    }
                    if (Double.isNaN(best)) {
                        break;
                    }
                }
                result[(int) s] = best;
            }
        });
        double best = result[0];
        for (int s = 1; s < segments && !Double.isNaN(best); s++) {
            double v = result[s];
            if (Double.isNaN(v) || (smallest ? v < best : v > best)) {
                best = v;
            }
        }
        return best;
    }
}
