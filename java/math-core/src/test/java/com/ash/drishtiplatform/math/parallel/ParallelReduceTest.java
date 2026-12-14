/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.parallel;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

/** Parallel results are the serial bits whatever the thread count, the chunk lengths and the segment size; cancellation and failures are clean. */
class ParallelReduceTest {
    private static final int[] THREADS = {1, 2, 8, 24};

    /** Values whose magnitudes span ten orders, so any change of summation order changes the bits. */
    static double[] wild(int n, long seed) {
        Random r = new Random(seed);
        double[] a = new double[n];
        for (int i = 0; i < n; i++) {
            a[i] = r.nextGaussian() * Math.pow(10, r.nextInt(11) - 5);
        }
        return a;
    }

    /** The values cut into chunks of unequal lengths (not multiples of 128). */
    static Span chunked(double[] a, long seed) {
        Random r = new Random(seed);
        List<Vec> chunks = new ArrayList<>();
        int at = 0;
        while (at < a.length) {
            int len = Math.min(a.length - at, 1 + r.nextInt(70_001));
            chunks.add(Vec.of(a, at, len, 1));
            at += len;
        }
        return chunks.isEmpty() ? Span.of(Vec.of(new double[0])) : Span.of(chunks.toArray(new Vec[0]));
    }

    private static void same(double expected, double actual, String what) {
        assertEquals(Double.doubleToRawLongBits(expected), Double.doubleToRawLongBits(actual), what + ": " + expected + " vs " + actual);
    }

    @Test
    void tinySegmentsProveTheCombineRuleForEverySizeAndThreadCount() {
        for (int threads : THREADS) {
            try (ChunkPool pool = ChunkPool.create(threads)) {
                for (int segBlocks : new int[] {1, 2, 4, 8, 16}) {
                    for (int n : new int[] {0, 1, 127, 128, 129, 255, 256, 257, 384, 1000, 2048, 2049, 3000, 4096, 4097, 5000, 9999, 16384, 16385, 20000}) {
                        double[] a = wild(n, 100 + n);
                        Span s = chunked(a, n);
                        same(Reduce.sum(Vec.of(a)), ParallelReduce.sum(s, pool, CancelToken.none(), segBlocks),
                                "sum n=" + n + " seg=" + segBlocks + " threads=" + threads);
                    }
                }
            }
        }
    }

    @Test
    void sumAsumAndDotEqualTheSerialBitsAtTheRealSegmentSize() {
        int seg = ParallelReduce.SEGMENT_BLOCKS * 128;
        int[] sizes = {0, 1, 5, seg - 1, seg, seg + 1, 2 * seg, 3 * seg + 77, 5 * seg, 7 * seg + 128, 8 * seg};
        for (int n : sizes) {
            double[] a = wild(n, 7 + n);
            double[] b = wild(n, 13 + n);
            double sumRef = Reduce.sum(Vec.of(a));
            double asumRef = Reduce.asum(Vec.of(a));
            double dotRef = Reduce.dot(Vec.of(a), Vec.of(b));
            for (int threads : THREADS) {
                try (ChunkPool pool = ChunkPool.create(threads)) {
                    CancelToken t = CancelToken.none();
                    same(sumRef, ParallelReduce.sum(chunked(a, 1), pool, t), "sum n=" + n + " threads=" + threads);
                    same(asumRef, ParallelReduce.asum(chunked(a, 2), pool, t), "asum n=" + n + " threads=" + threads);
                    same(dotRef, ParallelReduce.dot(chunked(a, 3), chunked(b, 4), pool, t), "dot n=" + n + " threads=" + threads);
                }
            }
        }
    }

    @Test
    void theResultDoesNotDependOnTimingEitherRepeatedRunsAgree() {
        double[] a = wild(1_500_000, 42);
        Span s = chunked(a, 5);
        double ref = Reduce.sum(Vec.of(a));
        try (ChunkPool pool = ChunkPool.create(8)) {
            for (int run = 0; run < 25; run++) {
                same(ref, ParallelReduce.sum(s, pool, CancelToken.none()), "run " + run);
            }
        }
    }

    @Test
    void minMaxAreExactAndSeeNaN() {
        double[] a = wild(600_000, 9);
        a[400_001] = -1e30;
        a[250_000] = 1e30;
        double[] withNaN = a.clone();
        withNaN[599_999] = Double.NaN;
        for (int threads : THREADS) {
            try (ChunkPool pool = ChunkPool.create(threads)) {
                same(-1e30, ParallelReduce.min(chunked(a, 1), pool, CancelToken.none()), "min");
                same(1e30, ParallelReduce.max(chunked(a, 1), pool, CancelToken.none()), "max");
                assertTrue(Double.isNaN(ParallelReduce.min(chunked(withNaN, 1), pool, CancelToken.none())));
                assertTrue(Double.isNaN(ParallelReduce.max(chunked(withNaN, 1), pool, CancelToken.none())));
                assertThrows(RuntimeException.class, () -> ParallelReduce.min(Span.of(Vec.of(new double[0])), pool, CancelToken.none()));
            }
        }
    }

    @Test
    void gemvRowsEqualsTheSerialDotOfEachRow() {
        int rows = 1000;
        int cols = 509;
        double[] m = wild(rows * cols, 3);
        Vec x = Vec.of(wild(cols, 4));
        double[] ref = new double[rows];
        for (int i = 0; i < rows; i++) {
            ref[i] = Reduce.dot(Vec.of(m, i * cols, cols, 1), x);
        }
        for (int threads : THREADS) {
            try (ChunkPool pool = ChunkPool.create(threads)) {
                double[] y = new double[rows];
                ParallelReduce.gemvRows(chunked(m, 8), rows, cols, x, MutableVec.of(y), pool, CancelToken.none());
                for (int i = 0; i < rows; i++) {
                    same(ref[i], y[i], "row " + i + " threads=" + threads);
                }
            }
        }
    }

    @Test
    void aCancelledTokenStopsTheCallBeforeAnyWork() {
        CancelToken t = CancelToken.create();
        t.cancel();
        try (ChunkPool pool = ChunkPool.create(4)) {
            assertThrows(CancelledException.class, () -> ParallelReduce.sum(chunked(wild(10_000, 1), 1), pool, t));
        }
        assertThrows(UnsupportedOperationException.class, () -> CancelToken.none().cancel());
    }

    @Test
    void cancellingWhileRunningEndsTheCallPromptlyOnEveryThreadCount() throws Exception {
        // 600M values: the same 8 MB chunk 75 times (read-only sharing); a full serial pass takes seconds
        Vec chunk = Vec.of(wild(1 << 20, 11));
        Vec[] parts = new Vec[600];
        java.util.Arrays.fill(parts, chunk);
        Span big = Span.of(parts);
        for (int threads : new int[] {1, 2, 8}) {
            try (ChunkPool pool = ChunkPool.create(threads)) {
                CancelToken t = CancelToken.create();
                Thread canceller = new Thread(() -> {
                    try {
                        Thread.sleep(40);
                    } catch (InterruptedException e) {
                        return;
                    }
                    t.cancel();
                });
                long t0 = System.nanoTime();
                canceller.start();
                assertThrows(CancelledException.class, () -> ParallelReduce.sum(big, pool, t));
                long ms = (System.nanoTime() - t0) / 1_000_000;
                canceller.join();
                assertTrue(ms < 3000, "cancel took " + ms + " ms on " + threads + " threads");
                // the pool is still usable after a cancelled call
                same(Reduce.sum(chunk), ParallelReduce.sum(Span.of(chunk), pool, CancelToken.none()), "after cancel");
            }
        }
    }

    @Test
    void aFailureInAWorkerReachesTheCallerAndTheOthersStop() {
        Span s = chunked(wild(2_000_000, 5), 6);
        Span shorter = chunked(wild(1_999_999, 5), 6);
        try (ChunkPool pool = ChunkPool.create(8)) {
            assertThrows(IllegalArgumentException.class, () -> ParallelReduce.dot(s, shorter, pool, CancelToken.none()));
            Span closedLease = Span.of(com.ash.drishtiplatform.math.memory.Lease.open("test"),
                    Vec.of(wild(3_000_000, 1)));
            // a lease closed early: every read fails; the failure is the caller's exception, not a hang
            closedLease.lease().close();
            assertThrows(RuntimeException.class, () -> ParallelReduce.sum(closedLease, pool, CancelToken.none()));
            same(Reduce.sum(Vec.of(wild(2_000_000, 5))), ParallelReduce.sum(s, pool, CancelToken.none()), "usable after failure");
        }
    }

    @Test
    void theInterruptOfTheCallingThreadCancelsTheCall() throws Exception {
        Vec chunk = Vec.of(wild(1 << 20, 12));
        Vec[] parts = new Vec[600];
        java.util.Arrays.fill(parts, chunk);
        Span big = Span.of(parts);
        try (ChunkPool pool = ChunkPool.create(2)) {
            Throwable[] caught = new Throwable[1];
            boolean[] flag = new boolean[1];
            Thread caller = new Thread(() -> {
                try {
                    ParallelReduce.sum(big, pool, CancelToken.none());
                } catch (Throwable e) {
                    caught[0] = e;
                    flag[0] = Thread.currentThread().isInterrupted();
                }
            });
            caller.start();
            Thread.sleep(40);
            caller.interrupt();
            caller.join(10_000);
            assertFalse(caller.isAlive());
            assertTrue(caught[0] instanceof CancelledException, String.valueOf(caught[0]));
            assertTrue(flag[0], "the interrupt flag is restored");
        }
    }

    @Test
    void poolsAreBoundedNamedAndLeaveNoThreadsBehind() throws Exception {
        assertThrows(IllegalArgumentException.class, () -> ChunkPool.create(0));
        assertThrows(IllegalArgumentException.class, () -> ChunkPool.create(ChunkPool.MAX_THREADS + 1));
        long before = chunkThreads();
        try (ChunkPool serial = ChunkPool.serial()) {
            assertEquals(1, serial.threads());
            assertEquals(before, chunkThreads(), "a serial pool starts no thread");
        }
        ChunkPool pool = ChunkPool.create(6);
        same(Reduce.sum(Vec.of(wild(500_000, 2))), ParallelReduce.sum(chunked(wild(500_000, 2), 1), pool, CancelToken.none()), "sum");
        assertEquals(before + 5, chunkThreads(), "threads - 1 pool threads (the caller is the sixth)");
        pool.close();
        pool.close();
        for (int i = 0; i < 100 && chunkThreads() > before; i++) {
            Thread.sleep(20);
        }
        assertEquals(before, chunkThreads(), "no pool thread after close");
        assertThrows(IllegalStateException.class, () -> ParallelReduce.sum(chunked(wild(10, 1), 1), pool, CancelToken.none()));
    }

    private static long chunkThreads() {
        return Thread.getAllStackTraces().keySet().stream().filter(t -> t.getName().startsWith("drishti-math-chunk-") && t.isAlive()).count();
    }
}
