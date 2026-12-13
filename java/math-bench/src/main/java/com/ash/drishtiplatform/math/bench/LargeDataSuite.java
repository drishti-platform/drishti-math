/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.bench;

import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.MappedFile;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.memory.SpanReduce;
import com.ash.drishtiplatform.math.parallel.CancelToken;
import com.ash.drishtiplatform.math.parallel.ChunkPool;
import com.ash.drishtiplatform.math.parallel.ParallelReduce;
import java.io.IOException;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Comparator;
import java.util.List;
import java.util.stream.Stream;

/**
 * The large-data suite (design section 9): a P&amp;L store of positions x scenarios on mapped scratch, and a chunked span above 2 GiB, summed
 * and multiplied serially and in parallel, each run with the heap capped by the launcher ({@code -Xmx256m}) to prove the work is larger than the heap.
 * It prints one markdown table row per measurement (case, size, threads, seconds, heap used, peak RSS, same bits as serial) for {@code docs/BENCHMARK.md}.
 * Not run by the build or the tests. Usage: {@code java -Xmx256m -cp math-benchmarks.jar ...LargeDataSuite <scratch-dir> [positions] [gib]}; the
 * folder must be on the NVMe scratch, never under /tmp; the data is deleted at the end. Defaults: 200000 positions (0.8 GB), 2.1 GiB span.
 * Local limit: nothing above these sizes is run here; larger figures are extrapolated and labelled so.
 */
public final class LargeDataSuite {
    private static final int SCENARIOS = 509;

    private LargeDataSuite() {
    }

    /** Runs the suite; see the class comment for the arguments. */
    public static void main(String[] args) throws IOException {
        if (args.length < 1) {
            throw new IllegalArgumentException("usage: LargeDataSuite <scratch-dir> [positions] [gib]");
        }
        Path root = Paths.get(args[0]).toAbsolutePath();
        if (root.startsWith("/tmp")) {
            throw new IllegalArgumentException("scratch must not be under /tmp (it is RAM): " + root);
        }
        int positions = args.length > 1 ? Integer.parseInt(args[1]) : 200_000;
        double gib = args.length > 2 ? Double.parseDouble(args[2]) : 2.1;
        Files.createDirectories(root);
        Path dir = Files.createTempDirectory(root, "large-data-");
        System.out.println("| case | values | threads | seconds | heap used MB | peak RSS MB | same bits as serial |");
        System.out.println("|---|---|---|---|---|---|---|");
        try {
            sumSuite(dir, (long) (gib * (1L << 30) / 8));
            gemvSuite(dir, positions);
        } finally {
            try (Stream<Path> s = Files.walk(dir)) {
                for (Path p : s.sorted(Comparator.reverseOrder()).toList()) {
                    Files.deleteIfExists(p);
                }
            }
        }
    }

    private static void sumSuite(Path dir, long values) throws IOException {
        try (MappedFile f = MappedFile.create(dir.resolve("chunked.bin"), values, ByteOrder.LITTLE_ENDIAN, 1 << 24)) {
            double[] blk = new double[1 << 16];
            for (long at = 0; at < values; at += blk.length) {
                int m = (int) Math.min(blk.length, values - at);
                for (int k = 0; k < m; k++) {
                    blk[k] = Math.sin((at + k) * 1e-3) * 1e3;
                }
                f.mutableSpan().write(at, blk, 0, m);
            }
            f.flush();
            Span s = f.span();
            long t0 = System.nanoTime();
            double serial = SpanReduce.sum(s);
            row("sum, serial SpanReduce", values, 1, t0, true);
            for (int threads : List.of(1, 2, 8, 24)) {
                try (ChunkPool pool = ChunkPool.create(threads)) {
                    long t = System.nanoTime();
                    double p = ParallelReduce.sum(s, pool, CancelToken.none());
                    row("sum, ParallelReduce", values, threads, t, Double.doubleToRawLongBits(p) == Double.doubleToRawLongBits(serial));
                }
            }
        }
    }

    private static void gemvSuite(Path dir, int positions) throws IOException {
        long values = (long) positions * SCENARIOS;
        try (MappedFile f = MappedFile.create(dir.resolve("store.bin"), values, ByteOrder.LITTLE_ENDIAN, 1 << 24)) {
            double[] row = new double[SCENARIOS];
            for (int i = 0; i < positions; i++) {
                for (int j = 0; j < SCENARIOS; j++) {
                    row[j] = ((i * 31L + j * 17L) % 801 - 400) * 0.25 + 1e-7 * j;
                }
                f.mutableSpan().write((long) i * SCENARIOS, row, 0, SCENARIOS);
            }
            f.flush();
            double[] w = new double[SCENARIOS];
            for (int j = 0; j < SCENARIOS; j++) {
                w[j] = 1.0 / (1 + j);
            }
            Vec x = Vec.of(w);
            double[] serial = new double[positions];
            long t0 = System.nanoTime();
            SpanReduce.gemvRows(f.span(), positions, SCENARIOS, x, MutableVec.of(serial));
            row("gemv store x weights, serial", values, 1, t0, true);
            for (int threads : List.of(1, 2, 8, 24)) {
                try (ChunkPool pool = ChunkPool.create(threads)) {
                    double[] y = new double[positions];
                    long t = System.nanoTime();
                    ParallelReduce.gemvRows(f.span(), positions, SCENARIOS, x, MutableVec.of(y), pool, CancelToken.none());
                    boolean same = true;
                    for (int i = 0; i < positions && same; i++) {
                        same = Double.doubleToRawLongBits(y[i]) == Double.doubleToRawLongBits(serial[i]);
                    }
                    row("gemv store x weights, ParallelReduce", values, threads, t, same);
                }
            }
        }
    }

    private static void row(String what, long values, int threads, long startNanos, boolean same) {
        double sec = (System.nanoTime() - startNanos) / 1e9;
        Runtime rt = Runtime.getRuntime();
        long heap = (rt.totalMemory() - rt.freeMemory()) >> 20;
        System.out.printf("| %s | %d | %d | %.3f | %d | %d | %s |%n", what, values, threads, sec, heap, peakRssMb(), same);
    }

    /** VmHWM of this process in MB, or -1 where /proc is absent. */
    private static long peakRssMb() {
        try {
            for (String line : Files.readAllLines(Paths.get("/proc/self/status"))) {
                if (line.startsWith("VmHWM:")) {
                    return Long.parseLong(line.replaceAll("[^0-9]", "")) >> 10;
                }
            }
        } catch (IOException | NumberFormatException e) {
            return -1;
        }
        return -1;
    }
}
