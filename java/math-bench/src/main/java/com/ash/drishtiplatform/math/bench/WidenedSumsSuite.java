/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.bench;

import com.ash.drishtiplatform.math.simd.vector.WidenedSums;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;

/**
 * PREVIEW bench of {@code math-simd-vector}: a mapped file of {@code rows x 509} little-endian float32 values (the shape of the host's hot file)
 * summed by column into float64 three ways: the host's loop ({@code FloatBuffer} into a scratch row, then {@code acc[j] += s[j]}), the scalar twin
 * and the Vector API path, at 10,000, 200,000 and 1,000,000 rows. Best of N runs; the last column says whether the three answers have the same
 * bits. Prints markdown rows for {@code docs/BENCHMARK.md}. Not run by the build. Usage:
 * {@code java --add-modules jdk.incubator.vector -Xmx256m -cp math-benchmarks.jar com.ash.drishtiplatform.math.bench.WidenedSumsSuite <scratch-dir> [rows...]};
 * the folder must not be under /tmp (RAM); the file is deleted at the end.
 */
public final class WidenedSumsSuite {
    private static final int WIDTH = 509;
    private static final ValueLayout.OfFloat FLOAT_LE = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private WidenedSumsSuite() {
    }

    /** Runs the suite; see the class comment for the arguments. */
    public static void main(String[] args) throws IOException {
        if (args.length < 1) {
            throw new IllegalArgumentException("usage: WidenedSumsSuite <scratch-dir> [rows...]");
        }
        Path root = Paths.get(args[0]).toAbsolutePath();
        if (root.startsWith("/tmp")) {
            throw new IllegalArgumentException("scratch must not be under /tmp (it is RAM): " + root);
        }
        long[] sizes = args.length > 1 ? Arrays.stream(args, 1, args.length).mapToLong(Long::parseLong).toArray() : new long[] {10_000, 200_000, 1_000_000};
        Files.createDirectories(root);
        System.out.println("| rows x 509 float32 | host loop ms | scalar twin ms | Vector API ms | vector vs host | same bits | shape |");
        System.out.println("|---|---|---|---|---|---|---|");
        for (long rows : sizes) {
            Path f = Files.createTempFile(root, "widened-", ".bin");
            try (FileChannel ch = FileChannel.open(f, StandardOpenOption.READ, StandardOpenOption.WRITE); Arena arena = Arena.ofShared()) {
                MemorySegment seg = ch.map(FileChannel.MapMode.READ_WRITE, 0, 4L * rows * WIDTH, arena);
                for (long i = 0; i < rows * WIDTH; i++) {
                    seg.set(FLOAT_LE, 4 * i, (float) (((i * 31 + (i / WIDTH) * 17) % 801 - 400) * 0.25 + 1e-3 * (i % WIDTH)));
                }
                int reps = rows <= 10_000 ? 40 : rows <= 200_000 ? 12 : 5;
                double[] host = new double[WIDTH];
                double[] scalar = new double[WIDTH];
                double[] vector = new double[WIDTH];
                long tHost = Long.MAX_VALUE;
                long tScalar = Long.MAX_VALUE;
                long tVector = Long.MAX_VALUE;
                for (int r = 0; r < reps; r++) {
                    Arrays.fill(host, 0);
                    long t = System.nanoTime();
                    hostLoop(host, seg, rows);
                    tHost = Math.min(tHost, System.nanoTime() - t);
                    Arrays.fill(scalar, 0);
                    t = System.nanoTime();
                    WidenedSums.addRowsIntoScalar(scalar, seg, WIDTH, 0, rows);
                    tScalar = Math.min(tScalar, System.nanoTime() - t);
                    Arrays.fill(vector, 0);
                    t = System.nanoTime();
                    WidenedSums.addRowsInto(vector, seg, WIDTH, 0, rows);
                    tVector = Math.min(tVector, System.nanoTime() - t);
                }
                boolean same = Arrays.equals(host, scalar) && Arrays.equals(host, vector);
                System.out.printf("| %,d | %.2f | %.2f | %.2f | %.2fx | %s | %s |%n", rows, tHost / 1e6, tScalar / 1e6, tVector / 1e6, (double) tHost / tVector, same,
                        WidenedSums.shape());
            } finally {
                Files.deleteIfExists(f);
            }
        }
    }

    /** The host's loop (MappedMatrix.addRangeInto): pieces of at most 1 GiB as float buffers, a scratch row, then the column adds. */
    private static void hostLoop(double[] acc, MemorySegment seg, long rows) {
        int rowsPerPiece = (int) ((1L << 30) / (4L * WIDTH));
        float[] s = new float[WIDTH];
        for (long p = 0; p < rows; p += rowsPerPiece) {
            int n = (int) Math.min(rowsPerPiece, rows - p);
            FloatBuffer fb = seg.asSlice(4L * p * WIDTH, 4L * n * WIDTH).asByteBuffer().order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            for (int r = 0; r < n; r++) {
                fb.get(r * WIDTH, s, 0, WIDTH);
                for (int j = 0; j < WIDTH; j++) {
                    acc[j] += s[j];
                }
            }
        }
    }
}
