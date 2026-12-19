/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.simd.vector;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.ash.drishtiplatform.math.spi.MathHealth;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;

/**
 * The vector path and its scalar twin give the same bits as the loop of the host's mapped matrix (a {@link FloatBuffer} read into a scratch
 * row, {@code acc[j] += s[j]}), on widths around every vector length (tails), odd widths, row sub-ranges, unaligned starts, a mapped file,
 * and values that are NaN (quiet and with a payload), infinite, signed zero, subnormal and at the float limits.
 *
 * <p>"The same bits" is the raw 64-bit pattern of every value, with one rule from the Java language: a NaN equals a NaN whatever its sign and
 * payload ({@code Double.equals}). Java does not define which operand's payload a NaN sum carries, and the plain loop itself does not keep one:
 * the JIT may swap the operands of an addition, so the reference loop and the scalar twin already differ there (measured: {@code 0xfff8000020000000}
 * against {@code 0x7ff8024680000000} for the same column). Signed zeros, infinities and subnormals are compared bit for bit.
 */
class WidenedSumsTest {
    private static final ValueLayout.OfFloat FLOAT_LE = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final int[] WIDTHS = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 509, 1000};
    private static final float[] SPECIAL = {Float.NaN, Float.intBitsToFloat(0x7fc0_1234), Float.intBitsToFloat(0xffc0_0001), Float.POSITIVE_INFINITY,
        Float.NEGATIVE_INFINITY, -0.0f, 0.0f, Float.MIN_VALUE, -Float.MIN_VALUE, Float.MIN_NORMAL, Float.MAX_VALUE, -Float.MAX_VALUE, 1e-30f, 3.4e38f};

    /** The host's loop, written longhand: the reference both paths must match bit for bit. */
    private static void reference(double[] acc, MemorySegment rows, int width, long from, long to) {
        FloatBuffer fb = rows.asByteBuffer().order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        float[] s = new float[width];
        for (long r = from; r < to; r++) {
            fb.get((int) (r * width), s, 0, width);
            for (int j = 0; j < width; j++) {
                acc[j] += s[j];
            }
        }
    }

    private static void fill(MemorySegment seg, long count, long seed, double specialShare) {
        SplittableRandom rnd = new SplittableRandom(seed);
        for (long i = 0; i < count; i++) {
            float v;
            if (rnd.nextDouble() < specialShare) {
                v = SPECIAL[rnd.nextInt(SPECIAL.length)];
            } else {
                v = (float) ((rnd.nextDouble() - 0.5) * Math.pow(10, rnd.nextInt(-6, 7)));
            }
            seg.set(FLOAT_LE, 4 * i, v);
        }
    }

    private static double[] start(int width, long seed) {
        SplittableRandom rnd = new SplittableRandom(seed);
        double[] a = new double[width + 3];                 // longer than the width: the extra accumulators stay untouched
        for (int j = 0; j < a.length; j++) {
            a[j] = (rnd.nextDouble() - 0.5) * 1e3;
        }
        return a;
    }

    private static void assertBits(double[] want, double[] got, String what) {
        assertEquals(want.length, got.length, what);
        for (int j = 0; j < want.length; j++) {
            long w = Double.doubleToRawLongBits(want[j]);
            long g = Double.doubleToRawLongBits(got[j]);
            if (w != g && !(Double.isNaN(want[j]) && Double.isNaN(got[j]))) {
                throw new AssertionError(what + ": column " + j + " differs: " + want[j] + " (0x" + Long.toHexString(w) + ") against " + got[j] + " (0x"
                        + Long.toHexString(g) + ")");
            }
        }
    }

    private static void threeWays(MemorySegment seg, int width, long from, long to, long seed, String what) {
        double[] ref = start(width, seed);
        double[] scalar = ref.clone();
        double[] vector = ref.clone();
        reference(ref, seg, width, from, to);
        WidenedSums.addRowsIntoScalar(scalar, seg, width, from, to);
        WidenedSums.addRowsInto(vector, seg, width, from, to);
        assertBits(ref, scalar, what + " (scalar twin)");
        assertBits(ref, vector, what + " (vector)");
    }

    @Test
    void bothPathsGiveTheBitsOfTheHostLoopOnEveryWidth() {
        try (Arena arena = Arena.ofConfined()) {
            for (int width : WIDTHS) {
                int rows = 37;
                MemorySegment seg = arena.allocate(Math.max(1, 4L * rows * width));
                fill(seg, (long) rows * width, width * 7919L, 0.0);
                threeWays(seg, width, 0, rows, width, "width " + width + ", all rows");
                threeWays(seg, width, 5, 6, width + 1, "width " + width + ", one row");
                threeWays(seg, width, 11, 30, width + 2, "width " + width + ", rows 11..30");
                threeWays(seg, width, 9, 9, width + 3, "width " + width + ", no row");
                for (int count = 1; count <= 9; count++) {                 // whole blocks of four rows and every remainder
                    threeWays(seg, width, 3, 3 + count, width + 10L * count, "width " + width + ", " + count + " rows from row 3");
                }
            }
        }
    }

    @Test
    void nanInfinitiesSignedZerosAndSubnormalsKeepTheirBits() {
        try (Arena arena = Arena.ofConfined()) {
            for (int width : WIDTHS) {
                int rows = 23;
                MemorySegment seg = arena.allocate(Math.max(1, 4L * rows * width));
                fill(seg, (long) rows * width, 31L * width + 5, 0.35);
                threeWays(seg, width, 0, rows, 99 + width, "width " + width + " with special values");
            }
            // one value alone, column by column: a NaN with a payload, an infinity, -0.0 into -0.0
            for (float v : SPECIAL) {
                MemorySegment one = arena.allocate(4L * 17);
                for (int j = 0; j < 17; j++) {
                    one.set(FLOAT_LE, 4L * j, v);
                }
                double[] negZero = new double[17];
                java.util.Arrays.fill(negZero, -0.0);
                double[] a = negZero.clone();
                double[] b = negZero.clone();
                double[] c = negZero.clone();
                reference(a, one, 17, 0, 1);
                WidenedSums.addRowsIntoScalar(b, one, 17, 0, 1);
                WidenedSums.addRowsInto(c, one, 17, 0, 1);
                assertBits(a, b, "value " + v + " (scalar twin)");
                assertBits(a, c, "value " + v + " (vector)");
            }
        }
    }

    @Test
    void anUnalignedStartAndASliceGiveTheSameBits() {
        try (Arena arena = Arena.ofConfined()) {
            int width = 509;
            int rows = 19;
            MemorySegment block = arena.allocate(4L * rows * width + 16);
            for (long shift : new long[] {1, 2, 3, 4, 6, 12}) {
                MemorySegment seg = block.asSlice(shift, 4L * rows * width);
                fill(seg, (long) rows * width, shift, 0.05);
                threeWays(seg, width, 0, rows, shift, "start shifted by " + shift + " bytes");
            }
        }
    }

    @Test
    void aMappedFileGivesTheSameBits() throws IOException {
        Path dir = Paths.get(System.getProperty("java.io.tmpdir"));
        Files.createDirectories(dir);
        Path f = Files.createTempFile(dir, "widened-sums-", ".bin");
        try {
            int width = 509;
            int rows = 300;
            try (FileChannel ch = FileChannel.open(f, StandardOpenOption.READ, StandardOpenOption.WRITE); Arena arena = Arena.ofConfined()) {
                MemorySegment seg = ch.map(FileChannel.MapMode.READ_WRITE, 0, 4L * rows * width, arena);
                fill(seg, (long) rows * width, 42, 0.01);
                threeWays(seg, width, 0, rows, 7, "mapped file");
                threeWays(seg, width, 120, 299, 8, "mapped file, rows 120..299");
                ByteBuffer heap = ByteBuffer.allocate((int) seg.byteSize());
                heap.put(seg.asByteBuffer());
                threeWays(MemorySegment.ofBuffer(heap.flip()), width, 0, rows, 9, "the same bytes on the heap");
            }
        } finally {
            Files.deleteIfExists(f);
        }
    }

    @Test
    void manyRowsKeepTheBitsOfTheRowOrder() {
        // long chains of additions: any reordering of rows would show in the last bits
        try (Arena arena = Arena.ofConfined()) {
            int width = 67;
            int rows = 20_000;
            MemorySegment seg = arena.allocate(4L * rows * width);
            fill(seg, (long) rows * width, 2026, 0.0);
            threeWays(seg, width, 0, rows, 3, "20,000 rows");
        }
    }

    @Test
    void badArgumentsAreRefusedBeforeAnyRead() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seg = arena.allocate(4L * 10 * 8);
            double[] acc = new double[8];
            assertThrows(IllegalArgumentException.class, () -> WidenedSums.addRowsInto(acc, seg, 9, 0, 1));
            assertThrows(IllegalArgumentException.class, () -> WidenedSums.addRowsInto(acc, seg, 8, 0, 11));
            assertThrows(IllegalArgumentException.class, () -> WidenedSums.addRowsInto(acc, seg, 8, 3, 2));
            assertThrows(IllegalArgumentException.class, () -> WidenedSums.addRowsInto(acc, seg, -1, 0, 1));
            assertThrows(IllegalArgumentException.class, () -> WidenedSums.addRowsIntoScalar(acc, seg, 8, -1, 1));
            assertThrows(IllegalArgumentException.class, () -> WidenedSums.addRowsIntoScalar(acc, seg, 8, 0, Long.MAX_VALUE / 2));
            assertThrows(IllegalArgumentException.class, () -> WidenedSums.addRowsIntoScalar(null, seg, 8, 0, 1));
            assertEquals(0.0, acc[0]);
        }
    }

    @Test
    void theHealthIsUpAndTheShapeIsNamed() {
        assertEquals(MathHealth.State.UP, WidenedSums.health().state());
        assertTrue(WidenedSums.shape().contains("float64"), WidenedSums.shape());
    }
}
