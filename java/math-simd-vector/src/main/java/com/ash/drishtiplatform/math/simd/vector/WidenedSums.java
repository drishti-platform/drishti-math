/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.simd.vector;

import com.ash.drishtiplatform.math.spi.MathHealth;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorShape;
import jdk.incubator.vector.VectorSpecies;

/**
 * PREVIEW: rows of float32 values widened into float64 sums. The matrix is row-major, little-endian float32, {@code width} values per row, the
 * first row at byte 0 of the segment (a mapped file, an off-heap block or a slice of either; any alignment). For every column {@code j},
 * {@code acc[j] += (double) row[r][j]} for the rows {@code r} from {@code from} (inclusive) to {@code to} (exclusive), <b>in row order</b>.
 *
 * <p>The sum of each column is a chain of additions in row order, so the order is the one of the plain loop
 * ({@link #addRowsIntoScalar}, the twin): both give the same bits, NaN and infinities included (widening a float is exact; each addition rounds
 * once, lane by lane). The vector path loads as many floats as the preferred double vector has lanes, widens them in one conversion and adds
 * them to the accumulators, four rows per load and store of the accumulators (still in row order); the columns past the last whole vector and
 * the last rows run the scalar loop.
 *
 * <p>Needs {@code --add-modules jdk.incubator.vector}. Nothing else in the library calls it.
 */
public final class WidenedSums {
    private static final ValueLayout.OfFloat FLOAT_LE = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final VectorSpecies<Double> DOUBLES = DoubleVector.SPECIES_PREFERRED;
    /** Floats with as many lanes as {@link #DOUBLES}: one load widens into exactly one double vector. */
    private static final VectorSpecies<Float> FLOATS = VectorSpecies.of(float.class, VectorShape.forBitSize(DOUBLES.vectorBitSize() / 2));

    private WidenedSums() {
    }

    /** The vector path: {@code acc[j] += row[r][j]} over the rows {@code [from, to)}, in row order. Same bits as {@link #addRowsIntoScalar}. */
    public static void addRowsInto(double[] acc, MemorySegment rows, int width, long from, long to) {
        check(acc, rows, width, from, to);
        int lanes = DOUBLES.length();
        int bound = width - width % lanes;
        long rowBytes = 4L * width;
        long r = from;
        // four rows at a time: each accumulator vector is loaded once, gets the four rows in row order, and is stored once
        for (; r + 4 <= to; r += 4) {
            long b0 = r * rowBytes;
            for (int j = 0; j < bound; j += lanes) {
                long o = b0 + 4L * j;
                DoubleVector a = DoubleVector.fromArray(DOUBLES, acc, j);
                a = a.add(widen(rows, o));
                a = a.add(widen(rows, o + rowBytes));
                a = a.add(widen(rows, o + 2 * rowBytes));
                a = a.add(widen(rows, o + 3 * rowBytes));
                a.intoArray(acc, j);
            }
            for (int j = bound; j < width; j++) {
                long o = b0 + 4L * j;
                double v = acc[j];
                v += rows.get(FLOAT_LE, o);
                v += rows.get(FLOAT_LE, o + rowBytes);
                v += rows.get(FLOAT_LE, o + 2 * rowBytes);
                v += rows.get(FLOAT_LE, o + 3 * rowBytes);
                acc[j] = v;
            }
        }
        for (; r < to; r++) {
            long base = r * rowBytes;
            int j = 0;
            for (; j < bound; j += lanes) {
                DoubleVector.fromArray(DOUBLES, acc, j).add(widen(rows, base + 4L * j)).intoArray(acc, j);
            }
            for (; j < width; j++) {
                acc[j] += rows.get(FLOAT_LE, base + 4L * j);
            }
        }
    }

    /** {@code lanes} floats at byte {@code offset}, widened exactly into doubles. */
    private static DoubleVector widen(MemorySegment rows, long offset) {
        return (DoubleVector) FloatVector.fromMemorySegment(FLOATS, rows, offset, ByteOrder.LITTLE_ENDIAN).convertShape(VectorOperators.F2D, DOUBLES, 0);
    }

    /** The scalar twin: the plain loop, rows in order, columns in order. The reference of the parity tests. */
    public static void addRowsIntoScalar(double[] acc, MemorySegment rows, int width, long from, long to) {
        check(acc, rows, width, from, to);
        long rowBytes = 4L * width;
        for (long r = from; r < to; r++) {
            long base = r * rowBytes;
            for (int j = 0; j < width; j++) {
                acc[j] += rows.get(FLOAT_LE, base + 4L * j);
            }
        }
    }

    /** The vector shape in use, in words (for example {@code 8 x float64 (512 bits)}). */
    public static String shape() {
        return DOUBLES.length() + " x float64 (" + DOUBLES.vectorBitSize() + " bits), loads " + FLOATS.length() + " x float32";
    }

    /** UP whenever the class loads (the incubator module is then present); {@link #shape()} says what the vectors are. */
    public static MathHealth health() {
        return MathHealth.up();
    }

    private static void check(double[] acc, MemorySegment rows, int width, long from, long to) {
        if (acc == null || rows == null) {
            throw new IllegalArgumentException("the accumulators and the rows are required");
        }
        if (width < 0 || acc.length < width) {
            throw new IllegalArgumentException("width " + width + " does not fit the " + acc.length + " accumulators");
        }
        if (from < 0 || to < from) {
            throw new IllegalArgumentException("bad row range [" + from + ", " + to + ")");
        }
        if (to > 0 && width > 0 && Math.multiplyHigh(to, 4L * width) != 0 || to * 4L * width > rows.byteSize()) {
            throw new IllegalArgumentException("rows [" + from + ", " + to + ") of " + width + " float32 values pass the end of the " + rows.byteSize()
                    + "-byte segment");
        }
    }
}
