/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.arrow;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Lease;
import com.ash.drishtiplatform.math.memory.Span;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import org.apache.arrow.memory.ArrowBuf;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.Float8Vector;

/**
 * Arrow float64 columns as views, without a copy. The data buffer of a {@code Float8Vector} is little-endian and contiguous, which is what
 * {@link Vec} reads; a column that arrives as several record batches is one {@link Span} of one chunk per batch. The host owns the Arrow
 * memory and its allocator: a view is valid only while the vector is open, so spans made here take the lease the host (or the consumer's
 * adapter of the engine API's lease) holds for the batches.
 *
 * <p>Nulls: a view over a column that has nulls would read garbage under the null slots, so the views refuse such a column in words;
 * {@link #nullsAsNaN} copies a column with nulls into a heap array with NaN for every null. This is the only module that imports Arrow.
 */
public final class ArrowViews {
    private ArrowViews() {
    }

    /** A read-only view of the values of a float64 column; the column must have no nulls. */
    @MathFunction(family = "ArrowViews", since = "0.1.0", complexity = "O(1) time, no copy", accuracy = "exact (the same bits)")
    public static Vec vec(Float8Vector column) {
        requireNoNulls(column);
        int n = column.getValueCount();
        if (n == 0) {
            return Vec.of();
        }
        ArrowBuf data = column.getDataBuffer();
        ByteBuffer bytes = data.nioBuffer(0, n * 8).asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
        return Vec.ofBytes(bytes);
    }

    /** One span over the columns of several record batches (chunk i is column i); every access checks {@code lease}. */
    @MathFunction(family = "ArrowViews", since = "0.1.0", complexity = "O(chunks) time, no copy of values", accuracy = "exact (the same bits)")
    public static Span span(Lease lease, List<Float8Vector> columns) {
        Vec[] chunks = new Vec[columns.size()];
        for (int i = 0; i < chunks.length; i++) {
            chunks[i] = vec(columns.get(i));
        }
        return Span.of(lease, chunks);
    }

    /** A copy of a float64 column as a heap array, with NaN for every null. */
    @MathFunction(family = "ArrowViews", since = "0.1.0", complexity = "O(n) time, 8n bytes of heap", accuracy = "exact")
    public static double[] nullsAsNaN(Float8Vector column) {
        int n = column.getValueCount();
        double[] r = new double[n];
        for (int i = 0; i < n; i++) {
            r[i] = column.isNull(i) ? Double.NaN : column.get(i);
        }
        return r;
    }

    /** Copies a view into a new Arrow column (named {@code name}) allocated from {@code allocator}; the caller closes the column. */
    @MathFunction(family = "ArrowViews", since = "0.1.0", complexity = "O(n) time, 8n bytes off-heap", accuracy = "exact")
    public static Float8Vector toArrow(Vec values, String name, BufferAllocator allocator) {
        Float8Vector v = new Float8Vector(name, allocator);
        try {
            v.allocateNew(values.length());
            for (int i = 0; i < values.length(); i++) {
                v.set(i, values.get(i));
            }
            v.setValueCount(values.length());
            return v;
        } catch (RuntimeException e) {
            v.close();
            throw e;
        }
    }

    /**
     * One span over a float64 column of a mapped Arrow file: one chunk per record batch, read in place from the map, every access checking
     * {@code lease}. The column must be float64 and have no nulls ({@link #nullsAsNaN(MappedArrowFile, String, int)} is the copy).
     */
    @MathFunction(family = "ArrowViews", since = "0.1.0", complexity = "O(batches) time, no copy of values", accuracy = "exact (the same bits)")
    public static Span span(MappedArrowFile file, String column, Lease lease) {
        MappedArrowFile.Field f = file.field(column);
        if (!"float64".equals(f.type())) {
            throw new MathException("the column " + column + " is " + f.type() + ", not float64");
        }
        Vec[] chunks = new Vec[file.batches()];
        for (int b = 0; b < chunks.length; b++) {
            if (file.nullCount(b, column) > 0) {
                throw new MathException("the column " + column + " has " + file.nullCount(b, column)
                        + " nulls in batch " + b + ": fill or drop them first, or copy it with ArrowViews.nullsAsNaN");
            }
            chunks[b] = file.batchRows(b) == 0 ? Vec.of() : Vec.ofBytes(file.data(b, column));
        }
        return Span.of(lease, chunks);
    }

    /** A row-major matrix over a fixed-size-list float64 column of one record batch of a mapped file: {@code rows x width}, no copy. */
    @MathFunction(family = "ArrowViews", since = "0.1.0", complexity = "O(1) time, no copy", accuracy = "exact (the same bits)")
    public static Mat mat(MappedArrowFile file, String column, int batch) {
        MappedArrowFile.Field f = file.field(column);
        if (!f.type().startsWith("list_float64[")) {
            throw new MathException("the column " + column + " is " + f.type() + ", not a fixed-size list of float64");
        }
        if (file.nullCount(batch, column) > 0 || file.childNullCount(batch, column) > 0) {
            throw new MathException("the column " + column + " has nulls in batch " + batch + ": a matrix view needs every value");
        }
        return Mat.rowMajor(file.child(batch, column).asDoubleBuffer(), file.batchRows(batch), f.width());
    }

    /** A copy of a float64 column of one batch of a mapped file as a heap array, NaN for every null (the one copy). */
    @MathFunction(family = "ArrowViews", since = "0.1.0", complexity = "O(n) time, 8n bytes of heap", accuracy = "exact")
    public static double[] nullsAsNaN(MappedArrowFile file, String column, int batch) {
        if (!"float64".equals(file.field(column).type())) {
            throw new MathException("the column " + column + " is " + file.field(column).type() + ", not float64");
        }
        int n = file.batchRows(batch);
        java.nio.DoubleBuffer d = file.data(batch, column).asDoubleBuffer();
        java.nio.ByteBuffer valid = file.validity(batch, column);
        double[] r = new double[n];
        for (int i = 0; i < n; i++) {
            boolean ok = valid == null || (valid.get(i >> 3) & (1 << (i & 7))) != 0;
            r[i] = ok ? d.get(i) : Double.NaN;
        }
        return r;
    }

    private static void requireNoNulls(Float8Vector column) {
        if (column.getNullCount() > 0) {
            throw new MathException("the column " + column.getName() + " has " + column.getNullCount()
                    + " nulls: fill or drop them first, or copy it with ArrowViews.nullsAsNaN");
        }
    }
}
