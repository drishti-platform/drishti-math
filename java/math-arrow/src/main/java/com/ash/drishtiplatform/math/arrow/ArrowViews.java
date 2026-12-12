/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.arrow;

import com.ash.drishtiplatform.math.core.MathException;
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

    private static void requireNoNulls(Float8Vector column) {
        if (column.getNullCount() > 0) {
            throw new MathException("the column " + column.getName() + " has " + column.getNullCount()
                    + " nulls: fill or drop them first, or copy it with ArrowViews.nullsAsNaN");
        }
    }
}
