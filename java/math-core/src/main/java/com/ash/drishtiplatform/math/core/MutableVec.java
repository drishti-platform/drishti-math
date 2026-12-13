/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import java.nio.DoubleBuffer;

/** A writable view of float64 values, a type of its own so that a read-only {@link Vec} can never be written through. */
public final class MutableVec {
    private final Vec v;

    private MutableVec(Vec v) {
        this.v = v;
    }

    /** A new zero-filled heap vector. */
    public static MutableVec zeros(int length) {
        return new MutableVec(Vec.of(new double[length]));
    }

    /** A writable view of a heap array. */
    public static MutableVec of(double[] values) {
        return new MutableVec(Vec.of(values));
    }

    /** A writable view of a part of a heap array with a stride. */
    public static MutableVec of(double[] values, int offset, int length, int stride) {
        return new MutableVec(Vec.of(values, offset, length, stride));
    }

    /** A writable view of a buffer, which must not be read-only. */
    public static MutableVec of(DoubleBuffer buffer) {
        if (buffer.isReadOnly()) {
            throw new IllegalArgumentException("the buffer is read-only; use Vec.of for a read-only view");
        }
        return new MutableVec(Vec.of(buffer));
    }

    /** As {@link Vec#direct()}, empty also when the buffer is read-only. */
    public java.util.Optional<DirectView> direct() {
        return v.direct(true);
    }

    /** Number of elements. */
    public int length() {
        return v.length;
    }

    /** Element {@code i}. */
    public double get(int i) {
        return v.get(i);
    }

    /** Sets element {@code i}. */
    public void set(int i, double value) {
        if (i < 0 || i >= v.length) {
            throw new IndexOutOfBoundsException("index " + i + " of " + v.length);
        }
        v.buf.set(v.offset + i * v.stride, value);
    }

    /** A read-only view of the same storage. */
    public Vec asVec() {
        return new Vec(v.buf.readOnly(), v.offset, v.length, v.stride);
    }
}
