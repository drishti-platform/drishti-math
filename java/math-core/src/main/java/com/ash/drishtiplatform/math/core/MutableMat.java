/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import java.nio.DoubleBuffer;

/** A writable matrix view, a type of its own so that a read-only {@link Mat} can never be written through. */
public final class MutableMat {
    private final Mat m;

    private MutableMat(Mat m) {
        this.m = m;
    }

    /** A new zero-filled row-major heap matrix. */
    public static MutableMat zeros(int rows, int cols) {
        return new MutableMat(Mat.rowMajor(new double[Math.multiplyExact(rows, cols)], rows, cols));
    }

    /** A writable row-major view of a heap array. */
    public static MutableMat rowMajor(double[] values, int rows, int cols) {
        return new MutableMat(Mat.rowMajor(values, rows, cols));
    }

    /** A writable column-major view of a heap array. */
    public static MutableMat colMajor(double[] values, int rows, int cols) {
        return new MutableMat(Mat.colMajor(values, rows, cols));
    }

    /** A writable row-major view of a buffer, which must not be read-only. */
    public static MutableMat rowMajor(DoubleBuffer buffer, int rows, int cols) {
        if (buffer.isReadOnly()) {
            throw new IllegalArgumentException("the buffer is read-only; use Mat.rowMajor for a read-only view");
        }
        return new MutableMat(Mat.rowMajor(buffer, rows, cols));
    }

    /** A writable column-major view of a buffer, which must not be read-only. */
    public static MutableMat colMajor(DoubleBuffer buffer, int rows, int cols) {
        if (buffer.isReadOnly()) {
            throw new IllegalArgumentException("the buffer is read-only; use Mat.colMajor for a read-only view");
        }
        return new MutableMat(Mat.colMajor(buffer, rows, cols));
    }

    /** Number of rows. */
    public int rows() {
        return m.rows;
    }

    /** Number of columns. */
    public int cols() {
        return m.cols;
    }

    /** Element {@code (i, j)}. */
    public double get(int i, int j) {
        return m.get(i, j);
    }

    /** Sets element {@code (i, j)}. */
    public void set(int i, int j, double value) {
        if (i < 0 || i >= m.rows || j < 0 || j >= m.cols) {
            throw new IndexOutOfBoundsException("(" + i + ", " + j + ") of " + m.rows + " x " + m.cols);
        }
        m.buf.set(m.offset + i * m.rowStride + j * m.colStride, value);
    }

    /** As {@link Mat#direct()}, empty also when the buffer is read-only. */
    public java.util.Optional<DirectView> direct() {
        return m.direct(true);
    }

    /** A read-only view of the same storage. */
    public Mat asMat() {
        return new Mat(m.buf.readOnly(), m.offset, m.rows, m.cols, m.rowStride, m.colStride);
    }
}
