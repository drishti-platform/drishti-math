/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import java.nio.DoubleBuffer;

/**
 * A read-only view of a {@code rows x cols} matrix of float64: element {@code (i, j)} is at {@code offset + i * rowStride + j * colStride}.
 * Row-major, column-major and a transpose are therefore the same type with different strides, and a transpose copies nothing.
 */
public final class Mat {
    final Buf buf;
    final int offset;
    final int rows;
    final int cols;
    final int rowStride;
    final int colStride;

    Mat(Buf buf, int offset, int rows, int cols, int rowStride, int colStride) {
        if (rows < 0 || cols < 0) {
            throw new IllegalArgumentException("the shape must not be negative: " + rows + " x " + cols);
        }
        if (rows > 0 && cols > 0) {
            long last = (long) offset + (long) (rows - 1) * rowStride + (long) (cols - 1) * colStride;
            if (offset < 0 || last < 0 || last >= buf.capacity()) {
                throw new IllegalArgumentException("the matrix view " + rows + " x " + cols + " does not fit its storage of "
                        + buf.capacity() + " values");
            }
        }
        this.buf = buf;
        this.offset = offset;
        this.rows = rows;
        this.cols = cols;
        this.rowStride = rowStride;
        this.colStride = colStride;
    }

    /** A row-major view of a heap array of {@code rows * cols} values. */
    public static Mat rowMajor(double[] values, int rows, int cols) {
        return new Mat(new Buf(values), 0, rows, cols, cols, 1);
    }

    /** A column-major view of a heap array of {@code rows * cols} values. */
    public static Mat colMajor(double[] values, int rows, int cols) {
        return new Mat(new Buf(values), 0, rows, cols, 1, rows);
    }

    /** A row-major view of the remaining values of a buffer. */
    public static Mat rowMajor(DoubleBuffer buffer, int rows, int cols) {
        DoubleBuffer d = buffer.duplicate();
        return new Mat(new Buf(d), d.position(), rows, cols, cols, 1);
    }

    /** A column-major view of the remaining values of a buffer. */
    public static Mat colMajor(DoubleBuffer buffer, int rows, int cols) {
        DoubleBuffer d = buffer.duplicate();
        return new Mat(new Buf(d), d.position(), rows, cols, 1, rows);
    }

    /** A row-major matrix from rows written out, for examples and tests. */
    public static Mat ofRows(double[]... rows) {
        int m = rows.length;
        int n = m == 0 ? 0 : rows[0].length;
        double[] a = new double[m * n];
        for (int i = 0; i < m; i++) {
            if (rows[i].length != n) {
                throw new IllegalArgumentException("row " + i + " has " + rows[i].length + " values, expected " + n);
            }
            System.arraycopy(rows[i], 0, a, i * n, n);
        }
        return rowMajor(a, m, n);
    }

    /** Number of rows. */
    public int rows() {
        return rows;
    }

    /** Number of columns. */
    public int cols() {
        return cols;
    }

    /** Element {@code (i, j)}. */
    public double get(int i, int j) {
        if (i < 0 || i >= rows || j < 0 || j >= cols) {
            throw new IndexOutOfBoundsException("(" + i + ", " + j + ") of " + rows + " x " + cols);
        }
        return buf.get(offset + i * rowStride + j * colStride);
    }

    /** The transpose, as a view of the same storage. */
    public Mat transpose() {
        return new Mat(buf, offset, cols, rows, colStride, rowStride);
    }

    /** Row {@code i} as a vector view. */
    public Vec row(int i) {
        if (i < 0 || i >= rows) {
            throw new IndexOutOfBoundsException("row " + i + " of " + rows);
        }
        return new Vec(buf, offset + i * rowStride, cols, colStride);
    }

    /** Column {@code j} as a vector view. */
    public Vec col(int j) {
        if (j < 0 || j >= cols) {
            throw new IndexOutOfBoundsException("column " + j + " of " + cols);
        }
        return new Vec(buf, offset + j * colStride, rows, rowStride);
    }

    /** The diagonal as a vector view. */
    public Vec diagonal() {
        return new Vec(buf, offset, Math.min(rows, cols), rowStride + colStride);
    }

    /** The storage as BLAS takes it, when this view is dense in one of the two layouts over a direct buffer (see {@link DirectView}); else empty. */
    public java.util.Optional<DirectView> direct() {
        return direct(false);
    }

    java.util.Optional<DirectView> direct(boolean writable) {
        DoubleBuffer d = rows == 0 || cols == 0 ? null : buf.direct(offset, writable);
        if (d == null) {
            return java.util.Optional.empty();
        }
        long extent;
        if (rowStride == 1 && colStride >= rows) {
            extent = (long) colStride * (cols - 1) + rows;
            return java.util.Optional.of(new DirectView(d, colStride, false, extent));
        }
        if (colStride == 1 && rowStride >= cols) {
            extent = (long) rowStride * (rows - 1) + cols;
            return java.util.Optional.of(new DirectView(d, rowStride, true, extent));
        }
        return java.util.Optional.empty();
    }

    /** A copy as a new row-major heap array. */
    public double[] toRowMajorArray() {
        double[] r = new double[rows * cols];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                r[i * cols + j] = buf.get(offset + i * rowStride + j * colStride);
            }
        }
        return r;
    }
}
