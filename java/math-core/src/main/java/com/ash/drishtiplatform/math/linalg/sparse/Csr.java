/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg.sparse;

import com.ash.drishtiplatform.math.core.MathException;
import java.util.Arrays;

/**
 * A sparse matrix in compressed sparse row form: {@code rowPtr[i] .. rowPtr[i+1]} index the entries of row i in {@code columns} and
 * {@code values}, columns strictly increasing within a row. Heap arrays; the products and the conjugate gradient solver are in {@link Sparse}.
 */
public final class Csr {
    private final int rows;
    private final int cols;
    private final int[] rowPtr;
    private final int[] columns;
    private final double[] values;

    private Csr(int rows, int cols, int[] rowPtr, int[] columns, double[] values) {
        this.rows = rows;
        this.cols = cols;
        this.rowPtr = rowPtr;
        this.columns = columns;
        this.values = values;
    }

    /**
     * Builds a matrix from coordinate triplets in any order; entries at the same position are added in the order given. Fails in words on an
     * index outside the shape.
     */
    public static Csr fromTriplets(int rows, int cols, int[] rowIndex, int[] colIndex, double[] value) {
        if (rows < 0 || cols < 0 || rowIndex.length != colIndex.length || rowIndex.length != value.length) {
            throw new IllegalArgumentException("invalid shape or triplet arrays of different lengths");
        }
        int nz = value.length;
        int[] count = new int[rows + 1];
        for (int k = 0; k < nz; k++) {
            if (rowIndex[k] < 0 || rowIndex[k] >= rows || colIndex[k] < 0 || colIndex[k] >= cols) {
                throw new MathException("triplet " + k + " is at (" + rowIndex[k] + ", " + colIndex[k] + "), outside " + rows + " x " + cols);
            }
            count[rowIndex[k] + 1]++;
        }
        for (int i = 0; i < rows; i++) {
            count[i + 1] += count[i];
        }
        int[] next = Arrays.copyOf(count, rows);
        int[] order = new int[nz];
        for (int k = 0; k < nz; k++) {
            order[next[rowIndex[k]]++] = k;
        }
        int[] ptr = new int[rows + 1];
        int[] cidx = new int[nz];
        double[] val = new double[nz];
        int out = 0;
        for (int i = 0; i < rows; i++) {
            int from = count[i];
            int to = count[i + 1];
            Integer[] idx = new Integer[to - from];
            for (int k = from; k < to; k++) {
                idx[k - from] = order[k];
            }
            Arrays.sort(idx, (p, q) -> colIndex[p] != colIndex[q] ? Integer.compare(colIndex[p], colIndex[q]) : Integer.compare(p, q));
            int start = out;
            for (Integer k : idx) {
                if (out > start && cidx[out - 1] == colIndex[k]) {
                    val[out - 1] += value[k];
                } else {
                    cidx[out] = colIndex[k];
                    val[out] = value[k];
                    out++;
                }
            }
            ptr[i + 1] = out;
        }
        return new Csr(rows, cols, ptr, Arrays.copyOf(cidx, out), Arrays.copyOf(val, out));
    }

    /** Number of rows. */
    public int rows() {
        return rows;
    }

    /** Number of columns. */
    public int cols() {
        return cols;
    }

    /** Number of stored entries. */
    public int nonZeros() {
        return values.length;
    }

    /** A copy of the row pointers (length rows + 1). */
    public int[] rowPointers() {
        return rowPtr.clone();
    }

    /** A copy of the column indices. */
    public int[] columnIndices() {
        return columns.clone();
    }

    /** A copy of the stored values. */
    public double[] values() {
        return values.clone();
    }

    /** The diagonal as an array of {@code min(rows, cols)} values (zero where nothing is stored). */
    public double[] diagonal() {
        double[] d = new double[Math.min(rows, cols)];
        for (int i = 0; i < d.length; i++) {
            for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++) {
                if (columns[k] == i) {
                    d[i] = values[k];
                }
            }
        }
        return d;
    }

    /** The sum over row i of {@code a_ik * x[k]} in increasing column order, from a heap array of length cols. */
    double rowTimes(int i, double[] x) {
        double s = 0.0;
        for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++) {
            s += values[k] * x[columns[k]];
        }
        return s;
    }

    int[] rowPtrRef() {
        return rowPtr;
    }

    int[] columnsRef() {
        return columns;
    }

    double[] valuesRef() {
        return values;
    }
}
