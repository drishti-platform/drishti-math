/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;

/** Copies between the views and the column-major heap arrays the native calls take, and checks values are finite. */
final class Packing {
    private Packing() {
    }

    /** The matrix as a new column-major array with leading dimension {@code rows}. */
    static double[] colMajor(Mat a) {
        int m = a.rows();
        int n = a.cols();
        double[] r = new double[m * n];
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < m; i++) {
                r[j * m + i] = a.get(i, j);
            }
        }
        return r;
    }

    static double[] colMajor(MutableMat a) {
        return colMajor(a.asMat());
    }

    /** The row-major view of a column-major {@code rows x cols} array. */
    static Mat rowMajorOf(double[] col, int rows, int cols) {
        double[] r = new double[rows * cols];
        for (int j = 0; j < cols; j++) {
            for (int i = 0; i < rows; i++) {
                r[i * cols + j] = col[j * rows + i];
            }
        }
        return Mat.rowMajor(r, rows, cols);
    }

    static void store(double[] col, MutableMat c) {
        int m = c.rows();
        for (int j = 0; j < c.cols(); j++) {
            for (int i = 0; i < m; i++) {
                c.set(i, j, col[j * m + i]);
            }
        }
    }

    static void store(double[] v, MutableVec y) {
        for (int i = 0; i < v.length; i++) {
            y.set(i, v[i]);
        }
    }

    static boolean finite(Mat a) {
        for (int i = 0; i < a.rows(); i++) {
            for (int j = 0; j < a.cols(); j++) {
                if (!Double.isFinite(a.get(i, j))) {
                    return false;
                }
            }
        }
        return true;
    }

    static boolean finite(Vec x) {
        for (int i = 0; i < x.length(); i++) {
            if (!Double.isFinite(x.get(i))) {
                return false;
            }
        }
        return true;
    }

    static boolean finite(double[] v) {
        for (double d : v) {
            if (!Double.isFinite(d)) {
                return false;
            }
        }
        return true;
    }
}
