/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.PairwiseSum;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;

/**
 * BLAS levels 1 to 3 on views, pure Java. The level-1 reductions (dot, norm, absolute sum, position of the extreme) live once, in
 * {@link Reduce}; this class holds the updates and the matrix products. Transposes are views ({@link Mat#transpose()}), so there are no
 * transpose flags. Output views must not overlap the inputs. Every sum of a product follows {@link PairwiseSum}, so {@code gemm} gives, for
 * each cell, exactly the bits of {@link Reduce#dot} of the row and the column, whatever the tiling.
 *
 * <p>When {@code beta} is zero the output is not read (a NaN in it is overwritten), as in the reference BLAS.
 */
public final class Blas {
    private static final int TILE = 32;

    private Blas() {
    }

    /** {@code y := alpha * x + y}; the product and the sum are rounded separately. */
    @MathFunction(family = "Blas", since = "0.1.0", complexity = "O(n) time, O(1) memory", accuracy = "each element is correctly rounded twice (product, sum)")
    public static void axpy(double alpha, Vec x, MutableVec y) {
        if (x.length() != y.length()) {
            throw new IllegalArgumentException("the vectors differ in length: " + x.length() + " and " + y.length());
        }
        for (int i = 0; i < x.length(); i++) {
            y.set(i, y.get(i) + alpha * x.get(i));
        }
    }

    /** {@code x := alpha * x}. */
    @MathFunction(family = "Blas", since = "0.1.0", complexity = "O(n) time, O(1) memory", accuracy = "each element is correctly rounded")
    public static void scal(double alpha, MutableVec x) {
        for (int i = 0; i < x.length(); i++) {
            x.set(i, alpha * x.get(i));
        }
    }

    /** {@code y := alpha * A * x + beta * y}, with A of shape m x n, x of length n and y of length m. */
    @MathFunction(family = "Blas", since = "0.1.0", complexity = "O(m n) time, O(log n) memory",
            accuracy = "each element: relative error <= (log2(n/128) + 130) eps * sum |a x|, from the dot-product order")
    public static void gemv(double alpha, Mat a, Vec x, double beta, MutableVec y) {
        if (a.cols() != x.length() || a.rows() != y.length()) {
            throw new IllegalArgumentException("gemv shapes: A is " + a.rows() + " x " + a.cols() + ", x has " + x.length() + ", y has " + y.length());
        }
        for (int i = 0; i < a.rows(); i++) {
            double s = alpha * Reduce.dot(a.row(i), x);
            y.set(i, beta == 0.0 ? s : s + beta * y.get(i));
        }
    }

    /** {@code A := A + alpha * x * y^T} (rank-one update), A of shape m x n, x of length m, y of length n. */
    @MathFunction(family = "Blas", since = "0.1.0", complexity = "O(m n) time, O(1) memory", accuracy = "each element is rounded twice (product, sum)")
    public static void ger(double alpha, Vec x, Vec y, MutableMat a) {
        if (a.rows() != x.length() || a.cols() != y.length()) {
            throw new IllegalArgumentException("ger shapes: A is " + a.rows() + " x " + a.cols() + ", x has " + x.length() + ", y has " + y.length());
        }
        for (int i = 0; i < a.rows(); i++) {
            double ax = alpha * x.get(i);
            for (int j = 0; j < a.cols(); j++) {
                a.set(i, j, a.get(i, j) + ax * y.get(j));
            }
        }
    }

    /**
     * {@code C := alpha * A * B + beta * C}, with A of shape m x k, B of shape k x n and C of shape m x n. Computed in 32 x 32 tiles of C over
     * blocks of 128 along k, with the tiles packed into small heap arrays (about 40 KiB of heap in all, whatever the matrix sizes and view kinds).
     * The result is {@code alpha * S + beta * c} where S is the pairwise sum of the products; {@code alpha * S} is rounded once.
     */
    @MathFunction(family = "Blas", since = "0.1.0", complexity = "O(m n k) time, O(1) memory (a tile and a stack of log2(k/128) tiles)",
            accuracy = "each cell: relative error <= (log2(k/128) + 130) eps * sum |a b|; bit-identical to the dot product of its row and column")
    public static void gemm(double alpha, Mat a, Mat b, double beta, MutableMat c) {
        int m = a.rows();
        int k = a.cols();
        int n = b.cols();
        if (b.rows() != k || c.rows() != m || c.cols() != n) {
            throw new IllegalArgumentException("gemm shapes: A is " + m + " x " + k + ", B is " + b.rows() + " x " + n + ", C is " + c.rows() + " x " + c.cols());
        }
        double[] ap = new double[TILE * PairwiseSum.BLOCK];
        double[] bp = new double[PairwiseSum.BLOCK * TILE];
        double[] part = new double[TILE * TILE];
        for (int i0 = 0; i0 < m; i0 += TILE) {
            int ti = Math.min(TILE, m - i0);
            for (int j0 = 0; j0 < n; j0 += TILE) {
                int tj = Math.min(TILE, n - j0);
                PairwiseSum acc = new PairwiseSum(ti * tj);
                for (int k0 = 0; k0 < k; k0 += PairwiseSum.BLOCK) {
                    int kb = Math.min(PairwiseSum.BLOCK, k - k0);
                    for (int i = 0; i < ti; i++) {
                        for (int p = 0; p < kb; p++) {
                            ap[i * kb + p] = a.get(i0 + i, k0 + p);
                        }
                    }
                    for (int p = 0; p < kb; p++) {
                        for (int j = 0; j < tj; j++) {
                            bp[p * tj + j] = b.get(k0 + p, j0 + j);
                        }
                    }
                    java.util.Arrays.fill(part, 0, ti * tj, 0.0);
                    for (int i = 0; i < ti; i++) {
                        int base = i * tj;
                        for (int p = 0; p < kb; p++) {
                            double aip = ap[i * kb + p];
                            int bb = p * tj;
                            for (int j = 0; j < tj; j++) {
                                part[base + j] += aip * bp[bb + j];
                            }
                        }
                    }
                    acc.addBlock(part);
                }
                acc.finish(part);
                for (int i = 0; i < ti; i++) {
                    for (int j = 0; j < tj; j++) {
                        double s = alpha * part[i * tj + j];
                        c.set(i0 + i, j0 + j, beta == 0.0 ? s : s + beta * c.get(i0 + i, j0 + j));
                    }
                }
            }
        }
    }
}
