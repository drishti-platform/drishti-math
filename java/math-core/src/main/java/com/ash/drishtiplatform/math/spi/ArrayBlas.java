/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

/**
 * Dense linear algebra on plain {@code double[]}: the four BLAS routines (general matrix product, matrix-vector product, dot product, scaled
 * add) that a host's hot paths call on arrays it already holds. This is the seam the first consumers of drishti-math use (the risk kernel and the
 * framework's compute module); it is not the view seam ({@link LinearAlgebra}), whose Java path sums pairwise. The Java implementation here,
 * {@link JavaArrayBlas}, keeps the reference BLAS loop orders, so the figures of a measure that moved here are the bits it had before.
 *
 * <p><b>Layout: column-major</b>, as in Fortran BLAS. A matrix {@code m x n} with leading dimension {@code ld >= m} holds element
 * {@code (i, j)} at {@code a[off + i + j * ld]}. A row-major {@code r x c} array is therefore the column-major {@code c x r} matrix
 * (its transpose) with {@code ld = c}. Vectors have unit stride.
 *
 * <p>Every routine is safe to call from many threads at once; none keeps state between calls. Get the instance that follows the mode and the
 * state of the native provider from {@link DrishtiMath#arrayBlas()}.
 */
public interface ArrayBlas {

    /** What answers: {@code java} or {@code openblas}. */
    String name();

    /** True when the routines run in a native library. */
    boolean isNative();

    /**
     * {@code C = alpha * op(A) * op(B) + beta * C}, {@code op(X)} = X or its transpose; {@code C} is {@code m x n}, {@code op(A)}
     * {@code m x k}, {@code op(B)} {@code k x n}. {@code beta == 0} ignores what {@code C} held (no NaN carried over).
     */
    void dgemm(boolean transA, boolean transB, int m, int n, int k, double alpha, double[] a, int aOff, int lda, double[] b, int bOff, int ldb,
            double beta, double[] c, int cOff, int ldc);

    /**
     * {@code y = alpha * op(A) * x + beta * y}; {@code A} is {@code m x n}, so {@code x} has {@code n} values and {@code y} {@code m}
     * ({@code trans}: the other way round). {@code beta == 0} ignores what {@code y} held.
     */
    void dgemv(boolean trans, int m, int n, double alpha, double[] a, int aOff, int lda, double[] x, int xOff, double beta, double[] y, int yOff);

    /** {@code sum x[i] * y[i]} over {@code n} values, in index order. */
    double ddot(int n, double[] x, int xOff, double[] y, int yOff);

    /** {@code y += alpha * x} over {@code n} values. */
    void daxpy(int n, double alpha, double[] x, int xOff, double[] y, int yOff);
}
