/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;

/**
 * The linear-algebra kernels a provider supplies: the BLAS products and the LAPACK factorisations, on views. The pure-Java implementation is
 * always present; a native one (OpenBLAS in {@code math-native-openblas}) answers the same calls behind its guards. Native results agree with the
 * Java ones to a relative 1e-12 (products) or to the backward errors stated per factorisation; signs of eigenvectors, singular vectors and of
 * the columns of Q may differ between providers, the products they form do not.
 *
 * <p>Conventions: factors come back as row-major views. Only the lower triangle of a symmetric input is read. Input that holds a NaN or an
 * infinity is refused in words ({@code MathException}) by every factorisation, whichever provider serves. Output views must not overlap the inputs.
 */
public interface LinearAlgebra {
    /** The implementation's name: {@code java} or {@code openblas}. */
    String name();

    /** True while a native library serves the calls (false for Java, and for a native provider that fell back). */
    boolean isNative();

    /** {@code C := alpha * A * B + beta * C}; with {@code beta == 0} the output is not read. */
    void gemm(double alpha, Mat a, Mat b, double beta, MutableMat c);

    /** {@code y := alpha * A * x + beta * y}; with {@code beta == 0} the output is not read. */
    void gemv(double alpha, Mat a, Vec x, double beta, MutableVec y);

    /** The dot product of two vectors of equal length. */
    double dot(Vec x, Vec y);

    /** {@code y := alpha * x + y}. */
    void axpy(double alpha, Vec x, MutableVec y);

    /** The lower Cholesky factor {@code L} of a symmetric positive definite matrix, {@code A = L L^T}; fails in words when A is not positive definite. */
    Mat cholesky(Mat a);

    /** The LU factorisation with partial pivoting of a square matrix, {@code P A = L U}. */
    LuFactors lu(Mat a);

    /** The thin QR factorisation {@code A = Q R}: Q is {@code m x k}, R is {@code k x n}, {@code k = min(m, n)}. */
    QrFactors qr(Mat a);

    /** The eigenvalues (ascending) and orthonormal eigenvectors (columns) of a symmetric matrix. */
    EigenFactors symmetricEigen(Mat a);

    /** The thin singular value decomposition {@code A = U diag(s) V^T}: {@code s} descending, U is {@code m x k}, V is {@code n x k}. */
    SvdFactors svd(Mat a);
}
