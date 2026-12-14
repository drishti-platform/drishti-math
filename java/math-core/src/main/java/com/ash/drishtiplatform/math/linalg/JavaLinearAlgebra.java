/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.spi.EigenFactors;
import com.ash.drishtiplatform.math.spi.LinearAlgebra;
import com.ash.drishtiplatform.math.spi.LuFactors;
import com.ash.drishtiplatform.math.spi.QrFactors;
import com.ash.drishtiplatform.math.spi.SvdFactors;

/**
 * The pure-Java {@link LinearAlgebra}: the {@link Blas} kernels and the {@link Decompose} factorisations behind the provider interface. It is
 * the reference every native implementation is compared with, and the fallback of every guard. Registered as a service so that
 * {@code DrishtiMath} finds it without {@code spi} depending on this package.
 */
public final class JavaLinearAlgebra implements LinearAlgebra {
    /** Makes the Java kernels (for the service loader). */
    public JavaLinearAlgebra() {
    }

    @Override
    public String name() {
        return "java";
    }

    @Override
    public boolean isNative() {
        return false;
    }

    @Override
    public void gemm(double alpha, Mat a, Mat b, double beta, MutableMat c) {
        Blas.gemm(alpha, a, b, beta, c);
    }

    @Override
    public void gemv(double alpha, Mat a, Vec x, double beta, MutableVec y) {
        Blas.gemv(alpha, a, x, beta, y);
    }

    @Override
    public double dot(Vec x, Vec y) {
        return Reduce.dot(x, y);
    }

    @Override
    public void axpy(double alpha, Vec x, MutableVec y) {
        Blas.axpy(alpha, x, y);
    }

    @Override
    public Mat cholesky(Mat a) {
        return Decompose.cholesky(a).l();
    }

    @Override
    public LuFactors lu(Mat a) {
        Lu f = Decompose.lu(a);
        return new LuFactors(f.packed(), f.permutation(), f.isSingular());
    }

    @Override
    public QrFactors qr(Mat a) {
        Qr f = Decompose.qr(a);
        return new QrFactors(f.q(), f.r());
    }

    @Override
    public EigenFactors symmetricEigen(Mat a) {
        SymmetricEigen f = Decompose.symmetricEigen(a);
        return new EigenFactors(f.values(), f.vectors());
    }

    @Override
    public SvdFactors svd(Mat a) {
        Svd f = Decompose.svd(a);
        return new SvdFactors(f.values(), f.u(), f.v());
    }
}
