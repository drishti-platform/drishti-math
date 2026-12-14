/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import java.util.function.Supplier;

/**
 * The {@link LinearAlgebra} that callers hold: every call goes to what {@code DrishtiMath} currently selects, so a live switch between Java
 * and native takes effect for callers that cached the reference.
 */
final class SwitchableLinearAlgebra implements LinearAlgebra {
    private final Supplier<LinearAlgebra> current;

    SwitchableLinearAlgebra(Supplier<LinearAlgebra> current) {
        this.current = current;
    }

    @Override
    public String name() {
        return current.get().name();
    }

    @Override
    public boolean isNative() {
        return current.get().isNative();
    }

    @Override
    public void gemm(double alpha, Mat a, Mat b, double beta, MutableMat c) {
        current.get().gemm(alpha, a, b, beta, c);
    }

    @Override
    public void gemv(double alpha, Mat a, Vec x, double beta, MutableVec y) {
        current.get().gemv(alpha, a, x, beta, y);
    }

    @Override
    public double dot(Vec x, Vec y) {
        return current.get().dot(x, y);
    }

    @Override
    public void axpy(double alpha, Vec x, MutableVec y) {
        current.get().axpy(alpha, x, y);
    }

    @Override
    public Mat cholesky(Mat a) {
        return current.get().cholesky(a);
    }

    @Override
    public LuFactors lu(Mat a) {
        return current.get().lu(a);
    }

    @Override
    public QrFactors qr(Mat a) {
        return current.get().qr(a);
    }

    @Override
    public EigenFactors symmetricEigen(Mat a) {
        return current.get().symmetricEigen(a);
    }

    @Override
    public SvdFactors svd(Mat a) {
        return current.get().svd(a);
    }
}
