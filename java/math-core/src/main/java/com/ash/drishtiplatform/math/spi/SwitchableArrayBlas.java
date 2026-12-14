/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import java.util.function.Supplier;

/**
 * The {@link ArrayBlas} that callers hold: every call goes to what {@code DrishtiMath} currently selects, so a live switch between Java and native
 * takes effect for callers that cached the reference.
 */
final class SwitchableArrayBlas implements ArrayBlas {
    private final Supplier<ArrayBlas> current;

    SwitchableArrayBlas(Supplier<ArrayBlas> current) {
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
    public void dgemm(boolean transA, boolean transB, int m, int n, int k, double alpha, double[] a, int aOff, int lda, double[] b, int bOff, int ldb,
            double beta, double[] c, int cOff, int ldc) {
        current.get().dgemm(transA, transB, m, n, k, alpha, a, aOff, lda, b, bOff, ldb, beta, c, cOff, ldc);
    }

    @Override
    public void dgemv(boolean trans, int m, int n, double alpha, double[] a, int aOff, int lda, double[] x, int xOff, double beta, double[] y, int yOff) {
        current.get().dgemv(trans, m, n, alpha, a, aOff, lda, x, xOff, beta, y, yOff);
    }

    @Override
    public double ddot(int n, double[] x, int xOff, double[] y, int yOff) {
        return current.get().ddot(n, x, xOff, y, yOff);
    }

    @Override
    public void daxpy(int n, double alpha, double[] x, int xOff, double[] y, int yOff) {
        current.get().daxpy(n, alpha, x, xOff, y, yOff);
    }
}
