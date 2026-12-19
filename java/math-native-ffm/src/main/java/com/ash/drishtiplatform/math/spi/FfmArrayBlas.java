/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import java.lang.foreign.MemorySegment;

/**
 * PREVIEW: the {@link ArrayBlas} over the foreign-function binding ({@link FfmKernels}). Heap arrays are passed in place, an offset as a slice of
 * the array's segment: <b>no copy</b> at any offset (the JavaCPP provider copies an operand at an offset other than 0). Only ever called through
 * {@link GuardedArrayBlas}, which checks every dimension, leading dimension, offset and length before the call.
 */
final class FfmArrayBlas implements ArrayBlas {
    private final FfmKernels k;

    FfmArrayBlas(FfmKernels k) {
        this.k = k;
    }

    @Override
    public String name() {
        return FfmOpenBlasProvider.NAME;
    }

    @Override
    public boolean isNative() {
        return true;
    }

    @Override
    public void dgemm(boolean transA, boolean transB, int m, int n, int k0, double alpha, double[] a, int aOff, int lda, double[] b, int bOff, int ldb,
            double beta, double[] c, int cOff, int ldc) {
        if (m == 0 || n == 0) {
            return;
        }
        k.dgemm(transA, transB, m, n, k0, alpha, at(a, aOff), Math.max(1, lda), at(b, bOff), Math.max(1, ldb), beta, at(c, cOff), Math.max(1, ldc));
    }

    @Override
    public void dgemv(boolean trans, int m, int n, double alpha, double[] a, int aOff, int lda, double[] x, int xOff, double beta, double[] y, int yOff) {
        if (m == 0 || n == 0) {
            return;
        }
        k.dgemv(trans, m, n, alpha, at(a, aOff), Math.max(1, lda), at(x, xOff), 1, beta, at(y, yOff), 1);
    }

    @Override
    public double ddot(int n, double[] x, int xOff, double[] y, int yOff) {
        return n <= 0 ? 0 : k.ddot(n, at(x, xOff), 1, at(y, yOff), 1);
    }

    @Override
    public void daxpy(int n, double alpha, double[] x, int xOff, double[] y, int yOff) {
        if (n > 0) {
            k.daxpy(n, alpha, at(x, xOff), 1, at(y, yOff), 1);
        }
    }

    /** The array from {@code off} on, in place. */
    private static MemorySegment at(double[] v, int off) {
        MemorySegment s = MemorySegment.ofArray(v);
        return off == 0 ? s : s.asSlice(8L * off);
    }
}
