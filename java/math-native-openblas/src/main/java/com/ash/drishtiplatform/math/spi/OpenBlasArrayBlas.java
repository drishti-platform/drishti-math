/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

/**
 * The native {@link ArrayBlas}: OpenBLAS, one thread per call, through {@link OpenBlasKernels} (the only class that names {@code org.bytedeco}).
 * It is only ever called through {@link GuardedArrayBlas}. JavaCPP passes {@code double[]} without offsets, so an operand at an offset other than 0
 * is copied (and the result copied back); the callers of the first consumers pass 0.
 */
final class OpenBlasArrayBlas implements ArrayBlas {

    @Override
    public String name() {
        return "openblas";
    }

    @Override
    public boolean isNative() {
        return true;
    }

    @Override
    public void dgemm(boolean transA, boolean transB, int m, int n, int k, double alpha, double[] a, int aOff, int lda, double[] b, int bOff, int ldb,
            double beta, double[] c, int cOff, int ldc) {
        if (m == 0 || n == 0) {
            return;
        }
        int ka = transA ? m : k;                                            // columns of A as stored
        int kb = transB ? k : n;
        double[] aa = at(a, aOff, lda, ka);
        double[] bb = at(b, bOff, ldb, kb);
        double[] cc = at(c, cOff, ldc, n);
        OpenBlasKernels.dgemmT(transA, transB, m, n, k, alpha, aa, Math.max(1, lda), bb, Math.max(1, ldb), beta, cc, Math.max(1, ldc));
        back(cc, c, cOff);
    }

    @Override
    public void dgemv(boolean trans, int m, int n, double alpha, double[] a, int aOff, int lda, double[] x, int xOff, double beta, double[] y, int yOff) {
        if (m == 0 || n == 0) {
            return;
        }
        double[] aa = at(a, aOff, lda, n);
        double[] xx = at(x, xOff, trans ? m : n, 1);
        double[] yy = at(y, yOff, trans ? n : m, 1);
        OpenBlasKernels.dgemvT(trans, m, n, alpha, aa, Math.max(1, lda), xx, beta, yy);
        back(yy, y, yOff);
    }

    @Override
    public double ddot(int n, double[] x, int xOff, double[] y, int yOff) {
        return n <= 0 ? 0 : OpenBlasKernels.ddot(n, at(x, xOff, n, 1), at(y, yOff, n, 1));
    }

    @Override
    public void daxpy(int n, double alpha, double[] x, int xOff, double[] y, int yOff) {
        if (n <= 0) {
            return;
        }
        double[] yy = at(y, yOff, n, 1);
        OpenBlasKernels.daxpy(n, alpha, at(x, xOff, n, 1), yy);
        back(yy, y, yOff);
    }

    /** {@code v} itself at offset 0, else a copy of the {@code cols x ld} values from {@code off}. */
    private static double[] at(double[] v, int off, int ld, int cols) {
        if (off == 0) {
            return v;
        }
        return java.util.Arrays.copyOfRange(v, off, Math.min(v.length, off + Math.max(1, ld) * cols));
    }

    private static void back(double[] copy, double[] v, int off) {
        if (copy != v) {
            System.arraycopy(copy, 0, v, off, copy.length);
        }
    }
}
