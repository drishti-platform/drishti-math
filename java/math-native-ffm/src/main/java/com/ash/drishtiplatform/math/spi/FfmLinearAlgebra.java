/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import com.ash.drishtiplatform.math.core.DirectView;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import java.lang.foreign.MemorySegment;

/**
 * PREVIEW: the native {@link LinearAlgebra} over the foreign-function binding ({@link FfmKernels}), call for call the JavaCPP provider's
 * {@code OpenBlasLinearAlgebra} (the same shapes, messages, LAPACK statuses and copies), so the two answer with the same library on the same
 * arguments. Operands that live in direct buffers of native byte order ({@link DirectView}, mapped files included) are passed in place as
 * segments ({@code MemorySegment.ofBuffer}: no copy) when every operand is such and the output overlaps no input; other operands are packed into
 * column-major heap arrays, which are passed in place. The factorisations destroy their input, so they copy. Callers get it only through
 * {@link GuardedLinearAlgebra}. The duplication with the JavaCPP class ends in i13, when that provider is deleted.
 */
final class FfmLinearAlgebra implements LinearAlgebra {
    private final FfmKernels k;

    FfmLinearAlgebra(FfmKernels k) {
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
    public void gemm(double alpha, Mat a, Mat b, double beta, MutableMat c) {
        int m = a.rows();
        int k = a.cols();
        int n = b.cols();
        if (b.rows() != k || c.rows() != m || c.cols() != n) {
            throw new IllegalArgumentException("gemm shapes: A is " + m + " x " + k + ", B is " + b.rows() + " x " + n + ", C is " + c.rows() + " x " + c.cols());
        }
        if (m == 0 || n == 0) {
            return;
        }
        DirectView da = a.direct().orElse(null);
        DirectView db = b.direct().orElse(null);
        DirectView dc = c.direct().filter(v -> !v.rowMajor()).orElse(null);
        if (da != null && db != null && dc != null && !overlap(dc, da) && !overlap(dc, db)) {   // zero copy: all three live in native memory
            this.k.dgemm(da.rowMajor(), db.rowMajor(), m, n, k, alpha, seg(da), da.ld(), seg(db), db.ld(), beta, seg(dc), dc.ld());
            return;
        }
        double[] cc = beta == 0.0 ? new double[m * n] : Packing.colMajor(c);
        this.k.dgemm(false, false, m, n, k, alpha, MemorySegment.ofArray(Packing.colMajor(a)), Math.max(1, m), MemorySegment.ofArray(Packing.colMajor(b)), Math.max(1, k),
                beta, MemorySegment.ofArray(cc), m);
        Packing.store(cc, c);
    }

    @Override
    public void gemv(double alpha, Mat a, Vec x, double beta, MutableVec y) {
        if (a.cols() != x.length() || a.rows() != y.length()) {
            throw new IllegalArgumentException("gemv shapes: A is " + a.rows() + " x " + a.cols() + ", x has " + x.length() + ", y has " + y.length());
        }
        int m = a.rows();
        if (m == 0) {
            return;
        }
        DirectView da = a.direct().orElse(null);
        DirectView dx = x.direct().orElse(null);
        DirectView dy = y.direct().orElse(null);
        if (da != null && dx != null && dy != null && !overlap(dy, da) && !overlap(dy, dx)) {   // zero copy
            if (da.rowMajor()) {                   // the storage is the column-major n x m matrix A^T
                k.dgemv(true, a.cols(), m, alpha, seg(da), da.ld(), seg(dx), dx.ld(), beta, seg(dy), dy.ld());
            } else {
                k.dgemv(false, m, a.cols(), alpha, seg(da), da.ld(), seg(dx), dx.ld(), beta, seg(dy), dy.ld());
            }
            return;
        }
        double[] yy = beta == 0.0 ? new double[m] : y.asVec().toArray();
        k.dgemv(false, m, a.cols(), alpha, MemorySegment.ofArray(Packing.colMajor(a)), Math.max(1, m), MemorySegment.ofArray(x.toArray()), 1, beta, MemorySegment.ofArray(yy), 1);
        Packing.store(yy, y);
    }

    @Override
    public double dot(Vec x, Vec y) {
        if (x.length() != y.length()) {
            throw new IllegalArgumentException("the vectors differ in length: " + x.length() + " and " + y.length());
        }
        if (x.length() == 0) {
            return 0.0;
        }
        DirectView dx = x.direct().orElse(null);
        DirectView dy = y.direct().orElse(null);
        if (dx != null && dy != null) {                                                    // zero copy (a read-only pair may overlap)
            return k.ddot(x.length(), seg(dx), dx.ld(), seg(dy), dy.ld());
        }
        return k.ddot(x.length(), MemorySegment.ofArray(x.toArray()), 1, MemorySegment.ofArray(y.toArray()), 1);
    }

    @Override
    public void axpy(double alpha, Vec x, MutableVec y) {
        if (x.length() != y.length()) {
            throw new IllegalArgumentException("the vectors differ in length: " + x.length() + " and " + y.length());
        }
        if (x.length() == 0) {
            return;
        }
        DirectView dx = x.direct().orElse(null);
        DirectView dy = y.direct().orElse(null);
        if (dx != null && dy != null && !overlap(dy, dx)) {                // zero copy
            k.daxpy(x.length(), alpha, seg(dx), dx.ld(), seg(dy), dy.ld());
            return;
        }
        double[] yy = y.asVec().toArray();
        k.daxpy(x.length(), alpha, MemorySegment.ofArray(x.toArray()), 1, MemorySegment.ofArray(yy), 1);
        Packing.store(yy, y);
    }

    @Override
    public Mat cholesky(Mat a) {
        int n = square(a);
        double[] f = Packing.colMajor(a);
        int info = n == 0 ? 0 : k.dpotrf(n, f);
        if (info != 0) {
            throw new MathException("the matrix is not positive definite: the leading minor of order " + info + " is not positive");
        }
        double[] l = new double[n * n];
        for (int j = 0; j < n; j++) {
            for (int i = j; i < n; i++) {
                l[i * n + j] = f[j * n + i];
            }
        }
        return Mat.rowMajor(l, n, n);
    }

    @Override
    public LuFactors lu(Mat a) {
        int n = square(a);
        double[] f = Packing.colMajor(a);
        int[] ipiv = new int[n];
        int info = n == 0 ? 0 : k.dgetrf(n, f, ipiv);
        if (info < 0) {
            throw new IllegalStateException("LAPACK refused argument " + (-info) + " of dgetrf");
        }
        int[] perm = new int[n];
        for (int i = 0; i < n; i++) {
            perm[i] = i;
        }
        for (int i = 0; i < n; i++) {
            int p = ipiv[i] - 1;
            int t = perm[i];
            perm[i] = perm[p];
            perm[p] = t;
        }
        return new LuFactors(Packing.rowMajorOf(f, n, n), perm, info > 0);
    }

    @Override
    public QrFactors qr(Mat a) {
        int m = a.rows();
        int n = a.cols();
        int k = Math.min(m, n);
        if (k == 0) {
            return new QrFactors(Mat.rowMajor(new double[0], m, k), Mat.rowMajor(new double[0], k, n));
        }
        double[] f = Packing.colMajor(a);
        double[] tau = new double[k];
        int info = this.k.dgeqrf(m, n, f, tau);
        if (info != 0) {
            throw new IllegalStateException("LAPACK refused argument " + (-info) + " of dgeqrf");
        }
        double[] r = new double[k * n];
        for (int i = 0; i < k; i++) {
            for (int j = i; j < n; j++) {
                r[i * n + j] = f[j * m + i];
            }
        }
        double[] q = java.util.Arrays.copyOf(f, m * k);
        info = this.k.dorgqr(m, k, q, tau);
        if (info != 0) {
            throw new IllegalStateException("LAPACK refused argument " + (-info) + " of dorgqr");
        }
        return new QrFactors(Packing.rowMajorOf(q, m, k), Mat.rowMajor(r, k, n));
    }

    @Override
    public EigenFactors symmetricEigen(Mat a) {
        int n = square(a);
        double[] f = Packing.colMajor(a);
        double[] w = new double[n];
        int info = n == 0 ? 0 : k.dsyev(n, f, w);
        if (info != 0) {
            throw new MathException("the eigenvalue iteration did not converge (LAPACK info " + info + ")");
        }
        return new EigenFactors(w, Packing.rowMajorOf(f, n, n));
    }

    @Override
    public SvdFactors svd(Mat a) {
        int m = a.rows();
        int n = a.cols();
        int k = Math.min(m, n);
        if (k == 0) {
            return new SvdFactors(new double[0], Mat.rowMajor(new double[0], m, 0), Mat.rowMajor(new double[0], n, 0));
        }
        double[] f = Packing.colMajor(a);
        double[] s = new double[k];
        double[] u = new double[m * k];
        double[] vt = new double[k * n];
        int info = this.k.dgesdd(m, n, f, s, u, vt);
        if (info != 0) {
            throw new MathException("the singular value iteration did not converge (LAPACK info " + info + ")");
        }
        // VT is k x n column-major; element (j, i) is at i * k + j, which is element (i, j) of V (n x k) row-major
        return new SvdFactors(s, Packing.rowMajorOf(u, m, k), Mat.rowMajor(vt, n, k));
    }

    private static int square(Mat a) {
        if (a.cols() != a.rows()) {
            throw new IllegalArgumentException("the matrix must be square, it is " + a.rows() + " x " + a.cols());
        }
        return a.rows();
    }

    /** The view's storage from its first element on, in place (a direct buffer: native or mapped memory). */
    private static MemorySegment seg(DirectView v) {
        return MemorySegment.ofBuffer(v.buffer());
    }

    /** Whether two direct views touch the same memory (BLAS undefined; the caller then takes the copying path, which tolerates it). */
    static boolean overlap(DirectView a, DirectView b) {
        long x = seg(a).address();
        long y = seg(b).address();
        return x < y + b.extent() * 8 && y < x + a.extent() * 8;
    }
}
