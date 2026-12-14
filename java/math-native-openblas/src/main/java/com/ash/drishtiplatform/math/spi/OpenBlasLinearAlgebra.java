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

/**
 * The native {@link LinearAlgebra}: OpenBLAS and LAPACKE through {@link OpenBlasKernels}. It does no checking of its own beyond the shapes (the same
 * messages as the Java kernels) and LAPACK's own status; callers get it only through {@link GuardedLinearAlgebra}. Operands are copied into
 * column-major heap arrays and the results copied back (JavaCPP passes arrays without strides); the cost is O(size) against O(size^1.5) or more
 * for the call, so it pays from a few dozen rows. <b>Except</b> that the products and vector kernels ({@code gemm}, {@code gemv}, {@code dot},
 * {@code axpy}) read operands that live in direct buffers of native byte order in place ({@link DirectView}: no copy, the layout passed as
 * BLAS flags and leading dimensions), when every operand is such and the output overlaps no input; any other mix takes the copying path. The
 * factorisations destroy their input, so they copy as before.
 */
final class OpenBlasLinearAlgebra implements LinearAlgebra {
    @Override
    public String name() {
        return "openblas";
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
        if (da != null && db != null && dc != null && !OpenBlasKernels.overlap(dc, da) && !OpenBlasKernels.overlap(dc, db)) {   // zero copy: all three live in native memory
            OpenBlasKernels.dgemm(m, n, k, alpha, da, db, beta, dc);
            return;
        }
        double[] cc = beta == 0.0 ? new double[m * n] : Packing.colMajor(c);
        OpenBlasKernels.dgemm(m, n, k, alpha, Packing.colMajor(a), Math.max(1, m), Packing.colMajor(b), Math.max(1, k), beta, cc, m);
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
        if (da != null && dx != null && dy != null && !OpenBlasKernels.overlap(dy, da) && !OpenBlasKernels.overlap(dy, dx)) {   // zero copy
            OpenBlasKernels.dgemv(m, a.cols(), alpha, da, dx, beta, dy);
            return;
        }
        double[] yy = beta == 0.0 ? new double[m] : y.asVec().toArray();
        OpenBlasKernels.dgemv(m, a.cols(), alpha, Packing.colMajor(a), m, x.toArray(), beta, yy);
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
            return OpenBlasKernels.ddot(x.length(), dx, dy);
        }
        return OpenBlasKernels.ddot(x.length(), x.toArray(), y.toArray());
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
        if (dx != null && dy != null && !OpenBlasKernels.overlap(dy, dx)) {                // zero copy
            OpenBlasKernels.daxpy(x.length(), alpha, dx, dy);
            return;
        }
        double[] yy = y.asVec().toArray();
        OpenBlasKernels.daxpy(x.length(), alpha, x.toArray(), yy);
        Packing.store(yy, y);
    }

    @Override
    public Mat cholesky(Mat a) {
        int n = square(a);
        double[] f = Packing.colMajor(a);
        int info = n == 0 ? 0 : OpenBlasKernels.dpotrf(n, f);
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
        int info = n == 0 ? 0 : OpenBlasKernels.dgetrf(n, f, ipiv);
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
        int info = OpenBlasKernels.dgeqrf(m, n, f, tau);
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
        info = OpenBlasKernels.dorgqr(m, k, q, tau);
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
        int info = n == 0 ? 0 : OpenBlasKernels.dsyev(n, f, w);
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
        int info = OpenBlasKernels.dgesdd(m, n, f, s, u, vt);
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
}
