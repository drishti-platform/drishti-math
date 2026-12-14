/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import java.io.IOException;
import java.io.InputStream;
import java.nio.DoubleBuffer;
import java.util.Properties;
import com.ash.drishtiplatform.math.core.DirectView;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.openblas.global.openblas;

/**
 * The raw OpenBLAS and LAPACKE calls on column-major heap arrays: the <b>only</b> class of drishti-math that names {@code org.bytedeco} (the import
 * rules guard it). Nothing here checks anything; {@link GuardedLinearAlgebra} does, before and after every call. The library is the host's: JavaCPP
 * unpacks it into the folder named by {@code org.bytedeco.javacpp.cachedir}, and OpenBLAS then runs one thread per call (the host's pools own
 * parallelism).
 */
final class OpenBlasKernels {
    private OpenBlasKernels() {
    }

    /** Loads the bundled library and returns the file JavaCPP loaded. Throws what the loader throws (the caller serves Java). */
    static String load() {
        String lib = Loader.load(openblas.class);
        openblas.blas_set_num_threads(1);
        return lib;
    }

    /** OpenBLAS's threads per call as it reports them (1 once loaded). */
    static int threads() {
        return openblas.blas_get_num_threads();
    }

    /** {@code 0.3.26} from the preset's own version ({@code 0.3.26-1.5.10}), or null. */
    static String version() {
        try (InputStream in = openblas.class.getResourceAsStream("/META-INF/maven/org.bytedeco/openblas/pom.properties")) {
            if (in == null) {
                return null;
            }
            Properties p = new Properties();
            p.load(in);
            String v = p.getProperty("version");
            return v == null ? null : v.replaceFirst("-\\d+\\.\\d+\\.\\d+$", "");
        } catch (IOException e) {
            return null;
        }
    }

    static void dgemm(int m, int n, int k, double alpha, double[] a, int lda, double[] b, int ldb, double beta, double[] c, int ldc) {
        openblas.cblas_dgemm(openblas.CblasColMajor, openblas.CblasNoTrans, openblas.CblasNoTrans, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

    /** {@code C = alpha op(A) op(B) + beta C} on direct buffers, no copy: {@code op} is a transpose where the view is row-major; C is column-major. */
    static void dgemm(int m, int n, int k, double alpha, DirectView a, DirectView b, double beta, DirectView c) {
        openblas.cblas_dgemm(openblas.CblasColMajor, a.rowMajor() ? openblas.CblasTrans : openblas.CblasNoTrans,
                b.rowMajor() ? openblas.CblasTrans : openblas.CblasNoTrans, m, n, k, alpha, a.buffer(), a.ld(), b.buffer(), b.ld(), beta, c.buffer(), c.ld());
    }

    /** {@code y = alpha A x + beta y} on direct buffers, no copy ({@code a} is {@code m x n}). */
    static void dgemv(int m, int n, double alpha, DirectView a, DirectView x, double beta, DirectView y) {
        if (a.rowMajor()) {                       // the storage is the column-major n x m matrix A^T
            openblas.cblas_dgemv(openblas.CblasColMajor, openblas.CblasTrans, n, m, alpha, a.buffer(), a.ld(), x.buffer(), x.ld(), beta, y.buffer(), y.ld());
        } else {
            openblas.cblas_dgemv(openblas.CblasColMajor, openblas.CblasNoTrans, m, n, alpha, a.buffer(), a.ld(), x.buffer(), x.ld(), beta, y.buffer(), y.ld());
        }
    }

    static double ddot(int n, DirectView x, DirectView y) {
        return openblas.cblas_ddot(n, x.buffer(), x.ld(), y.buffer(), y.ld());
    }

    static void daxpy(int n, double alpha, DirectView x, DirectView y) {
        openblas.cblas_daxpy(n, alpha, x.buffer(), x.ld(), y.buffer(), y.ld());
    }

    /** Whether two direct views touch the same memory (BLAS undefined; the caller then takes the copying path, which tolerates it). */
    static boolean overlap(DirectView a, DirectView b) {
        long x = start(a);
        long y = start(b);
        return x < y + b.extent() * 8 && y < x + a.extent() * 8;
    }

    /** The address of the first element of a view: the buffer's base plus its position. */
    static long start(DirectView v) {
        DoubleBuffer whole = v.buffer().duplicate();
        whole.position(0);
        return new DoublePointer(whole).address() + v.buffer().position() * 8L;
    }

    /**
     * What identifies the bundled library without loading it: the SHA-256 of the library file inside the jar, else the jar's name, size and time, else
     * {@code ?}. A host records a verdict about the library under it (a change of the file is a new key).
     */
    static String libraryHash() {
        String platform = Loader.getPlatform();
        for (String name : new String[] {"libopenblas.so.0", "libopenblas.dll", "openblas.dll", "libopenblas.dylib"}) {
            try (InputStream in = openblas.class.getClassLoader().getResourceAsStream("org/bytedeco/openblas/" + platform + "/" + name)) {
                if (in != null) {
                    java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
                    byte[] buf = new byte[1 << 16];
                    for (int n = in.read(buf); n >= 0; n = in.read(buf)) {
                        md.update(buf, 0, n);
                    }
                    return java.util.HexFormat.of().formatHex(md.digest());
                }
            } catch (IOException | java.security.NoSuchAlgorithmException | RuntimeException e) {
                break;
            }
        }
        try {
            var src = openblas.class.getProtectionDomain().getCodeSource();
            if (src != null && "file".equals(src.getLocation().getProtocol())) {
                java.nio.file.Path p = java.nio.file.Path.of(src.getLocation().toURI());
                return p.getFileName() + ":" + java.nio.file.Files.size(p) + ":" + java.nio.file.Files.getLastModifiedTime(p).toMillis();
            }
            return String.valueOf(src == null ? "" : src.getLocation());
        } catch (IOException | java.net.URISyntaxException | RuntimeException e) {
            return "?";
        }
    }

    /** {@code dgemm} with the transpose flags (the array seam's call). */
    static void dgemmT(boolean ta, boolean tb, int m, int n, int k, double alpha, double[] a, int lda, double[] b, int ldb, double beta, double[] c, int ldc) {
        openblas.cblas_dgemm(openblas.CblasColMajor, ta ? openblas.CblasTrans : openblas.CblasNoTrans, tb ? openblas.CblasTrans : openblas.CblasNoTrans, m, n, k,
                alpha, a, lda, b, ldb, beta, c, ldc);
    }

    /** {@code dgemv} with the transpose flag (the array seam's call). */
    static void dgemvT(boolean trans, int m, int n, double alpha, double[] a, int lda, double[] x, double beta, double[] y) {
        openblas.cblas_dgemv(openblas.CblasColMajor, trans ? openblas.CblasTrans : openblas.CblasNoTrans, m, n, alpha, a, lda, x, 1, beta, y, 1);
    }

    static void dgemv(int m, int n, double alpha, double[] a, int lda, double[] x, double beta, double[] y) {
        openblas.cblas_dgemv(openblas.CblasColMajor, openblas.CblasNoTrans, m, n, alpha, a, lda, x, 1, beta, y, 1);
    }

    static double ddot(int n, double[] x, double[] y) {
        return openblas.cblas_ddot(n, x, 1, y, 1);
    }

    static void daxpy(int n, double alpha, double[] x, double[] y) {
        openblas.cblas_daxpy(n, alpha, x, 1, y, 1);
    }

    /** In place lower Cholesky; LAPACK's info (0 = ok, i > 0 = leading minor i not positive). */
    static int dpotrf(int n, double[] a) {
        return openblas.LAPACKE_dpotrf(openblas.LAPACK_COL_MAJOR, (byte) 'L', n, a, Math.max(1, n));
    }

    static int dgetrf(int n, double[] a, int[] ipiv) {
        return openblas.LAPACKE_dgetrf(openblas.LAPACK_COL_MAJOR, n, n, a, Math.max(1, n), ipiv);
    }

    static int dgeqrf(int m, int n, double[] a, double[] tau) {
        return openblas.LAPACKE_dgeqrf(openblas.LAPACK_COL_MAJOR, m, n, a, Math.max(1, m), tau);
    }

    /** Forms the first {@code k} columns of Q from the reflectors in the {@code m x k} array. */
    static int dorgqr(int m, int k, double[] a, double[] tau) {
        return openblas.LAPACKE_dorgqr(openblas.LAPACK_COL_MAJOR, m, k, k, a, Math.max(1, m), tau);
    }

    static int dsyev(int n, double[] a, double[] w) {
        return openblas.LAPACKE_dsyev(openblas.LAPACK_COL_MAJOR, (byte) 'V', (byte) 'L', n, a, Math.max(1, n), w);
    }

    /** Thin SVD by divide and conquer: U is {@code m x k}, VT is {@code k x n}, {@code k = min(m, n)}. */
    static int dgesdd(int m, int n, double[] a, double[] s, double[] u, double[] vt) {
        int k = Math.min(m, n);
        return openblas.LAPACKE_dgesdd(openblas.LAPACK_COL_MAJOR, (byte) 'S', m, n, a, Math.max(1, m), s, u, Math.max(1, m), vt, Math.max(1, k));
    }
}
