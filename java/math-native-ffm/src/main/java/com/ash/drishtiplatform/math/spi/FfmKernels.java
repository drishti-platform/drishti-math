/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import java.io.InputStream;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * PREVIEW: the raw OpenBLAS and LAPACKE calls over the Java foreign-function API, with the downcall handles written by hand for the twelve
 * functions the JavaCPP provider uses (no generated binding, no JNI library). Nothing here checks anything: {@link GuardedLinearAlgebra} and
 * {@link GuardedArrayBlas} do, before and after every call.
 *
 * <p><b>The library file.</b> The same {@code libopenblas} the bundled {@code org.bytedeco:openblas} platform jar carries (the jar is only the
 * carrier): its files are copied out of the jar into {@code <cachedir>/drishti-math-ffm/<first 16 hex digits of the SHA-256 of the library>/}
 * ({@code cachedir} = the host's {@code org.bytedeco.javacpp.cachedir}, the folder it already names for the JavaCPP provider) and opened with
 * {@link SymbolLookup#libraryLookup(Path, Arena)}. Linux: {@code libopenblas.so.0} and the three runtime libraries beside it (its run path is
 * {@code $ORIGIN}); Windows: {@code libopenblas.dll}. No new binary, no executable.
 *
 * <p><b>Memory.</b> Every handle is linked with {@link Linker.Option#critical(boolean) critical(true)}: heap arrays are passed in place
 * ({@code MemorySegment.ofArray}, an offset is a slice, no copy) and native or mapped segments as they are. A critical call holds the garbage
 * collector for its duration, which is what the JNI path does when it pins an array; OpenBLAS runs one thread per call here.
 */
final class FfmKernels {
    /** CBLAS and LAPACKE constants (cblas.h, lapacke.h). */
    static final int COL_MAJOR = 102;
    static final int NO_TRANS = 111;
    static final int TRANS = 112;

    private static final ValueLayout.OfInt I = ValueLayout.JAVA_INT;
    private static final ValueLayout.OfDouble D = ValueLayout.JAVA_DOUBLE;
    private static final ValueLayout.OfByte C = ValueLayout.JAVA_BYTE;
    private static final ValueLayout P = ValueLayout.ADDRESS;

    /** The library files per platform, the BLAS library first. */
    static List<String> files(String platform) {
        return switch (platform) {
            case "linux-x86_64" -> List.of("libopenblas.so.0", "libgfortran.so.5", "libquadmath.so.0", "libgcc_s.so.1");
            case "windows-x86_64" -> List.of("libopenblas.dll");
            default -> List.of();
        };
    }

    private final Path library;
    private final String config;
    private final MethodHandle dgemm;
    private final MethodHandle dgemv;
    private final MethodHandle ddot;
    private final MethodHandle daxpy;
    private final MethodHandle dpotrf;
    private final MethodHandle dgetrf;
    private final MethodHandle dgeqrf;
    private final MethodHandle dorgqr;
    private final MethodHandle dsyev;
    private final MethodHandle dgesdd;
    private final MethodHandle getThreads;

    private FfmKernels(Path library, SymbolLookup lib) throws Throwable {
        this.library = library;
        Linker l = Linker.nativeLinker();
        Linker.Option crit = Linker.Option.critical(true);
        dgemm = l.downcallHandle(find(lib, "cblas_dgemm"), FunctionDescriptor.ofVoid(I, I, I, I, I, I, D, P, I, P, I, D, P, I), crit);
        dgemv = l.downcallHandle(find(lib, "cblas_dgemv"), FunctionDescriptor.ofVoid(I, I, I, I, D, P, I, P, I, D, P, I), crit);
        ddot = l.downcallHandle(find(lib, "cblas_ddot"), FunctionDescriptor.of(D, I, P, I, P, I), crit);
        daxpy = l.downcallHandle(find(lib, "cblas_daxpy"), FunctionDescriptor.ofVoid(I, D, P, I, P, I), crit);
        dpotrf = l.downcallHandle(find(lib, "LAPACKE_dpotrf"), FunctionDescriptor.of(I, I, C, I, P, I), crit);
        dgetrf = l.downcallHandle(find(lib, "LAPACKE_dgetrf"), FunctionDescriptor.of(I, I, I, I, P, I, P), crit);
        dgeqrf = l.downcallHandle(find(lib, "LAPACKE_dgeqrf"), FunctionDescriptor.of(I, I, I, I, P, I, P), crit);
        dorgqr = l.downcallHandle(find(lib, "LAPACKE_dorgqr"), FunctionDescriptor.of(I, I, I, I, I, P, I, P), crit);
        dsyev = l.downcallHandle(find(lib, "LAPACKE_dsyev"), FunctionDescriptor.of(I, I, C, C, I, P, I, P), crit);
        dgesdd = l.downcallHandle(find(lib, "LAPACKE_dgesdd"), FunctionDescriptor.of(I, I, C, I, I, P, I, P, P, I, P, I), crit);
        MethodHandle setThreads = l.downcallHandle(find(lib, "openblas_set_num_threads"), FunctionDescriptor.ofVoid(I));
        getThreads = l.downcallHandle(find(lib, "openblas_get_num_threads"), FunctionDescriptor.of(I));
        MethodHandle getConfig = l.downcallHandle(find(lib, "openblas_get_config"), FunctionDescriptor.of(P));
        setThreads.invokeExact(1);                                       // one thread per call: the host's pools own parallelism
        MemorySegment cfg = (MemorySegment) getConfig.invokeExact();
        config = cfg.equals(MemorySegment.NULL) ? "" : cfg.reinterpret(4096).getString(0);
    }

    private static MemorySegment find(SymbolLookup lib, String name) {
        return lib.find(name).orElseThrow(() -> new UnsatisfiedLinkError("symbol " + name + " is not in the bundled OpenBLAS"));
    }

    /**
     * Copies the platform's library files out of the carrier jar into the host's folder (once per library hash; an existing copy of the right size
     * is kept) and binds the handles. Throws what goes wrong (the provider serves Java and says why).
     */
    static FfmKernels load(Path cacheDir, String platform, String hash) throws Throwable {
        List<String> names = files(platform);
        if (names.isEmpty()) {
            throw new UnsatisfiedLinkError("no bundled OpenBLAS for " + platform);
        }
        String key = hash == null || hash.length() < 16 || !hash.matches("[0-9a-f]+") ? "unhashed" : hash.substring(0, 16);
        Path dir = cacheDir.resolve("drishti-math-ffm").resolve(key);
        Files.createDirectories(dir);
        ClassLoader cl = FfmKernels.class.getClassLoader();
        for (String n : names) {
            String res = "org/bytedeco/openblas/" + platform + "/" + n;
            Path target = dir.resolve(n);
            java.net.URL url = cl.getResource(res);
            if (url == null) {
                throw new UnsatisfiedLinkError("the carrier jar holds no " + res);
            }
            java.net.URLConnection con = url.openConnection();
            long expected = con.getContentLengthLong();
            if (expected > 0 && Files.isRegularFile(target) && Files.size(target) == expected) {
                continue;                                               // already unpacked (an open library file is never replaced)
            }
            Path tmp = Files.createTempFile(dir, "unpack-", ".part");
            try (InputStream in = con.getInputStream()) {
                Files.copy(in, tmp, StandardCopyOption.REPLACE_EXISTING);
                Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } finally {
                Files.deleteIfExists(tmp);
            }
        }
        Path lib = dir.resolve(names.get(0)).toAbsolutePath();
        return new FfmKernels(lib, SymbolLookup.libraryLookup(lib, Arena.global()));
    }

    /** The folder named by the host, or null. */
    static Path cacheDir(String property) {
        String v = System.getProperty(property);
        return v == null || v.isBlank() ? null : Paths.get(v.trim()).toAbsolutePath();
    }

    /** The file that was opened. */
    String library() {
        return library.toString();
    }

    /** {@code 0.3.34} from the library's own configuration string ({@code OpenBLAS 0.3.34 ...}), or null. */
    String version() {
        Matcher m = Pattern.compile("OpenBLAS\\s+(\\d+\\.\\d+\\.\\d+)").matcher(config);
        return m.find() ? m.group(1) : null;
    }

    /** OpenBLAS's threads per call as it reports them (1 once loaded). */
    int threads() {
        try {
            return (int) getThreads.invokeExact();
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    // ---- BLAS: segments are heap (critical), native or mapped; an offset is a slice ------------------------------------------------

    void dgemm(boolean ta, boolean tb, int m, int n, int k, double alpha, MemorySegment a, int lda, MemorySegment b, int ldb, double beta, MemorySegment c,
            int ldc) {
        try {
            dgemm.invokeExact(COL_MAJOR, ta ? TRANS : NO_TRANS, tb ? TRANS : NO_TRANS, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    void dgemv(boolean trans, int m, int n, double alpha, MemorySegment a, int lda, MemorySegment x, int incx, double beta, MemorySegment y, int incy) {
        try {
            dgemv.invokeExact(COL_MAJOR, trans ? TRANS : NO_TRANS, m, n, alpha, a, lda, x, incx, beta, y, incy);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    double ddot(int n, MemorySegment x, int incx, MemorySegment y, int incy) {
        try {
            return (double) ddot.invokeExact(n, x, incx, y, incy);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    void daxpy(int n, double alpha, MemorySegment x, int incx, MemorySegment y, int incy) {
        try {
            daxpy.invokeExact(n, alpha, x, incx, y, incy);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    // ---- LAPACKE on column-major heap arrays ------------------------------------------------------------------------------------------

    /** In place lower Cholesky; LAPACK's info (0 = ok, i > 0 = leading minor i not positive). */
    int dpotrf(int n, double[] a) {
        try {
            return (int) dpotrf.invokeExact(COL_MAJOR, (byte) 'L', n, MemorySegment.ofArray(a), Math.max(1, n));
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int dgetrf(int n, double[] a, int[] ipiv) {
        try {
            return (int) dgetrf.invokeExact(COL_MAJOR, n, n, MemorySegment.ofArray(a), Math.max(1, n), MemorySegment.ofArray(ipiv));
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int dgeqrf(int m, int n, double[] a, double[] tau) {
        try {
            return (int) dgeqrf.invokeExact(COL_MAJOR, m, n, MemorySegment.ofArray(a), Math.max(1, m), MemorySegment.ofArray(tau));
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    /** Forms the first {@code k} columns of Q from the reflectors in the {@code m x k} array. */
    int dorgqr(int m, int k, double[] a, double[] tau) {
        try {
            return (int) dorgqr.invokeExact(COL_MAJOR, m, k, k, MemorySegment.ofArray(a), Math.max(1, m), MemorySegment.ofArray(tau));
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int dsyev(int n, double[] a, double[] w) {
        try {
            return (int) dsyev.invokeExact(COL_MAJOR, (byte) 'V', (byte) 'L', n, MemorySegment.ofArray(a), Math.max(1, n), MemorySegment.ofArray(w));
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    /** Thin SVD by divide and conquer: U is {@code m x k}, VT is {@code k x n}, {@code k = min(m, n)}. */
    int dgesdd(int m, int n, double[] a, double[] s, double[] u, double[] vt) {
        int k = Math.min(m, n);
        try {
            return (int) dgesdd.invokeExact(COL_MAJOR, (byte) 'S', m, n, MemorySegment.ofArray(a), Math.max(1, m), MemorySegment.ofArray(s), MemorySegment.ofArray(u),
                    Math.max(1, m), MemorySegment.ofArray(vt), Math.max(1, k));
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    private static RuntimeException rethrow(Throwable t) {
        if (t instanceof RuntimeException r) {
            throw r;
        }
        if (t instanceof Error e) {
            throw e;
        }
        return new IllegalStateException("native call failed", t);
    }
}
