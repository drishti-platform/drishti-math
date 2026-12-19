/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Comparator;
import java.util.SplittableRandom;
import java.util.stream.IntStream;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * The FFM provider against the Java kernels (the BLAS rule: every total within a relative 1e-12, the same selected scenario) and against the
 * JavaCPP provider on the same library (stronger: the same bits, call for call), on heap arrays at any offset, direct buffers and a mapped file.
 * The bundled library is required here (64-bit Linux and Windows on x86-64: the platforms of the product); elsewhere the provider must say why
 * it did not load, and that is what is tested.
 */
class FfmParityTest {
    private static FfmKernels kernels;
    private static ArrayBlas ffm;
    private static ArrayBlas jni;
    private static LinearAlgebra ffmLa;
    private static LinearAlgebra jniLa;
    private static final ArrayBlas JAVA = DrishtiMath.javaArrayBlas();
    private static final LinearAlgebra JAVA_LA = DrishtiMath.javaLinearAlgebra();

    @BeforeAll
    static void load() throws Throwable {
        assertTrue(OpenBlasProvider.platformBundled(), "this suite runs on the product platforms (64-bit Linux, Windows): " + OpenBlasProvider.platform());
        OpenBlasProvider jniProvider = new OpenBlasProvider();
        assertNotNull(jniProvider.arrayBlas(), () -> "the JavaCPP provider did not load: " + jniProvider.nativeInfo().reason());
        Path cache = FfmKernels.cacheDir("org.bytedeco.javacpp.cachedir");
        assertNotNull(cache, "surefire names the unpack folder");
        kernels = FfmKernels.load(cache, OpenBlasProvider.platform(), OpenBlasProvider.bundledLibraryHash());
        ffm = new FfmArrayBlas(kernels);
        jni = new OpenBlasArrayBlas();
        ffmLa = new FfmLinearAlgebra(kernels);
        jniLa = new OpenBlasLinearAlgebra();
    }

    private static double[] random(long seed, int n) {
        return Parity.random(new SplittableRandom(seed), n);
    }

    private static void sameBits(double[] want, double[] got, String what) {
        for (int i = 0; i < want.length; i++) {
            if (Double.doubleToRawLongBits(want[i]) != Double.doubleToRawLongBits(got[i])) {
                throw new AssertionError(what + ": element " + i + ": JNI " + want[i] + ", FFM " + got[i]);
            }
        }
        assertEquals(want.length, got.length, what);
    }

    @Test
    void theLibraryIsTheBundledOneWithOneThread() {
        assertEquals("0.3.34", kernels.version(), "the version from the library's own configuration string");
        assertEquals(1, kernels.threads());
        assertTrue(kernels.library().contains("drishti-math-ffm"), kernels.library());
        String hash = OpenBlasProvider.bundledLibraryHash();
        assertTrue(kernels.library().contains(hash.substring(0, 16)), "the folder is keyed by the library's hash: " + kernels.library());
    }

    @Test
    void theCanariesOfTheJniProviderPassOnFfm() {
        for (int size : new int[] {1, 2, 3, 7, 8, 17, 24, 33, 64, 100}) {
            for (long seed : new long[] {1, 2, 3}) {
                assertNull(Parity.compare(ffmLa, JAVA_LA, seed, size), "view kernels, size " + size + ", seed " + seed);
            }
        }
        assertNull(ArrayCanary.selfTest(ffm, JAVA), "array kernels");
    }

    @Test
    void arrayKernelsGiveTheBitsOfTheJniProviderAtEveryShape() {
        int[][] shapes = {{1, 1, 1}, {1, 7, 1}, {7, 1, 3}, {1000, 2, 3}, {3, 2, 1000}, {9, 13, 17}, {31, 33, 7}, {64, 509, 200}, {130, 97, 65}, {257, 64, 129}};
        long seed = 100;
        for (int[] s : shapes) {
            int m = s[0];
            int n = s[1];
            int k = s[2];
            for (boolean ta : new boolean[] {false, true}) {
                for (boolean tb : new boolean[] {false, true}) {
                    double[] a = random(seed++, m * k);
                    double[] b = random(seed++, k * n);
                    double[] c0 = random(seed++, m * n);
                    double[] cj = c0.clone();
                    double[] cf = c0.clone();
                    jni.dgemm(ta, tb, m, n, k, 0.7, a, 0, ta ? k : m, b, 0, tb ? n : k, 0.3, cj, 0, m);
                    ffm.dgemm(ta, tb, m, n, k, 0.7, a, 0, ta ? k : m, b, 0, tb ? n : k, 0.3, cf, 0, m);
                    sameBits(cj, cf, "dgemm " + m + "x" + n + "x" + k + " " + ta + "/" + tb);
                }
            }
            for (boolean t : new boolean[] {false, true}) {
                double[] a = random(seed++, m * k);
                double[] x = random(seed++, t ? m : k);
                double[] y0 = random(seed++, t ? k : m);
                double[] yj = y0.clone();
                double[] yf = y0.clone();
                jni.dgemv(t, m, k, -1.3, a, 0, m, x, 0, 0.5, yj, 0);
                ffm.dgemv(t, m, k, -1.3, a, 0, m, x, 0, 0.5, yf, 0);
                sameBits(yj, yf, "dgemv " + m + "x" + k + " " + t);
            }
            int len = m * n;
            double[] u = random(seed++, len);
            double[] v = random(seed++, len);
            assertEquals(Double.doubleToRawLongBits(jni.ddot(len, u, 0, v, 0)), Double.doubleToRawLongBits(ffm.ddot(len, u, 0, v, 0)), "ddot " + len);
            double[] wj = v.clone();
            double[] wf = v.clone();
            jni.daxpy(len, 2.5, u, 0, wj, 0);
            ffm.daxpy(len, 2.5, u, 0, wf, 0);
            sameBits(wj, wf, "daxpy " + len);
        }
    }

    @Test
    void offsetsArePassedInPlaceAndGiveTheBitsOfTheCopyingJniPath() {
        int m = 37;
        int n = 29;
        int k = 41;
        for (int off : new int[] {1, 3, 8, 13}) {
            double[] a = random(off, off + m * k);
            double[] b = random(off + 1, off + k * n);
            double[] c0 = random(off + 2, off + m * n + 5);
            double[] cj = c0.clone();
            double[] cf = c0.clone();
            jni.dgemm(false, false, m, n, k, 1.1, a, off, m, b, off, k, -0.4, cj, off, m);
            ffm.dgemm(false, false, m, n, k, 1.1, a, off, m, b, off, k, -0.4, cf, off, m);
            sameBits(cj, cf, "dgemm at offset " + off);
            double[] y0 = random(off + 3, off + m);
            double[] yj = y0.clone();
            double[] yf = y0.clone();
            jni.dgemv(false, m, k, 0.9, a, off, m, b, off, 0.0, yj, off);
            ffm.dgemv(false, m, k, 0.9, a, off, m, b, off, 0.0, yf, off);
            sameBits(yj, yf, "dgemv at offset " + off);
            assertEquals(Double.doubleToRawLongBits(jni.ddot(k, a, off, b, off)), Double.doubleToRawLongBits(ffm.ddot(k, a, off, b, off)), "ddot at " + off);
            double[] zj = y0.clone();
            double[] zf = y0.clone();
            jni.daxpy(m - 2, -3.0, a, off, zj, off);
            ffm.daxpy(m - 2, -3.0, a, off, zf, off);
            sameBits(zj, zf, "daxpy at offset " + off);
            assertEquals(c0[0], cf[0], "the values before the offset are untouched");
        }
    }

    @Test
    void viewKernelsAndFactorisationsGiveTheBitsOfTheJniProvider() {
        for (int size : new int[] {1, 2, 5, 16, 33, 70}) {
            double[] av = random(size, size * size);
            Mat a = Mat.rowMajor(av, size, size);
            Mat spd = spd(a, size);
            double[] bv = random(size + 1, size * (size + 3));
            Mat b = Mat.rowMajor(bv, size, size + 3);
            MutableMat cj = MutableMat.zeros(size, size + 3);
            MutableMat cf = MutableMat.zeros(size, size + 3);
            jniLa.gemm(1.25, a, b, 0.0, cj);
            ffmLa.gemm(1.25, a, b, 0.0, cf);
            sameBits(cj.asMat().toRowMajorArray(), cf.asMat().toRowMajorArray(), "gemm " + size);
            double[] xv = random(size + 2, size);
            MutableVec yj = MutableVec.of(new double[size]);
            MutableVec yf = MutableVec.of(new double[size]);
            jniLa.gemv(1.0, a, Vec.of(xv), 0.0, yj);
            ffmLa.gemv(1.0, a, Vec.of(xv), 0.0, yf);
            sameBits(yj.asVec().toArray(), yf.asVec().toArray(), "gemv " + size);
            sameBits(jniLa.cholesky(spd).toRowMajorArray(), ffmLa.cholesky(spd).toRowMajorArray(), "cholesky " + size);
            LuFactors lj = jniLa.lu(a);
            LuFactors lf = ffmLa.lu(a);
            sameBits(lj.packed().toRowMajorArray(), lf.packed().toRowMajorArray(), "lu " + size);
            assertArrayEquals(lj.permutation(), lf.permutation(), "lu pivots " + size);
            QrFactors qj = jniLa.qr(b);
            QrFactors qf = ffmLa.qr(b);
            sameBits(qj.q().toRowMajorArray(), qf.q().toRowMajorArray(), "qr q " + size);
            sameBits(qj.r().toRowMajorArray(), qf.r().toRowMajorArray(), "qr r " + size);
            EigenFactors ej = jniLa.symmetricEigen(spd);
            EigenFactors ef = ffmLa.symmetricEigen(spd);
            sameBits(ej.values(), ef.values(), "eigen values " + size);
            sameBits(ej.vectors().toRowMajorArray(), ef.vectors().toRowMajorArray(), "eigen vectors " + size);
            SvdFactors sj = jniLa.svd(b);
            SvdFactors sf = ffmLa.svd(b);
            sameBits(sj.values(), sf.values(), "svd s " + size);
            sameBits(sj.u().toRowMajorArray(), sf.u().toRowMajorArray(), "svd u " + size);
            sameBits(sj.v().toRowMajorArray(), sf.v().toRowMajorArray(), "svd v " + size);
        }
    }

    private static Mat spd(Mat a, int n) {
        MutableMat s = MutableMat.zeros(n, n);
        JAVA_LA.gemm(1.0, a, a, 0.0, s);           // A A (not symmetric); symmetrise and lift the diagonal
        double[] v = new double[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                v[i * n + j] = 0.5 * (s.get(i, j) + s.get(j, i)) + (i == j ? 4.0 * n : 0.0);
            }
        }
        return Mat.rowMajor(v, n, n);
    }

    /**
     * The BLAS rule of the plan on a store of 3,000 positions x 509 scenarios: the scenario totals (weights times the store, dgemv) and three books
     * at once (dgemm) agree with Java to a relative 1e-12 per total and select the same scenario at the 1% rank and at the minimum; FFM and JNI
     * agree to the bit. The rule as HIGH_PERFORMANCE_NATIVE.md section 6.2 defines it: a total's difference relative to the vector's largest
     * absolute total, and the selected scenario by the near-tie order (totals within 1e-12 of that largest figure of each other, chained, are
     * ordered by scenario index), as {@code VarMath.order} selects it.
     */
    @Test
    void scenarioTotalsKeepTheBlasRule() {
        int positions = 3_000;
        int scenarios = 509;
        double[] store = new double[positions * scenarios];              // column-major positions x scenarios
        SplittableRandom r = new SplittableRandom(2026);
        for (int i = 0; i < store.length; i++) {
            store[i] = (r.nextDouble() - 0.5) * Math.pow(10, r.nextInt(0, 7));          // values over six decades: totals that cancel
        }
        double[] w = new double[positions];
        for (int i = 0; i < positions; i++) {
            w[i] = r.nextDouble() < 0.1 ? -r.nextDouble() : r.nextDouble() * 3;
        }
        double[] tj = new double[scenarios];
        double[] tn = new double[scenarios];
        double[] tf = new double[scenarios];
        JAVA.dgemv(true, positions, scenarios, 1.0, store, 0, positions, w, 0, 0.0, tj, 0);
        jni.dgemv(true, positions, scenarios, 1.0, store, 0, positions, w, 0, 0.0, tn, 0);
        ffm.dgemv(true, positions, scenarios, 1.0, store, 0, positions, w, 0, 0.0, tf, 0);
        rule(tj, tf, "dgemv totals, FFM against Java");
        sameBits(tn, tf, "dgemv totals, FFM against JNI");
        int books = 3;
        double[] wb = new double[books * positions];                     // books x positions, column-major
        for (int i = 0; i < wb.length; i++) {
            wb[i] = r.nextDouble() - 0.2;
        }
        double[] bj = new double[books * scenarios];
        double[] bn = new double[books * scenarios];
        double[] bf = new double[books * scenarios];
        JAVA.dgemm(false, false, books, scenarios, positions, 1.0, wb, 0, books, store, 0, positions, 0.0, bj, 0, books);
        jni.dgemm(false, false, books, scenarios, positions, 1.0, wb, 0, books, store, 0, positions, 0.0, bn, 0, books);
        ffm.dgemm(false, false, books, scenarios, positions, 1.0, wb, 0, books, store, 0, positions, 0.0, bf, 0, books);
        sameBits(bn, bf, "dgemm books, FFM against JNI");
        for (int b = 0; b < books; b++) {
            final int bb = b;
            rule(IntStream.range(0, scenarios).mapToDouble(s -> bj[bb + s * books]).toArray(), IntStream.range(0, scenarios).mapToDouble(s -> bf[bb + s * books]).toArray(),
                    "dgemm book " + b + ", FFM against Java");
        }
    }

    /** Every total within a relative 1e-12 of the vector's largest absolute total, and the same scenario at rank 1% and at the minimum. */
    private static void rule(double[] java, double[] got, String what) {
        double top = Arrays.stream(java).map(Math::abs).max().orElse(0);
        double worst = 0;
        for (int s = 0; s < java.length; s++) {
            double d = Math.abs(java[s] - got[s]) / Math.max(1.0, top);
            worst = Math.max(worst, d);
            assertTrue(d <= 1e-12, what + ": scenario " + s + ": " + java[s] + " against " + got[s] + " (" + d + " of the largest total " + top + ")");
        }
        System.out.printf("%s: largest difference %.3g of the largest total%n", what, worst);
        int rank = (int) Math.floor(0.01 * java.length);
        assertEquals(order(java)[rank], order(got)[rank], what + ": the scenario at the 1% rank");
        assertEquals(order(java)[0], order(got)[0], what + ": the scenario at the minimum");
    }

    /** Ascending, with near-ties (within 1e-12 of the largest absolute value of each other, chained) ordered by index. */
    private static int[] order(double[] v) {
        double tie = 1e-12 * Arrays.stream(v).map(Math::abs).max().orElse(0);
        Integer[] idx = IntStream.range(0, v.length).boxed().sorted(Comparator.comparingDouble((Integer i) -> v[i]).thenComparingInt(i -> i)).toArray(Integer[]::new);
        int start = 0;
        for (int i = 1; i <= idx.length; i++) {
            if (i == idx.length || v[idx[i]] - v[idx[i - 1]] > tie) {
                Arrays.sort(idx, start, i);
                start = i;
            }
        }
        return Arrays.stream(idx).mapToInt(Integer::intValue).toArray();
    }

    @Test
    void directBuffersAndAMappedFileArePassedWithoutACopy() throws IOException {
        int m = 50;
        int k = 40;
        int n = 30;
        double[] ad = random(7, m * k);
        double[] bd = random(8, k * n);
        Path dir = Paths.get(System.getProperty("java.io.tmpdir"));
        Files.createDirectories(dir);
        Path f = Files.createTempFile(dir, "ffm-mapped-", ".bin");
        try (FileChannel ch = FileChannel.open(f, StandardOpenOption.READ, StandardOpenOption.WRITE)) {
            MappedByteBuffer map = ch.map(FileChannel.MapMode.READ_WRITE, 0, 8L * (ad.length + bd.length));
            DoubleBuffer all = map.order(ByteOrder.nativeOrder()).asDoubleBuffer();
            all.put(ad).put(bd);
            Mat a = Mat.rowMajor(all.duplicate().position(0).limit(ad.length).slice(), m, k);
            Mat b = Mat.colMajor(all.duplicate().position(ad.length).slice(), k, n);
            assertTrue(a.direct().isPresent() && b.direct().isPresent(), "mapped operands are direct views");
            DoubleBuffer cbuf = ByteBuffer.allocateDirect(8 * m * n).order(ByteOrder.nativeOrder()).asDoubleBuffer();
            MutableMat c = MutableMat.colMajor(cbuf, m, n);
            assertTrue(c.direct().isPresent());
            MutableMat cj = MutableMat.colMajor(ByteBuffer.allocateDirect(8 * m * n).order(ByteOrder.nativeOrder()).asDoubleBuffer(), m, n);
            ffmLa.gemm(0.5, a, b, 0.0, c);
            jniLa.gemm(0.5, a, b, 0.0, cj);
            sameBits(cj.asMat().toRowMajorArray(), c.asMat().toRowMajorArray(), "gemm on a mapped file, FFM against JNI");
            MutableMat want = MutableMat.zeros(m, n);
            JAVA_LA.gemm(0.5, a, b, 0.0, want);
            assertNull(Parity.close("gemm on a mapped file, FFM against Java", c.asMat().toRowMajorArray(), want.asMat().toRowMajorArray()));
            // the same address: the segment of the view is the mapped memory itself
            MemorySegment viewSeg = MemorySegment.ofBuffer(a.direct().orElseThrow().buffer());
            assertEquals(MemorySegment.ofBuffer(map).address(), viewSeg.address());
            Vec x = Vec.of(all.duplicate().position(ad.length).limit(ad.length + k).slice());
            MutableVec y = MutableVec.of(ByteBuffer.allocateDirect(8 * m).order(ByteOrder.nativeOrder()).asDoubleBuffer());
            ffmLa.gemv(1.0, a, x, 0.0, y);
            MutableVec yWant = MutableVec.of(new double[m]);
            JAVA_LA.gemv(1.0, a, x, 0.0, yWant);
            assertNull(Parity.close("gemv on a mapped file", y.asVec().toArray(), yWant.asVec().toArray()));
            assertNull(Parity.close("dot on a mapped file", new double[] {ffmLa.dot(x, x)}, new double[] {JAVA_LA.dot(x, x)}));
        } finally {
            Files.deleteIfExists(f);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment s = arena.allocate(8L * 64);
            DoubleBuffer d = s.asByteBuffer().order(ByteOrder.nativeOrder()).asDoubleBuffer();
            Vec v = Vec.of(d.put(random(9, 64)).flip());
            assertTrue(FfmLinearAlgebra.overlap(v.direct().orElseThrow(), v.direct().orElseThrow()));
            assertEquals(Arrays.stream(random(9, 64)).map(z -> z * z).sum(), ffmLa.dot(v, v), 1e-12 * 64);
        }
    }
}
