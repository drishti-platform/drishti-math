/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.bench;

import com.ash.drishtiplatform.math.spi.ArrayBlas;
import com.ash.drishtiplatform.math.spi.DrishtiMath;
import com.ash.drishtiplatform.math.spi.LinearAlgebraProvider;
import com.ash.drishtiplatform.math.spi.MathProvider;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.SplittableRandom;

/**
 * PREVIEW bench of {@code math-native-ffm}: the same bundled OpenBLAS through the JavaCPP provider (JNI, mode {@code auto}) and through the
 * foreign-function provider (mode {@code ffm}), each as a host sees it ({@link DrishtiMath#arrayBlas()}: behind the same guards), with the Java
 * kernels as a third row. ddot of 509 values (one scenario vector) and dgemm 64 x 2000 by 2000 x 509 (books x positions by positions x
 * scenarios). Best of N; the last column says whether FFM and JNI gave the same bits. Prints markdown rows for {@code docs/BENCHMARK.md}.
 * Usage: {@code java --enable-native-access=ALL-UNNAMED -Xmx256m -cp math-benchmarks.jar com.ash.drishtiplatform.math.bench.NativeBlasSuite <scratch-dir>};
 * the library is unpacked under {@code <scratch-dir>/native-cache} unless {@code org.bytedeco.javacpp.cachedir} names a folder.
 */
public final class NativeBlasSuite {
    private NativeBlasSuite() {
    }

    /** Runs the suite; see the class comment for the argument. */
    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            throw new IllegalArgumentException("usage: NativeBlasSuite <scratch-dir>");
        }
        Path root = Paths.get(args[0]).toAbsolutePath();
        if (root.startsWith("/tmp")) {
            throw new IllegalArgumentException("scratch must not be under /tmp (it is RAM): " + root);
        }
        if (System.getProperty("org.bytedeco.javacpp.cachedir") == null) {
            Files.createDirectories(root.resolve("native-cache"));
            System.setProperty("org.bytedeco.javacpp.cachedir", root.resolve("native-cache").toString());
        }
        System.setProperty("org.bytedeco.javacpp.maxPhysicalBytes", System.getProperty("org.bytedeco.javacpp.maxPhysicalBytes", "0"));
        SplittableRandom r = new SplittableRandom(509);
        double[] x = r.doubles(509, -1, 1).toArray();
        double[] y = r.doubles(509, -1, 1).toArray();
        int m = 64;
        int k = 2000;
        int n = 509;
        double[] a = r.doubles((long) m * k, -1, 1).toArray();
        double[] b = r.doubles((long) k * n, -1, 1).toArray();
        System.out.println("| kernel | provider | best ns per call | calls | vs JNI | same bits as JNI |");
        System.out.println("|---|---|---|---|---|---|");
        DrishtiMath.setMode(DrishtiMath.Mode.FFM);                      // loads the preview provider; each provider's guarded kernels are then kept
        ArrayBlas jni = provider("openblas");
        ArrayBlas ffm = provider("openblas-ffm");
        DrishtiMath.setMode(DrishtiMath.Mode.AUTO);
        ArrayBlas plain = DrishtiMath.javaArrayBlas();
        double dj = jni.ddot(509, x, 0, y, 0);
        double ddotJni = ddot(jni, x, y);
        for (ArrayBlas p : new ArrayBlas[] {jni, ffm, plain}) {
            double t = p == jni ? ddotJni : ddot(p, x, y);
            System.out.printf("| ddot n = 509 | %s | %.0f | 2,000,000 x 5 | %.2fx | %s |%n", p.name(), t, ddotJni / t,
                    Double.doubleToRawLongBits(p.ddot(509, x, 0, y, 0)) == Double.doubleToRawLongBits(dj));
        }
        double[] cj = new double[m * n];
        jni.dgemm(false, false, m, n, k, 1.0, a, 0, m, b, 0, k, 0.0, cj, 0, m);
        double gemmJni = dgemm(jni, a, b, m, n, k);
        for (ArrayBlas p : new ArrayBlas[] {jni, ffm, plain}) {
            double t = p == jni ? gemmJni : dgemm(p, a, b, m, n, k);
            double[] c = new double[m * n];
            p.dgemm(false, false, m, n, k, 1.0, a, 0, m, b, 0, k, 0.0, c, 0, m);
            System.out.printf("| dgemm 64 x 2000 by 2000 x 509 | %s | %.0f | %d | %.2fx | %s |%n", p.name(), t, p == plain ? 5 : 40, gemmJni / t, Arrays.equals(c, cj));
        }
    }

    /** The guarded array kernels of the named provider, which must be serving. */
    private static ArrayBlas provider(String name) {
        for (MathProvider p : DrishtiMath.providers()) {
            if (p.name().equals(name) && p instanceof LinearAlgebraProvider l && l.arrayBlas() != null && l.arrayBlas().isNative()) {
                return l.arrayBlas();
            }
        }
        throw new IllegalStateException("provider " + name + " does not serve: " + DrishtiMath.natives());
    }

    /** Best of five rounds of two million calls, in ns per call. */
    private static double ddot(ArrayBlas p, double[] x, double[] y) {
        double best = Double.MAX_VALUE;
        double sink = 0;
        for (int round = 0; round < 5; round++) {
            long t = System.nanoTime();
            for (int i = 0; i < 2_000_000; i++) {
                sink += p.ddot(509, x, 0, y, 0);
            }
            best = Math.min(best, (System.nanoTime() - t) / 2e6);
        }
        if (sink == 42) {
            System.out.print("");
        }
        return best;
    }

    /** Best single call of 40 (5 for Java), in ns. */
    private static double dgemm(ArrayBlas p, double[] a, double[] b, int m, int n, int k) {
        double[] c = new double[m * n];
        long best = Long.MAX_VALUE;
        int reps = p.isNative() ? 40 : 5;
        for (int i = 0; i < reps; i++) {
            long t = System.nanoTime();
            p.dgemm(false, false, m, n, k, 1.0, a, 0, m, b, 0, k, 0.0, c, 0, m);
            best = Math.min(best, System.nanoTime() - t);
        }
        return best;
    }
}
