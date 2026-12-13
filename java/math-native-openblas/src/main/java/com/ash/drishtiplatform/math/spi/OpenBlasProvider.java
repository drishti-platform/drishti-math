/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import java.util.Locale;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;

/**
 * The OpenBLAS provider, found by the service loader when {@code math-native-openblas} is on the class path. Drishti never fails to start over it:
 * a platform without a bundled build, a missing unpack folder, a library that does not load or a self-test that fails each leave this provider
 * DEGRADED with the reason in words, and the pure-Java kernels serve.
 *
 * <p>The host names the folder JavaCPP unpacks the libraries into with the system property {@code org.bytedeco.javacpp.cachedir} (never
 * {@code ~/.javacpp}, never {@code /tmp}); without it nothing is unpacked and Java serves, saying so. The periodic canary runs every
 * {@code drishti.math.native.canary-hours} hours (default 6; 0 switches it off); a call larger than {@code drishti.math.native.max-call-mb} megabytes
 * of operands (default 2048) runs on Java.
 */
public final class OpenBlasProvider implements LinearAlgebraProvider {
    private static final String CACHE_PROPERTY = "org.bytedeco.javacpp.cachedir";

    private final Object lock = new Object();
    private volatile GuardedLinearAlgebra guard;
    private volatile GuardedArrayBlas arrayGuard;
    private volatile String library;
    private volatile String version;
    private volatile String unavailable;
    private final java.util.List<Consumer<String>> listeners = new java.util.concurrent.CopyOnWriteArrayList<>();
    private ScheduledExecutorService canary;

    /** Tries to load (for the service loader); never throws. */
    public OpenBlasProvider() {
        load();
    }

    @Override
    public String name() {
        return "openblas";
    }

    @Override
    public boolean isNative() {
        return true;
    }

    /** The guarded kernels, or null when the library is not loaded. */
    @Override
    public LinearAlgebra linearAlgebra() {
        return guard;
    }

    /** The guarded {@code double[]} kernels, or null when the library is not loaded. They share this provider's breaker with {@link #linearAlgebra()}. */
    @Override
    public ArrayBlas arrayBlas() {
        return arrayGuard;
    }

    /** Told once per trip, with the reason (the host logs the banner, raises the alert, counts the metric). */
    public void onTrip(Consumer<String> listener) {
        listeners.add(listener);
        GuardedLinearAlgebra g = guard;
        if (g != null) {
            g.onTrip(listener);
        }
    }

    /** The bundled OpenBLAS's version ({@code 0.3.26}) without loading the library, or null. A host builds the key of a recorded verdict from it. */
    public static String bundledVersion() {
        return OpenBlasKernels.version();
    }

    /** What identifies the bundled library file, without loading it (the SHA-256 of the file in the jar, else a stamp of the jar). */
    public static String bundledLibraryHash() {
        return OpenBlasKernels.libraryHash();
    }

    /** True where a native build is bundled and tried: 64-bit Linux and Windows on x86-64. Elsewhere nothing is loaded, so nothing is probed. */
    public static boolean platformBundled() {
        String p = platform();
        return (p.equals("linux-x86_64") || p.equals("windows-x86_64")) && !"32".equals(System.getProperty("sun.arch.data.model"));
    }

    static String platform() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        boolean x64 = arch.equals("amd64") || arch.equals("x86_64");
        String o = os.contains("linux") ? "linux" : os.contains("windows") ? "windows" : os.contains("mac") ? "macosx" : os.replace(' ', '-');
        return o + "-" + (x64 ? "x86_64" : arch);
    }

    private void load() {
        synchronized (lock) {
            if (guard != null) {
                return;
            }
            String p = platform();
            if (!(p.equals("linux-x86_64") || p.equals("windows-x86_64"))) {
                unavailable = "no bundled OpenBLAS for " + p + " (64-bit Linux and Windows on x86-64 only); the Java kernels serve";
                return;
            }
            String cache = System.getProperty(CACHE_PROPERTY);
            if (cache == null || cache.isBlank()) {
                unavailable = "the folder for the unpacked native libraries is not named: set " + CACHE_PROPERTY + " (see docs/NATIVE.md); the Java kernels serve";
                return;
            }
            try {
                String lib = OpenBlasKernels.load();
                GuardedLinearAlgebra g = new GuardedLinearAlgebra(new OpenBlasLinearAlgebra(), DrishtiMath.javaLinearAlgebra(), maxCallBytes());
                String bad = g.selfTest();
                if (bad != null) {
                    unavailable = "the start-up self-test against Java failed: " + bad + "; the Java kernels serve";
                    return;
                }
                GuardedArrayBlas ga = new GuardedArrayBlas(new OpenBlasArrayBlas(), DrishtiMath.javaArrayBlas(), arrayMaxCallBytes(), g);
                bad = ga.selfTest();
                if (bad != null) {
                    unavailable = "the start-up self-test of the array kernels against Java failed: " + bad + "; the Java kernels serve";
                    return;
                }
                arrayGuard = ga;
                library = lib;
                version = OpenBlasKernels.version();
                for (Consumer<String> l : listeners) {
                    g.onTrip(l);
                }
                guard = g;
                unavailable = null;
                startCanary(g);
            } catch (Throwable t) {                            // a link error, a missing class, an unpack failure: never a failed start
                unavailable = "the OpenBLAS did not load (" + t + "); the Java kernels serve";
            }
        }
    }

    private void startCanary(GuardedLinearAlgebra g) {
        long hours = longProperty("drishti.math.native.canary-hours", 6);
        if (hours <= 0 || canary != null) {
            return;
        }
        canary = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "drishti-math-canary");
            t.setDaemon(true);
            return t;
        });
        canary.scheduleWithFixedDelay(() -> {
            g.selfTest();
            GuardedArrayBlas ga = arrayGuard;
            if (ga != null) {
                ga.selfTest();
            }
        }, hours, hours, TimeUnit.HOURS);
    }

    /** The array kernels' own bound: {@code drishti.math.native.array-max-call-mb}, default 256 (what the risk kernel and the compute module had). */
    private static long arrayMaxCallBytes() {
        return longProperty("drishti.math.native.array-max-call-mb", 256) * 1024L * 1024L;
    }

    private static long maxCallBytes() {
        return longProperty("drishti.math.native.max-call-mb", 2048) * 1024L * 1024L;
    }

    private static long longProperty(String key, long dflt) {
        try {
            return Long.parseLong(System.getProperty(key, Long.toString(dflt)).trim());
        } catch (NumberFormatException e) {
            return dflt;
        }
    }

    @Override
    public MathHealth health() {
        GuardedLinearAlgebra g = guard;
        if (g == null) {
            return MathHealth.degraded("openblas: " + unavailable);
        }
        String t = g.tripped();
        return t == null ? MathHealth.up() : MathHealth.degraded("openblas fell back to Java: " + t);
    }

    @Override
    public NativeInfo nativeInfo() {
        GuardedLinearAlgebra g = guard;
        String reason = g == null ? unavailable : g.tripped() == null ? "" : "fell back to Java: " + g.tripped();
        return new NativeInfo("openblas", version, library, platform(), g != null, g != null && g.tripped() == null, reason);
    }

    /** Runs the self-test again; if the library had not loaded, tries to load it. Passing closes the breaker. */
    @Override
    public MathHealth retest() {
        if (guard == null) {
            load();
        } else {
            guard.retest();
            GuardedArrayBlas ga = arrayGuard;
            String r = ga == null ? null : ga.check();
            if (r != null) {
                guard.trip("array self-test failed: " + r);
            }
        }
        return health();
    }
}
