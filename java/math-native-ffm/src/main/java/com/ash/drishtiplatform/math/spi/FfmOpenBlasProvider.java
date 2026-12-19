/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;

/**
 * PREVIEW (i12): the OpenBLAS provider over the Java foreign-function API, found by the service loader when {@code math-native-ffm} is on the
 * class path. It is a {@linkplain LinearAlgebraProvider#preview() preview} provider: it serves <b>only</b> in mode {@code ffm}
 * ({@code -Ddrishti.math.native=ffm} or {@code DrishtiMath.setMode(FFM)}), never in mode {@code auto}, where the JavaCPP provider serves as before.
 * It loads the library only when that mode is asked for (at start-up from the property, else on the switch).
 *
 * <p>It runs the same library file as the JavaCPP provider (see {@link FfmKernels}) behind the <b>same</b> guards: {@link GuardedLinearAlgebra}
 * (shape guards, non-finite input, size bound, per-call fallback, divergence, circuit breaker, start-up self-test and canary against Java) and
 * {@link GuardedArrayBlas} on the one breaker, with the same settings ({@code drishti.math.native.canary-hours}, {@code max-call-mb},
 * {@code array-max-call-mb}) and the same unpack folder ({@code org.bytedeco.javacpp.cachedir}). Drishti never fails to start over it.
 */
public final class FfmOpenBlasProvider implements LinearAlgebraProvider {
    /** The provider's name, in the registry and on the kernels while it serves. */
    public static final String NAME = "openblas-ffm";

    private static final String CACHE_PROPERTY = "org.bytedeco.javacpp.cachedir";

    private final Object lock = new Object();
    private final List<Consumer<String>> listeners = new CopyOnWriteArrayList<>();
    private volatile GuardedLinearAlgebra guard;
    private volatile GuardedArrayBlas arrayGuard;
    private volatile String library;
    private volatile String version;
    private volatile String unavailable = "preview: loads only in mode ffm (drishti.math.native=ffm)";
    private ScheduledExecutorService canary;

    /** For the service loader; loads at once only when the start-up mode is {@code ffm}. Never throws. */
    public FfmOpenBlasProvider() {
        if (DrishtiMath.startMode() == DrishtiMath.Mode.FFM) {
            load();
        }
    }

    @Override
    public String name() {
        return NAME;
    }

    @Override
    public boolean isNative() {
        return true;
    }

    @Override
    public boolean preview() {
        return true;
    }

    /** The guarded kernels, or null when the library is not loaded. */
    @Override
    public LinearAlgebra linearAlgebra() {
        return guard;
    }

    /** The guarded {@code double[]} kernels, or null when the library is not loaded; they share the breaker of {@link #linearAlgebra()}. */
    @Override
    public ArrayBlas arrayBlas() {
        return arrayGuard;
    }

    /** Told once per trip, with the reason. */
    public void onTrip(Consumer<String> listener) {
        listeners.add(listener);
        GuardedLinearAlgebra g = guard;
        if (g != null) {
            g.onTrip(listener);
        }
    }

    private void load() {
        synchronized (lock) {
            if (guard != null) {
                return;
            }
            String p = OpenBlasProvider.platform();
            if (FfmKernels.files(p).isEmpty()) {
                unavailable = "no bundled OpenBLAS for " + p + " (64-bit Linux and Windows on x86-64 only); the Java kernels serve";
                return;
            }
            Path cache = FfmKernels.cacheDir(CACHE_PROPERTY);
            if (cache == null) {
                unavailable = "the folder for the unpacked native libraries is not named: set " + CACHE_PROPERTY + " (see docs/NATIVE.md); the Java kernels serve";
                return;
            }
            try {
                FfmKernels k = FfmKernels.load(cache, p, OpenBlasProvider.bundledLibraryHash());
                GuardedLinearAlgebra g = new GuardedLinearAlgebra(new FfmLinearAlgebra(k), DrishtiMath.javaLinearAlgebra(), maxCallBytes());
                String bad = g.selfTest();
                if (bad != null) {
                    unavailable = "the start-up self-test against Java failed: " + bad + "; the Java kernels serve";
                    return;
                }
                GuardedArrayBlas ga = new GuardedArrayBlas(new FfmArrayBlas(k), DrishtiMath.javaArrayBlas(), arrayMaxCallBytes(), g);
                bad = ga.selfTest();
                if (bad != null) {
                    unavailable = "the start-up self-test of the array kernels against Java failed: " + bad + "; the Java kernels serve";
                    return;
                }
                if (k.threads() != 1) {
                    unavailable = "OpenBLAS kept " + k.threads() + " threads per call (1 expected); the Java kernels serve";
                    return;
                }
                arrayGuard = ga;
                library = k.library();
                version = k.version();
                for (Consumer<String> l : listeners) {
                    g.onTrip(l);
                }
                guard = g;
                unavailable = null;
                startCanary(g);
            } catch (Throwable t) {                            // a missing symbol, a refused native access, an unpack failure: never a failed start
                unavailable = "the OpenBLAS did not load over FFM (" + t + "); the Java kernels serve";
            }
        }
    }

    private void startCanary(GuardedLinearAlgebra g) {
        long hours = longProperty("drishti.math.native.canary-hours", 6);
        if (hours <= 0 || canary != null) {
            return;
        }
        canary = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "drishti-math-ffm-canary");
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
            return MathHealth.degraded(NAME + ": " + unavailable);
        }
        String t = g.tripped();
        return t == null ? MathHealth.up() : MathHealth.degraded(NAME + " fell back to Java: " + t);
    }

    @Override
    public NativeInfo nativeInfo() {
        GuardedLinearAlgebra g = guard;
        String reason = g == null ? unavailable : g.tripped() == null ? "" : "fell back to Java: " + g.tripped();
        return new NativeInfo(NAME, version, library, OpenBlasProvider.platform(), g != null, g != null && g.tripped() == null, reason);
    }

    /** Runs the self-test again; if the library had not loaded, loads it (the switch to mode ffm). Passing closes the breaker. */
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
