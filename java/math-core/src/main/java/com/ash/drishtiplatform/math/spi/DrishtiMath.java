/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.ServiceConfigurationError;
import java.util.ServiceLoader;

/**
 * The entry point of the library for health, the providers and the native registry. (The class is not called {@code Math}: that would hide
 * {@code java.lang.Math} in every file of the package.) Kernels are static functions of their family classes; the linear-algebra provider is
 * chosen here: the pure-Java provider always, a native one (found by the service loader, for example {@code math-native-openblas}) when its jar
 * is on the class path and its library loaded.
 *
 * <p><b>Mode.</b> {@link Mode#AUTO} (the default) serves native where a provider is available and falls back to Java, with the reason in
 * {@link #health()}; {@link Mode#JAVA} serves Java only and reports no warning (an explicit choice); {@link Mode#FFM} (PREVIEW, i12) serves
 * only a preview provider (the OpenBLAS binding over the Java foreign-function API, {@code math-native-ffm}), Java otherwise. A preview provider
 * never serves in {@link Mode#AUTO}. The start-up value is the system property {@code drishti.math.native} ({@code auto}, {@code java} or
 * {@code ffm}); {@link #setMode} changes it live. Drishti never fails to start over a native library.
 */
public final class DrishtiMath {
    /** Which implementation serves linear algebra. */
    public enum Mode {
        /** Native where available, Java otherwise (with a warning in the health). */
        AUTO,
        /** Java only, by choice. */
        JAVA,
        /** PREVIEW: the preview providers only (the foreign-function OpenBLAS binding), Java otherwise (with a warning in the health). */
        FFM
    }

    private static final JavaProvider JAVA = new JavaProvider();
    private static final List<LinearAlgebraProvider> NATIVES = new ArrayList<>();
    private static final List<String> LOAD_ERRORS = new ArrayList<>();
    private static final List<MathProvider> PROVIDERS = new ArrayList<>(List.of(JAVA));
    private static final LinearAlgebra SWITCH = new SwitchableLinearAlgebra(DrishtiMath::selected);
    private static final ArrayBlas ARRAY_SWITCH = new SwitchableArrayBlas(DrishtiMath::selectedArray);
    private static volatile Mode mode = startMode();

    static {
        try {
            for (ServiceLoader.Provider<MathProvider> p : ServiceLoader.load(MathProvider.class, DrishtiMath.class.getClassLoader()).stream().toList()) {
                try {
                    MathProvider m = p.get();
                    if (!(m instanceof JavaProvider)) {
                        PROVIDERS.add(m);
                        if (m instanceof LinearAlgebraProvider l && l.isNative()) {
                            NATIVES.add(l);
                        }
                    }
                } catch (ServiceConfigurationError | RuntimeException | LinkageError e) {
                    LOAD_ERRORS.add("provider " + p.type().getName() + " could not be created: " + e);
                }
            }
        } catch (ServiceConfigurationError | RuntimeException e) {
            LOAD_ERRORS.add("providers could not be listed: " + e);
        }
    }

    private DrishtiMath() {
    }

    /** The mode named by {@code drishti.math.native}: {@code java}, {@code ffm}, anything else {@code auto}. */
    static Mode startMode() {
        return switch (System.getProperty("drishti.math.native", "auto").trim().toLowerCase(Locale.ROOT)) {
            case "java" -> Mode.JAVA;
            case "ffm" -> Mode.FFM;
            default -> Mode.AUTO;
        };
    }

    /** Whether a native provider may serve in a mode: non-preview ones in AUTO, preview ones in FFM, none in JAVA. */
    private static boolean admitted(LinearAlgebraProvider n, Mode m) {
        return m == Mode.AUTO ? !n.preview() : m == Mode.FFM && n.preview();
    }

    /** The registered providers, in order: {@code java} first. */
    public static List<MathProvider> providers() {
        return List.copyOf(PROVIDERS);
    }

    /** The linear-algebra kernels. The reference may be kept: it follows the mode and the state of the native provider on every call. */
    public static LinearAlgebra linearAlgebra() {
        return SWITCH;
    }

    /** The pure-Java kernels, always (the reference of the parity tests and the fallback of every guard). */
    public static LinearAlgebra javaLinearAlgebra() {
        return JAVA.linearAlgebra();
    }

    /**
     * The {@code double[]} BLAS seam ({@link ArrayBlas}): column-major dgemm, dgemv, ddot, daxpy in the reference loop orders. The reference may
     * be kept: it follows the mode and the state of the native provider on every call, as {@link #linearAlgebra()} does.
     */
    public static ArrayBlas arrayBlas() {
        return ARRAY_SWITCH;
    }

    /** The pure-Java {@link ArrayBlas}, always (the reference of the parity tests, the fallback of every guard, the exact path a measure can force). */
    public static ArrayBlas javaArrayBlas() {
        return JavaArrayBlas.INSTANCE;
    }

    /** The mode in force. */
    public static Mode mode() {
        return mode;
    }

    /**
     * Switches live, with no restart. Back to {@link Mode#AUTO} (or to {@link Mode#FFM}) each native provider the mode admits runs its self-test
     * against Java again first (a preview provider loads then) and serves only if it passes; the returned health says how it went. Cluster-wide
     * switching and its audit belong to the host that calls this.
     */
    public static MathHealth setMode(Mode m) {
        if (m != Mode.JAVA) {
            for (LinearAlgebraProvider n : NATIVES) {
                if (!admitted(n, m)) {
                    continue;
                }
                try {
                    n.retest();
                } catch (RuntimeException e) {
                    // the provider reports it in its health; Java serves meanwhile
                }
            }
        }
        mode = m;
        return health();
    }

    /**
     * The native registry: one entry per native library, whether it is loaded and serving, and why not in words. The entry with
     * {@code serving == true} is the provider that answers (at most one).
     */
    public static List<NativeInfo> natives() {
        List<NativeInfo> r = new ArrayList<>();
        Mode m = mode;
        for (LinearAlgebraProvider n : NATIVES) {
            NativeInfo i = n.nativeInfo();
            if (i != null) {
                if (i.serving() && !admitted(n, m)) {
                    String why = m == Mode.JAVA ? "switched off (mode java)" : n.preview() ? "preview: serves only in mode ffm" : "not selected (mode " + m.name().toLowerCase(Locale.ROOT) + ")";
                    i = new NativeInfo(i.name(), i.version(), i.library(), i.platform(), i.loaded(), false, why);
                }
                r.add(i);
            }
        }
        return r;
    }

    /**
     * The health of the library: the worst of its providers, with every reason. A native provider that is absent or that fell back is DEGRADED with
     * the reason, never DOWN; only the natives the mode admits are consulted (in {@link Mode#JAVA} none: an explicit choice raises no warning;
     * a preview provider only in {@link Mode#FFM}). Never throws.
     */
    public static MathHealth health() {
        List<MathHealth> all = new ArrayList<>();
        Mode m = mode;
        for (MathProvider p : PROVIDERS) {
            if (p instanceof LinearAlgebraProvider l && l.isNative() && !admitted(l, m)) {
                continue;
            }
            try {
                all.add(p.health());
            } catch (RuntimeException e) {
                all.add(MathHealth.down("provider " + p.name() + " failed its health check: " + e));
            }
        }
        if (m == Mode.FFM && NATIVES.stream().noneMatch(LinearAlgebraProvider::preview)) {
            all.add(MathHealth.degraded("mode ffm: no preview provider on the class path (math-native-ffm); the Java kernels serve"));
        }
        if (m != Mode.JAVA) {
            for (String e : LOAD_ERRORS) {
                all.add(MathHealth.degraded(e));
            }
        }
        return MathHealth.worst(all);
    }

    private static LinearAlgebra selected() {
        Mode m = mode;
        if (m != Mode.JAVA) {
            for (LinearAlgebraProvider n : NATIVES) {
                LinearAlgebra k = admitted(n, m) ? n.linearAlgebra() : null;
                if (k != null) {
                    return k;
                }
            }
        }
        return JAVA.linearAlgebra();
    }

    private static ArrayBlas selectedArray() {
        Mode m = mode;
        if (m != Mode.JAVA) {
            for (LinearAlgebraProvider n : NATIVES) {
                ArrayBlas k = admitted(n, m) ? n.arrayBlas() : null;
                if (k != null) {
                    return k;
                }
            }
        }
        return JavaArrayBlas.INSTANCE;
    }
}
