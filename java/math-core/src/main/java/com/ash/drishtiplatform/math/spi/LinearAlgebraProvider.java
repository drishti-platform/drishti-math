/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

/**
 * A provider that supplies {@link LinearAlgebra}. The Java provider always does; a native provider does when its library loaded, behind its
 * guards (a call that fails or diverges is answered by Java and the provider turns DEGRADED).
 */
public interface LinearAlgebraProvider extends MathProvider {
    /** The kernels, or null when the provider has none to give (a native library that did not load). */
    LinearAlgebra linearAlgebra();

    /** The {@code double[]} kernels ({@link ArrayBlas}), or null when the provider has none to give (a native library that did not load). */
    default ArrayBlas arrayBlas() {
        return null;
    }

    /** True for a provider that wraps a native library. */
    default boolean isNative() {
        return false;
    }

    /**
     * True for a PREVIEW provider (i12: the foreign-function OpenBLAS binding): it serves only in {@link DrishtiMath.Mode#FFM}, never in
     * {@link DrishtiMath.Mode#AUTO}, and its health counts only in that mode.
     */
    default boolean preview() {
        return false;
    }

    /** The registry entry of a native provider; null for the Java provider. */
    default NativeInfo nativeInfo() {
        return null;
    }

    /**
     * The self-test again against Java, whatever the guards say (an administrator switching back to native): the health after it; a provider
     * whose test passes closes its breaker.
     */
    default MathHealth retest() {
        return health();
    }
}
