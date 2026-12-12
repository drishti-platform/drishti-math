/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

/**
 * A provider of kernels: the pure-Java one always, natives (OpenBLAS, LAPACK, SIMD) in their own modules later. Every provider reports its
 * health; the registry reports the worst.
 */
public interface MathProvider {
    /** The provider's name, for example {@code java}. */
    String name();

    /** The provider's health: a self-test result and the reasons in words. Never throws. */
    MathHealth health();
}
