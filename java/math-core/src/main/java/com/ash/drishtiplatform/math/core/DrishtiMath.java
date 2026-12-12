/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import java.util.ArrayList;
import java.util.List;

/**
 * The entry point of the library for health and the list of providers. (The class is not called {@code Math}: that would hide
 * {@code java.lang.Math} in every file of the package.) Kernels are static functions of their family classes; the provider is chosen once
 * here, and only the pure-Java provider exists in this release.
 */
public final class DrishtiMath {
    private static final List<MathProvider> PROVIDERS = List.of(new JavaProvider());

    private DrishtiMath() {
    }

    /** The registered providers, in order. */
    public static List<MathProvider> providers() {
        return PROVIDERS;
    }

    /** The health of the library: the worst of its providers, with every reason. Never throws. */
    public static MathHealth health() {
        List<MathHealth> all = new ArrayList<>();
        for (MathProvider p : PROVIDERS) {
            try {
                all.add(p.health());
            } catch (RuntimeException e) {
                all.add(MathHealth.down("provider " + p.name() + " failed its health check: " + e));
            }
        }
        return MathHealth.worst(all);
    }
}
