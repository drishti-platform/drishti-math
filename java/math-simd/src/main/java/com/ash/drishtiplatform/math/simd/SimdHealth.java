/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.simd;

import com.ash.drishtiplatform.math.spi.MathHealth;
import java.time.Instant;
import java.util.List;

/**
 * Health of the SIMD module. The kernels need no flag and no native code, so the module is UP whenever it loads; it says in words that the
 * explicit JDK Vector API path is not in use (it is an incubator module on Java 25: it needs {@code --add-modules jdk.incubator.vector} and is
 * adopted only for a kernel where the benchmark shows a gain of 1.5 times or more over the auto-vectorised loop).
 */
public final class SimdHealth {
    private SimdHealth() {
    }

    /** The state of the module: UP, with the mode as a reason-free note in {@link #mode()}. */
    public static MathHealth health() {
        return new MathHealth(MathHealth.State.UP, List.of(), Instant.now());
    }

    /** The mode in words, for logs and the health page. */
    public static String mode() {
        return "auto-vectorised scalar loops (JDK Vector API not enabled)";
    }
}
