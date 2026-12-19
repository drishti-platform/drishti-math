/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
/**
 * PREVIEW (i12): kernels on the JDK Vector API ({@code jdk.incubator.vector}, still an incubator module on Java 25). The module is optional:
 * it needs {@code --add-modules jdk.incubator.vector} at compile and run time, the JVM then prints {@code WARNING: Using incubator modules}, and
 * nothing in the library, the server or a launcher calls it yet (the wiring under the host's mapped matrices, behind a setting, is i13).
 * Every kernel has a scalar twin with the same order of operations and gives the same bits; only element-wise kernels are here (a kernel that
 * changes a summation order would change published figures and is not added without an approved re-baseline).
 */
package com.ash.drishtiplatform.math.simd.vector;
