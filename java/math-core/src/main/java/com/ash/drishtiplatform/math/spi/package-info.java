/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
/**
 * The provider seam: the {@code MathProvider} and {@code LinearAlgebraProvider} contracts that a native implementation can fulfil, the {@code LinearAlgebra} kernels and their factor records, the native registry entry ({@code NativeInfo}), the pure-Java {@code JavaProvider} that is
 * always present, the health report, and the {@code DrishtiMath} entry point that selects and describes the providers. It depends only on
 * {@code core}.
 */
package com.ash.drishtiplatform.math.spi;
