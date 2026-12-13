/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
/**
 * Element-wise kernels over {@code double[]} written as plain counted loops, which the JIT turns into SIMD code without any flag: no
 * {@code --enable-preview}, no {@code --add-modules jdk.incubator.vector}. Every kernel has a scalar twin in the tests and gives the same bits
 * (one rounding per operation, no fused multiply-add, no reordering). Reductions are not here: their order is the library's pairwise order.
 */
package com.ash.drishtiplatform.math.simd;
