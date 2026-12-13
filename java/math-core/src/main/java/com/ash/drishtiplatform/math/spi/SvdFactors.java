/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import com.ash.drishtiplatform.math.core.Mat;

/**
 * The thin singular value decomposition {@code A = U diag(s) V^T}.
 *
 * @param values the singular values, descending, non-negative
 * @param u      {@code m x k}
 * @param v      {@code n x k} (V, not its transpose)
 */
public record SvdFactors(double[] values, Mat u, Mat v) {
}
