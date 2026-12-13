/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import com.ash.drishtiplatform.math.core.Mat;

/**
 * An LU factorisation {@code P A = L U}.
 *
 * @param packed      L (below the diagonal, unit diagonal implied) and U (on and above it), row-major
 * @param permutation row {@code i} of the permuted matrix is row {@code permutation[i]} of A
 * @param singular    true when a pivot is exactly zero
 */
public record LuFactors(Mat packed, int[] permutation, boolean singular) {
}
