/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import com.ash.drishtiplatform.math.core.Mat;

/**
 * A thin QR factorisation {@code A = Q R}.
 *
 * @param q {@code m x k} with orthonormal columns
 * @param r {@code k x n} upper triangular
 */
public record QrFactors(Mat q, Mat r) {
}
