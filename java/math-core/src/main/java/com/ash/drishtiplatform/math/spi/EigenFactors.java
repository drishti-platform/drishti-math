/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import com.ash.drishtiplatform.math.core.Mat;

/**
 * The eigen decomposition {@code A = V diag(w) V^T} of a symmetric matrix.
 *
 * @param values  the eigenvalues, ascending
 * @param vectors the eigenvectors as the columns of an {@code n x n} matrix, in the order of the values
 */
public record EigenFactors(double[] values, Mat vectors) {
}
