/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

import com.ash.drishtiplatform.math.core.Mat;

/**
 * The state of a covariance computation read out: the number of observations, the mean of each variable and the matrix of centred
 * cross-products {@code sum (x_i - mean_i)(x_j - mean_j)}. Dividing by {@code n - ddof} gives the covariance matrix.
 *
 * @param count number of observations (rows)
 * @param mean mean of each variable
 * @param comoment the {@code p x p} symmetric matrix of centred cross-products
 */
public record CovarianceSummary(long count, double[] mean, Mat comoment) {
    /** The covariance matrix with divisor {@code n - ddof}; every entry NaN when {@code n <= ddof}. */
    public Mat covariance(int ddof) {
        int p = mean.length;
        double[] out = new double[p * p];
        double div = count - ddof;
        for (int i = 0; i < p; i++) {
            for (int j = 0; j < p; j++) {
                out[i * p + j] = div > 0 ? comoment.get(i, j) / div : Double.NaN;
            }
        }
        return Mat.rowMajor(out, p, p);
    }

    /** The correlation matrix: unit diagonal (NaN row and column for a constant variable), entries clamped to [-1, 1]. */
    public Mat correlation() {
        int p = mean.length;
        double[] out = new double[p * p];
        for (int i = 0; i < p; i++) {
            for (int j = 0; j < p; j++) {
                if (i == j) {
                    out[i * p + j] = comoment.get(i, i) > 0 ? 1.0 : Double.NaN;
                } else {
                    double r = comoment.get(i, j) / Math.sqrt(comoment.get(i, i) * comoment.get(j, j));
                    out[i * p + j] = Math.max(-1.0, Math.min(1.0, r));
                }
            }
        }
        return Mat.rowMajor(out, p, p);
    }
}
