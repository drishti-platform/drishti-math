/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.regression;

import com.ash.drishtiplatform.math.stats.distribution.Distribution;
import com.ash.drishtiplatform.math.stats.distribution.Distributions;

/** Package-private: turns coefficients, the diagonal of {@code (X'X)^-1} and the sums of squares into a {@link RegressionFit}. */
final class RegressionStats {
    private RegressionStats() {
    }

    static RegressionFit build(double[] beta, double[] invDiag, double sse, double sst, long n, double df, int k, boolean intercept) {
        double sigma2 = sse / df;
        double[] se = new double[k];
        double[] t = new double[k];
        double[] p = new double[k];
        Distribution dist = df > 0 ? Distributions.studentT(df) : null;
        for (int j = 0; j < k; j++) {
            se[j] = invDiag == null ? Double.NaN : Math.sqrt(sigma2 * invDiag[j]);
            t[j] = beta[j] / se[j];
            p[j] = dist == null || Double.isNaN(t[j]) ? Double.NaN : 2.0 * dist.survival(Math.abs(t[j]));
        }
        double r2 = sst > 0 ? 1.0 - sse / sst : Double.NaN;
        double adj = r2 == r2 ? 1.0 - (1.0 - r2) * (intercept ? (n - 1.0) : (double) n) / df : Double.NaN;
        return new RegressionFit(beta, se, t, p, r2, adj, sigma2, n, df, intercept);
    }

    /** The diagonal of {@code (R'R)^-1 = R^-1 R^-T} for the upper triangular k x k block {@code r} (row-major with row length {@code ld}). */
    static double[] invDiagOfRtR(double[] r, int ld, int k) {
        double[][] inv = new double[k][k];
        for (int j = 0; j < k; j++) {
            for (int i = j; i >= 0; i--) {
                double s = i == j ? 1.0 : 0.0;
                for (int m = i + 1; m <= j; m++) {
                    s -= r[i * ld + m] * inv[m][j];
                }
                inv[i][j] = s / r[i * ld + i];
            }
        }
        double[] d = new double[k];
        for (int i = 0; i < k; i++) {
            double s = 0;
            for (int j = i; j < k; j++) {
                s += inv[i][j] * inv[i][j];
            }
            d[i] = s;
        }
        return d;
    }
}
