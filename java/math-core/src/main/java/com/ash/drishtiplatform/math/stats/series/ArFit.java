/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.series;

import com.ash.drishtiplatform.math.core.Vec;

/**
 * An autoregression {@code x_t - mean = phi_1 (x_{t-1} - mean) + ... + phi_p (x_{t-p} - mean) + e_t}.
 *
 * @param mean the mean of the series
 * @param phi the coefficients {@code phi_1 ... phi_p}
 * @param noiseVariance the variance of the innovations {@code e_t}
 */
public record ArFit(double mean, double[] phi, double noiseVariance) {
    /** The next {@code steps} values after {@code history}, each forecast from the ones before it (at least {@code order} values of history are needed). */
    public double[] forecast(Vec history, int steps) {
        int p = phi.length;
        int n = history.length();
        if (n < p || steps < 0) {
            throw new IllegalArgumentException("the history has " + n + " values, the model needs " + p + ", steps " + steps);
        }
        double[] z = new double[p + steps];
        for (int i = 0; i < p; i++) {
            z[i] = history.get(n - p + i) - mean;
        }
        for (int t = 0; t < steps; t++) {
            double f = 0;
            for (int j = 1; j <= p; j++) {
                f += phi[j - 1] * z[p + t - j];
            }
            z[p + t] = f;
        }
        double[] out = new double[steps];
        for (int t = 0; t < steps; t++) {
            out[t] = mean + z[p + t];
        }
        return out;
    }
}
