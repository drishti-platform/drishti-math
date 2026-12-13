/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.series;

import com.ash.drishtiplatform.math.core.Vec;

/**
 * A fitted GARCH(1,1) model of zero-mean returns: {@code r_t = sqrt(h_t) z_t}, {@code h_t = omega + alpha r_{t-1}^2 + beta h_{t-1}}.
 *
 * @param omega the constant, positive
 * @param alpha the weight of the last squared return, positive
 * @param beta the weight of the last variance, positive; {@code alpha + beta < 1}
 * @param logLikelihood the Gaussian log likelihood of the returns at these parameters
 * @param iterations Nelder-Mead iterations used (all restarts)
 * @param converged whether the simplex shrank below the tolerances before the iteration limit
 */
public record GarchFit(double omega, double alpha, double beta, double logLikelihood, int iterations, boolean converged) {
    /** {@code alpha + beta}: how slowly a shock to the variance dies out. */
    public double persistence() {
        return alpha + beta;
    }

    /** The long-run variance {@code omega / (1 - alpha - beta)}. */
    public double unconditionalVariance() {
        return omega / (1.0 - alpha - beta);
    }

    /**
     * The conditional variances {@code h_0 ... h_n} for the returns: {@code h_0} is the mean of the squared returns, and the last value
     * {@code h_n} is the forecast for the period after the sample.
     */
    public double[] variances(Vec returns) {
        return Garch.recursion(returns.toArray(), omega, alpha, beta, meanSquare(returns));
    }

    private static double meanSquare(Vec r) {
        double s = 0;
        for (int i = 0; i < r.length(); i++) {
            s += r.get(i) * r.get(i);
        }
        return s / r.length();
    }

    /** The forecast of the variance {@code steps} periods after the sample ({@code steps} 1 is the last value of {@link #variances}). */
    public double forecastVariance(Vec returns, int steps) {
        if (steps < 1) {
            throw new IllegalArgumentException("steps must be at least 1: " + steps);
        }
        double[] h = variances(returns);
        double v = h[h.length - 1];
        double u = unconditionalVariance();
        return u + Math.pow(alpha + beta, steps - 1) * (v - u);
    }
}
