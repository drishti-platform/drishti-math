/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.series;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.optim.MinResult;
import com.ash.drishtiplatform.math.optim.NelderMeadOptions;
import com.ash.drishtiplatform.math.optim.Optimise;

/**
 * The GARCH(1,1) model of the variance of returns, fitted by Gaussian quasi maximum likelihood. The returns are scaled to unit mean square
 * before the search and the parameters scaled back, the constraints {@code omega > 0, alpha > 0, beta > 0, alpha + beta < 1} are met by
 * construction (the search runs on {@code ln omega}, the logit of the persistence {@code alpha + beta} and the logit of the share
 * {@code alpha / (alpha + beta)}), and the optimiser is {@link Optimise#nelderMead} (a simplex restarted until a restart no longer improves the likelihood).
 */
public final class Garch {
    private static final double LOG_2PI = Math.log(2 * Math.PI);

    private Garch() {
    }

    /**
     * Fits GARCH(1,1) to zero-mean returns (subtract a mean first if the series has one): maximises
     * {@code -1/2 sum (ln 2 pi + ln h_t + r_t^2 / h_t)} with {@code h_0} the mean square of the returns. At least 50 returns are needed. The
     * likelihood is flat along the ridge of constant persistence, so the parameters are accurate to about the standard error of the
     * estimator (0.01 for 2000 returns) rather than to the optimiser's tolerance; the log likelihood is accurate to 1e-9 relative (it is flat at the optimum).
     */
    @MathFunction(family = "Garch", since = "0.1.0", complexity = "O(n) per likelihood evaluation, 300 to 1500 evaluations; O(n) memory",
            accuracy = "log likelihood within 1e-6 absolute of scipy's optimum on the table series; the parameters recover the generating ones within three standard errors on 50000 simulated returns")
    public static GarchFit fit(Vec returns) {
        int n = returns.length();
        if (n < 50) {
            throw new MathException("a GARCH fit needs at least 50 returns, there are " + n);
        }
        double[] r = returns.toArray();
        double ms = 0;
        for (double v : r) {
            if (!Double.isFinite(v)) {
                throw new IllegalArgumentException("the returns must be finite");
            }
            ms += v * v;
        }
        ms /= n;
        if (!(ms > 0)) {
            throw new MathException("all returns are zero: there is no variance to model");
        }
        double sd = Math.sqrt(ms);
        double[] z = new double[n];
        for (int i = 0; i < n; i++) {
            z[i] = r[i] / sd;
        }
        final double[] zs = z;
        MinResult m = Optimise.nelderMead(v -> negLogLik(zs, v), new double[] {Math.log(0.05), logit(0.95), logit(0.05 / 0.95)},
                new NelderMeadOptions(0.3, 0.05, 1e-14, 1e-7, 2000, 6));
        double best = m.value();
        double[] x = m.x();
        int iterations = m.iterations();
        boolean converged = m.converged();
        double[] q = params(x);
        double ll = -best - n * Math.log(sd);
        return new GarchFit(q[0] * ms, q[1], q[2], ll, iterations, converged);
    }

    /** The variances {@code h_0 ... h_n} by the recursion from {@code h_0}. */
    static double[] recursion(double[] r, double omega, double alpha, double beta, double h0) {
        double[] h = new double[r.length + 1];
        h[0] = h0;
        for (int t = 0; t < r.length; t++) {
            h[t + 1] = omega + alpha * r[t] * r[t] + beta * h[t];
        }
        return h;
    }

    private static double logit(double p) {
        return Math.log(p / (1.0 - p));
    }

    private static double logistic(double v) {
        return 1.0 / (1.0 + Math.exp(-v));
    }

    private static double[] params(double[] x) {
        double persistence = logistic(x[1]);
        double share = logistic(x[2]);
        return new double[] {Math.exp(x[0]), persistence * share, persistence * (1.0 - share)};
    }

    /** The negative log likelihood of the (unit-scaled) returns, with {@code h_0 = 1}; the likelihood of the original scale differs by {@code n ln sd}. */
    private static double negLogLik(double[] z, double[] x) {
        double[] q = params(x);
        double h = 1.0;
        double s = 0;
        for (double v : z) {
            s += LOG_2PI + Math.log(h) + v * v / h;
            h = q[0] + q[1] * v * v + q[2] * h;
        }
        return 0.5 * s;
    }
}
