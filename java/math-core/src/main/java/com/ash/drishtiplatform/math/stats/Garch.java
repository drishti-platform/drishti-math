/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Vec;
import java.util.Arrays;

/**
 * The GARCH(1,1) model of the variance of returns, fitted by Gaussian quasi maximum likelihood. The returns are scaled to unit mean square
 * before the search and the parameters scaled back, the constraints {@code omega > 0, alpha > 0, beta > 0, alpha + beta < 1} are met by
 * construction (the search runs on {@code ln omega}, the logit of the persistence {@code alpha + beta} and the logit of the share
 * {@code alpha / (alpha + beta)}), and the optimiser is a Nelder-Mead simplex restarted until a restart no longer improves the likelihood.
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
        double[] x = {Math.log(0.05), logit(0.95), logit(0.05 / 0.95)};
        double best = negLogLik(z, x);
        int iterations = 0;
        boolean converged = false;
        for (int restart = 0; restart < 6; restart++) {
            double[] result = new double[x.length];
            int[] info = new int[2];
            double f = simplex(z, x, restart == 0 ? 0.3 : 0.05, result, info);
            iterations += info[0];
            converged = info[1] == 1;
            boolean improved = best - f > 1e-12 * (1.0 + Math.abs(best));
            if (f <= best) {
                best = f;
                x = result;
            }
            if (!improved && restart > 0) {
                break;
            }
        }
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

    /** One Nelder-Mead run from {@code start}; the best vertex goes to {@code out}, {@code info} gets the iterations and 1 when converged. */
    private static double simplex(double[] z, double[] start, double step, double[] out, int[] info) {
        int d = start.length;
        double[][] v = new double[d + 1][];
        double[] f = new double[d + 1];
        v[0] = start.clone();
        for (int i = 1; i <= d; i++) {
            v[i] = start.clone();
            v[i][i - 1] += step;
        }
        for (int i = 0; i <= d; i++) {
            f[i] = negLogLik(z, v[i]);
        }
        int it = 0;
        boolean done = false;
        for (; it < 2000 && !done; it++) {
            Integer[] idx = new Integer[d + 1];
            for (int i = 0; i <= d; i++) {
                idx[i] = i;
            }
            final double[] ff = f;
            Arrays.sort(idx, (a, b) -> Double.compare(ff[a], ff[b]));
            double[][] nv = new double[d + 1][];
            double[] nf = new double[d + 1];
            for (int i = 0; i <= d; i++) {
                nv[i] = v[idx[i]];
                nf[i] = f[idx[i]];
            }
            v = nv;
            f = nf;
            double size = 0;
            for (int i = 1; i <= d; i++) {
                for (int j = 0; j < d; j++) {
                    size = Math.max(size, Math.abs(v[i][j] - v[0][j]));
                }
            }
            if (f[d] - f[0] <= 1e-14 * (1.0 + Math.abs(f[0])) && size <= 1e-7) {
                done = true;
                break;
            }
            double[] c = new double[d];
            for (int i = 0; i < d; i++) {
                for (int j = 0; j < d; j++) {
                    c[j] += v[i][j] / d;
                }
            }
            double[] xr = along(c, v[d], 1.0);
            double fr = negLogLik(z, xr);
            if (fr < f[0]) {
                double[] xe = along(c, v[d], 2.0);
                double fe = negLogLik(z, xe);
                if (fe < fr) {
                    v[d] = xe;
                    f[d] = fe;
                } else {
                    v[d] = xr;
                    f[d] = fr;
                }
            } else if (fr < f[d - 1]) {
                v[d] = xr;
                f[d] = fr;
            } else {
                double[] xc = fr < f[d] ? along(c, v[d], 0.5) : along(c, v[d], -0.5);
                double fc = negLogLik(z, xc);
                if (fc < Math.min(fr, f[d])) {
                    v[d] = xc;
                    f[d] = fc;
                } else {
                    for (int i = 1; i <= d; i++) {
                        for (int j = 0; j < d; j++) {
                            v[i][j] = v[0][j] + 0.5 * (v[i][j] - v[0][j]);
                        }
                        f[i] = negLogLik(z, v[i]);
                    }
                }
            }
        }
        int best = 0;
        for (int i = 1; i <= d; i++) {
            if (f[i] < f[best]) {
                best = i;
            }
        }
        System.arraycopy(v[best], 0, out, 0, d);
        info[0] = it;
        info[1] = done ? 1 : 0;
        return f[best];
    }

    /** The point {@code c + t (c - worst)}: reflection t = 1, expansion 2, outside contraction 0.5, inside contraction -0.5. */
    private static double[] along(double[] c, double[] worst, double t) {
        double[] p = new double[c.length];
        for (int j = 0; j < c.length; j++) {
            p[j] = c[j] + t * (c[j] - worst[j]);
        }
        return p;
    }
}
