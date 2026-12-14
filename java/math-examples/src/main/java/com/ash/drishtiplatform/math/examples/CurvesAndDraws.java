/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.optim.ConstrainedResult;
import com.ash.drishtiplatform.math.optim.LmOptions;
import com.ash.drishtiplatform.math.optim.MinResult;
import com.ash.drishtiplatform.math.optim.NelderMeadOptions;
import com.ash.drishtiplatform.math.optim.Optimise;
import com.ash.drishtiplatform.math.optim.RootResult;
import com.ash.drishtiplatform.math.interp.Curve;
import com.ash.drishtiplatform.math.interp.Extrapolation;
import com.ash.drishtiplatform.math.interp.Interpolate;
import com.ash.drishtiplatform.math.interp.InterpolationKind;
import com.ash.drishtiplatform.math.interp.Surface;
import com.ash.drishtiplatform.math.sim.PathOrder;
import com.ash.drishtiplatform.math.random.Philox4x32;
import com.ash.drishtiplatform.math.sim.Simulate;
import com.ash.drishtiplatform.math.random.Sobol;
import com.ash.drishtiplatform.math.special.Special;
import com.ash.drishtiplatform.math.stats.descriptive.QuantileRule;
import com.ash.drishtiplatform.math.stats.descriptive.Quantiles;
import java.io.PrintWriter;
import java.io.StringWriter;

/**
 * Tutorial 8: curves and surfaces through supplied nodes, fitting and optimising, root finding, linear and quadratic programs, and
 * simulation (correlated factor draws, Brownian paths by the bridge, geometric Brownian motion, resampling). The code between the
 * {@code region} markers is the code shown in {@code docs/tutorials/08-curves-and-draws.md}; {@code DocsExamplesTest} checks the page
 * against it and against {@link #run()}.
 */
public final class CurvesAndDraws {
    private CurvesAndDraws() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);

        // region curve
        Vec tenor = Vec.of(0.25, 0.5, 1, 2, 5, 10, 30);
        Vec level = Vec.of(1.2, 1.5, 1.9, 2.4, 3.1, 3.4, 3.5); // supplied nodes: a curve of levels against time
        for (InterpolationKind kind : new InterpolationKind[] {InterpolationKind.LINEAR, InterpolationKind.LOG_LINEAR, InterpolationKind.NATURAL_CUBIC,
            InterpolationKind.MONOTONE_CUBIC}) {
            Curve c = Interpolate.curve(tenor, level, kind, Extrapolation.FLAT);
            out.printf("%-14s at 3.0: %.4f, at 7.5: %.4f, slope at 3.0: %.4f, area 1 to 10: %.4f%n", kind, c.value(3), c.value(7.5), c.slope(3), c.integral(1, 10));
        }
        Curve flat = Interpolate.curve(tenor, level, InterpolationKind.MONOTONE_CUBIC, Extrapolation.FLAT);
        Curve tangent = Interpolate.curve(tenor, level, InterpolationKind.LINEAR, Extrapolation.LINEAR);
        out.printf("beyond the last node (40): flat %.4f, along the last segment %.4f%n", flat.value(40), tangent.value(40));
        // endregion

        // region overshoot
        Vec stepX = Vec.of(0, 1, 2, 3, 4, 5);
        Vec stepY = Vec.of(0, 0, 0, 10, 10, 10); // a jump: the cubic spline rings, the monotone one does not
        Curve ring = Interpolate.curve(stepX, stepY, InterpolationKind.NOT_A_KNOT_CUBIC, Extrapolation.FLAT);
        Curve calm = Interpolate.curve(stepX, stepY, InterpolationKind.MONOTONE_CUBIC, Extrapolation.FLAT);
        double lowest = 0;
        double highest = 10;
        double lowestCalm = 0;
        double highestCalm = 10;
        for (double x = 0; x <= 5; x += 0.01) {
            lowest = Math.min(lowest, ring.value(x));
            highest = Math.max(highest, ring.value(x));
            lowestCalm = Math.min(lowestCalm, calm.value(x));
            highestCalm = Math.max(highestCalm, calm.value(x));
        }
        out.printf("a jump from 0 to 10: spline range %.3f to %.3f, monotone range %.3f to %.3f%n", lowest, highest, lowestCalm, highestCalm);
        // endregion

        // region surface
        Vec expiry = Vec.of(0.5, 1, 2, 5);
        Vec strike = Vec.of(80, 90, 100, 110, 120);
        double[] grid = new double[expiry.length() * strike.length()];
        for (int i = 0; i < expiry.length(); i++) {
            for (int j = 0; j < strike.length(); j++) {
                double m = (strike.get(j) - 100) / 100;
                grid[i * strike.length() + j] = 0.20 + 0.15 * m * m - 0.03 * m + 0.02 * Math.sqrt(expiry.get(i)); // a smile that rises with expiry
            }
        }
        Mat values = Mat.rowMajor(grid, expiry.length(), strike.length());
        Surface bilinear = Interpolate.surface(expiry, strike, values, InterpolationKind.LINEAR, Extrapolation.FLAT);
        Surface bicubic = Interpolate.surface(expiry, strike, values, InterpolationKind.NOT_A_KNOT_CUBIC, Extrapolation.FLAT);
        double exact = 0.20 + 0.15 * 0.0049 - 0.03 * -0.07 + 0.02 * Math.sqrt(1.5);
        out.printf("at (1.5, 93): bilinear %.5f, bicubic %.5f, formula %.5f; bicubic slope in strike %.5f%n", bilinear.value(1.5, 93), bicubic.value(1.5, 93), exact,
                bicubic.slopeY(1.5, 93));
        // endregion

        // region fit
        double[] t = new double[25];
        double[] y = new double[25];
        Philox4x32 noise = new Philox4x32(8, 1);
        for (int i = 0; i < t.length; i++) {
            t[i] = 0.2 * i;
            y[i] = 2.5 * Math.exp(-1.3 * t[i]) + 0.5 + 0.02 * noise.nextGaussian();
        }
        MinResult fit = Optimise.levenbergMarquardt((p, r) -> {
            for (int i = 0; i < t.length; i++) {
                r[i] = p[0] * Math.exp(-p[1] * t[i]) + p[2] - y[i];
            }
        }, t.length, new double[] {1, 1, 0}, LmOptions.defaults());
        out.printf("Levenberg-Marquardt: height %.3f, rate %.3f, floor %.3f (truth 2.5, 1.3, 0.5), rms residual %.4f, %d iterations%n", fit.x()[0], fit.x()[1],
                fit.x()[2], Math.sqrt(2 * fit.value() / t.length), fit.iterations());
        MinResult simplex = Optimise.nelderMead(p -> {
            double s = 0;
            for (int i = 0; i < t.length; i++) {
                double r = p[0] * Math.exp(-p[1] * t[i]) + p[2] - y[i];
                s += 0.5 * r * r;
            }
            return s;
        }, new double[] {1, 1, 0}, NelderMeadOptions.defaults());
        out.printf("Nelder-Mead reaches the same cost %.6f (against %.6f) in %d evaluations%n", simplex.value(), fit.value(), simplex.evaluations());
        // endregion

        // region roots
        Curve decay = Interpolate.curve(tenor, level, InterpolationKind.NOT_A_KNOT_CUBIC, Extrapolation.ERROR);
        RootResult when = Optimise.findRoot(x -> decay.value(x) - 3.0, 1, 10, 1e-12);
        MinResult bottom = Optimise.minimiseScalar(x -> Math.pow(decay.value(x) - 3.0, 2), 1, 10, 1e-10);
        out.printf("the curve crosses 3.0 at %.6f (%d iterations); the least distance from 3.0 is at %.4f%n", when.root(), when.iterations(), bottom.x()[0]);
        // endregion

        // region programs
        Mat covariance = Mat.ofRows(new double[] {0.040, 0.006, 0.002}, new double[] {0.006, 0.025, 0.004}, new double[] {0.002, 0.004, 0.010});
        double[] expected = {0.09, 0.06, 0.03};
        ConstrainedResult weights = Optimise.quadraticProgram(covariance, Vec.of(0, 0, 0), Mat.ofRows(new double[] {1, 1, 1}), Vec.of(1),
                Mat.ofRows(new double[] {-0.09, -0.06, -0.03}, new double[] {-1, 0, 0}, new double[] {0, -1, 0}, new double[] {0, 0, -1}), Vec.of(-0.05, 0, 0, 0));
        double expectedReturn = expected[0] * weights.x()[0] + expected[1] * weights.x()[1] + expected[2] * weights.x()[2];
        out.printf("long-only minimum variance with a 5%% target: weights %.4f %.4f %.4f, return %.4f, variance %.6f%n", weights.x()[0], weights.x()[1], weights.x()[2],
                expectedReturn, 2 * weights.value());
        ConstrainedResult mix = Optimise.linearProgram(Vec.of(-3, -2), Mat.ofRows(new double[] {1, 1}, new double[] {1, 3}, new double[] {1, 0}), Vec.of(4, 6, 3), null, null);
        out.printf("linear program: %s at (%.1f, %.1f), objective %.1f after %d pivots%n", mix.status(), mix.x()[0], mix.x()[1], mix.value(), mix.iterations());
        // endregion

        // region factors
        Mat cov = Mat.ofRows(new double[] {4, 2.4, 1.2}, new double[] {2.4, 3, 0.9}, new double[] {1.2, 0.9, 1});
        Mat loadings = Simulate.pcaLoadings(cov, 2); // two components carry most of the variance
        Mat z = Simulate.standardNormals(new Philox4x32(11, 1), 20000, 2);
        Mat draws = Simulate.factorDraws(z, Vec.of(0, 0, 0), loadings);
        double v0 = 0;
        double c01 = 0;
        for (int r = 0; r < draws.rows(); r++) {
            v0 += draws.get(r, 0) * draws.get(r, 0);
            c01 += draws.get(r, 0) * draws.get(r, 1);
        }
        out.printf("two factors: sample variance of x0 %.3f (matrix 4, factors keep %.3f), covariance of x0 and x1 %.3f (matrix 2.4)%n", v0 / draws.rows(),
                loadings.get(0, 0) * loadings.get(0, 0) + loadings.get(0, 1) * loadings.get(0, 1), c01 / draws.rows());
        // endregion

        // region paths
        Vec times = Vec.of(0.25, 0.5, 0.75, 1.0);
        int n = 1024;
        Sobol sobol = new Sobol(4, new Philox4x32(5)); // a random digital shift keeps the points off the corner of the cube
        double[] u = new double[4];
        double[] qz = new double[n * 4];
        for (int r = 0; r < n; r++) {
            sobol.next(u);
            for (int j = 0; j < 4; j++) {
                qz[r * 4 + j] = Special.normalQuantile(u[j]);
            }
        }
        Mat bridge = Simulate.geometricBrownianPaths(Mat.rowMajor(qz, n, 4), times, 100, 0.05, 0.2, PathOrder.BRIDGE);
        Mat pseudo = Simulate.geometricBrownianPaths(Simulate.standardNormals(new Philox4x32(5, 2), n, 4), times, 100, 0.05, 0.2, PathOrder.SEQUENTIAL);
        double exactMean = 100 * Math.exp(0.05);
        out.printf("E[S(1)] = %.4f: Sobol with the bridge %.4f (error %.4f), pseudo-random %.4f (error %.4f)%n", exactMean, mean(bridge, 3), Math.abs(mean(bridge, 3) - exactMean),
                mean(pseudo, 3), Math.abs(mean(pseudo, 3) - exactMean));
        Mat rate = Simulate.meanRevertingPaths(Simulate.standardNormals(new Philox4x32(6, 1), 4000, 4), times, 0.02, 1.5, Vec.of(0.03, 0.03, 0.03, 0.03), 0.01);
        out.printf("mean-reverting level after 1 year: %.4f (closed form %.4f)%n", mean(rate, 3), 0.03 + (0.02 - 0.03) * Math.exp(-1.5));
        // endregion

        // region resample
        Philox4x32 world = new Philox4x32(21, 1);
        double[] pnl = new double[500];
        for (int i = 0; i < pnl.length; i++) {
            pnl[i] = 1000 * world.nextGaussian();
        }
        Vec history = Vec.of(pnl);
        Philox4x32 resampler = new Philox4x32(21, 2);
        double[] quantiles = new double[200];
        for (int b = 0; b < quantiles.length; b++) {
            quantiles[b] = -Quantiles.quantile(Vec.of(Simulate.resample(history, resampler, pnl.length, 1)), 0.01, QuantileRule.R7);
        }
        double m = mean(Mat.rowMajor(quantiles, quantiles.length, 1), 0);
        double s = 0;
        for (double v : quantiles) {
            s += (v - m) * (v - m);
        }
        out.printf("1%% quantile of the history %.0f; over 200 resamples mean %.0f, standard error %.0f%n", -Quantiles.quantile(history, 0.01, QuantileRule.R7), m,
                Math.sqrt(s / (quantiles.length - 1)));
        // endregion
        out.flush();
        return page.toString();
    }

    private static double mean(Mat m, int col) {
        double s = 0;
        for (int r = 0; r < m.rows(); r++) {
            s += m.get(r, col);
        }
        return s / m.rows();
    }
}
