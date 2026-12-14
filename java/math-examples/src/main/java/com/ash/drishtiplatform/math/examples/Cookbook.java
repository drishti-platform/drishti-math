/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Sorting;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.interp.Curve;
import com.ash.drishtiplatform.math.interp.Extrapolation;
import com.ash.drishtiplatform.math.interp.Interpolate;
import com.ash.drishtiplatform.math.interp.InterpolationKind;
import com.ash.drishtiplatform.math.linalg.Decompose;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.optim.MinResult;
import com.ash.drishtiplatform.math.optim.NelderMeadOptions;
import com.ash.drishtiplatform.math.optim.Optimise;
import com.ash.drishtiplatform.math.optim.RootResult;
import com.ash.drishtiplatform.math.random.Philox4x32;
import com.ash.drishtiplatform.math.sim.Simulate;
import com.ash.drishtiplatform.math.special.Special;
import com.ash.drishtiplatform.math.stats.descriptive.Bias;
import com.ash.drishtiplatform.math.stats.descriptive.Covariance;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.descriptive.QuantileRule;
import com.ash.drishtiplatform.math.stats.descriptive.Quantiles;
import com.ash.drishtiplatform.math.stats.distribution.Draws;
import com.ash.drishtiplatform.math.stats.multivariate.Pca;
import com.ash.drishtiplatform.math.stats.regression.Regression;
import com.ash.drishtiplatform.math.stats.regression.RegressionFit;
import com.ash.drishtiplatform.math.stats.robust.Robust;
import com.ash.drishtiplatform.math.stats.series.Series;
import com.ash.drishtiplatform.math.stats.sketch.Sketches;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.Arrays;

/**
 * The cookbook: short recipes, each a region shown in {@code docs/COOKBOOK.md}. {@code DocsExamplesTest} checks the page against this code and
 * against {@link #run()}.
 */
public final class Cookbook {
    private Cookbook() {
    }

    /** Runs the recipes and returns what they print. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);
        Philox4x32 gen = new Philox4x32(2026, 5);
        double[] pnlData = new double[1000]; // the profit and loss of 1000 scenarios, used by several recipes
        for (int i = 0; i < pnlData.length; i++) {
            pnlData[i] = 20_000 * gen.nextGaussian() + 2_000;
        }
        Vec pnl = Vec.of(pnlData);

        // region r01
        double[] parts = new double[2_000_000];
        Arrays.fill(parts, 0.1);
        parts[0] = 1e9; // one huge value ahead of two million small ones
        double naive = 0;
        for (double d : parts) {
            naive += d;
        }
        out.printf("01 plain loop %.4f, Reduce.sum %.4f, exact %.4f%n", naive, Reduce.sum(Vec.of(parts)), 1e9 + 1_999_999 * 0.1);
        // endregion

        // region r02
        int[] worst = Sorting.topK(pnl, 3, false);
        out.printf("02 three worst scenarios: %d (%.0f), %d (%.0f), %d (%.0f)%n", worst[0], pnl.get(worst[0]), worst[1], pnl.get(worst[1]), worst[2],
                pnl.get(worst[2]));
        // endregion

        // region r03
        out.printf("03 median %.0f, 5%% quantile %.0f (R7), %.0f (R1)%n", Quantiles.median(pnl), Quantiles.quantile(pnl, 0.05, QuantileRule.R7),
                Quantiles.quantile(pnl, 0.05, QuantileRule.R1));
        // endregion

        // region r04
        int k = (int) Math.ceil(0.01 * pnl.length());
        double smallest = 0;
        for (int i : Sorting.topK(pnl, k, false)) {
            smallest += pnl.get(i);
        }
        out.printf("04 1%% quantile %.0f (R7), mean of the %d smallest %.0f%n", Quantiles.quantile(pnl, 0.01, QuantileRule.R7), k, smallest / k);
        // endregion

        // region r05
        double[] roll = Series.rollingVariance(pnl, 20, 1);
        out.printf("05 %d windows of 20 from %d values; standard deviation of the first %.0f, of the last %.0f%n", roll.length, pnlData.length, Math.sqrt(roll[0]),
                Math.sqrt(roll[roll.length - 1]));
        // endregion

        // region r06
        double[] ew = Series.ewmaVariance(pnl, 0.94, Double.NaN);
        out.printf("06 EWMA(0.94) volatility after %d values: %.0f (plain standard deviation %.0f)%n", pnlData.length, Math.sqrt(ew[ew.length - 1]), Moments.stdDev(pnl, 1));
        // endregion

        // region r07
        double[] ab = new double[3 * 400];
        for (int i = 0; i < 400; i++) {
            double z1 = gen.nextGaussian();
            double z2 = gen.nextGaussian();
            ab[3 * i] = z1;
            ab[3 * i + 1] = 0.6 * z1 + 0.8 * z2;
            ab[3 * i + 2] = -0.3 * z1 + 0.2 * z2 + 0.9 * gen.nextGaussian();
        }
        Mat corr = Covariance.correlationMatrix(Mat.rowMajor(ab, 400, 3));
        Mat low = Decompose.cholesky(corr).l();
        out.printf("07 correlations %.3f %.3f %.3f; Cholesky first column %.3f %.3f %.3f%n", corr.get(0, 1), corr.get(0, 2), corr.get(1, 2), low.get(0, 0),
                low.get(1, 0), low.get(2, 0));
        // endregion

        // region r08
        Mat draws = Draws.multivariateNormal(new Philox4x32(8), Vec.of(0, 0, 0), low, 20_000);
        out.printf("08 sample correlation of 20000 draws, first pair %.3f (target %.3f)%n", Covariance.correlation(draws.col(0), draws.col(1)), corr.get(0, 1));
        // endregion

        // region r09
        double[] sol = Decompose.solve(Mat.ofRows(new double[] {2, 1, 1}, new double[] {1, 3, 2}, new double[] {1, 0, 0}), Vec.of(4, 5, 6));
        out.printf("09 solution %.4f %.4f %.4f%n", sol[0], sol[1], sol[2]);
        // endregion

        // region r10
        double[] xs = new double[200];
        double[] ys = new double[200];
        for (int i = 0; i < 200; i++) {
            xs[i] = i / 20.0;
            ys[i] = 3 + 0.5 * xs[i] + gen.nextGaussian();
        }
        RegressionFit line = Regression.ols(Mat.rowMajor(xs, 200, 1), Vec.of(ys), true);
        out.printf("10 intercept %.3f (se %.3f), slope %.3f (se %.3f), R squared %.3f%n", line.coefficients()[0], line.standardErrors()[0], line.coefficients()[1],
                line.standardErrors()[1], line.rSquared());
        // endregion

        // region r11
        Curve zero = Interpolate.curve(Vec.of(0.25, 1, 2, 5, 10), Vec.of(0.031, 0.034, 0.036, 0.040, 0.043), InterpolationKind.MONOTONE_CUBIC, Extrapolation.FLAT);
        out.printf("11 rate at 3 years %.5f, at 7 years %.5f, at 30 years (flat) %.5f%n", zero.value(3), zero.value(7), zero.value(30));
        // endregion

        // region r12
        RootResult breakEven = Optimise.findRoot(x -> 1000 * Math.exp(-0.05 * x) - 600, 0, 20, 1e-12);
        out.printf("12 the value falls to 600 after %.6f years (closed form %.6f), converged %b%n", breakEven.root(), Math.log(1000.0 / 600) / 0.05, breakEven.converged());
        // endregion

        // region r13
        MinResult bowl = Optimise.nelderMead(p -> Math.pow(p[0] - 1, 2) + 10 * Math.pow(p[1] + 2, 2) + 3, new double[] {0, 0}, NelderMeadOptions.defaults());
        out.printf("13 minimum %.4f at (%.4f, %.4f)%n", bowl.value(), bowl.x()[0], bowl.x()[1]);
        // endregion

        // region r14
        double[] ids = new double[200_000];
        for (int i = 0; i < ids.length; i++) {
            ids[i] = (i * 7919L) % 50_000; // 200000 trade rows over 50000 distinct ids
        }
        out.printf("14 distinct ids (HyperLogLog, precision 14): %.0f of 50000%n", Sketches.distinctCount(Span.ofArrays(ids), 14));
        // endregion

        // region r15
        double approx = Sketches.kllQuantile(Span.ofArrays(pnlData), 0.99, 200);
        int below = 0;
        for (double d : pnlData) {
            below += d <= approx ? 1 : 0;
        }
        out.printf("15 KLL 99%% quantile %.0f against exact %.0f; the sketch's value is really the %.1f%% point (rank error 0.8%% allowed)%n", approx,
                Quantiles.quantile(pnl, 0.99, QuantileRule.R7), 100.0 * below / pnlData.length);
        // endregion

        // region r16
        double[] clipped = Robust.winsorise(pnl, 0.01);
        out.printf("16 range before %.0f to %.0f, after winsorising 1%% each side %.0f to %.0f%n", Reduce.min(pnl), Reduce.max(pnl), Reduce.min(Vec.of(clipped)),
                Reduce.max(Vec.of(clipped)));
        // endregion

        // region r17
        double[] means = new double[300];
        Philox4x32 boot = new Philox4x32(17, 1);
        for (int b = 0; b < means.length; b++) {
            means[b] = Moments.mean(Vec.of(Simulate.resample(pnl, boot, pnlData.length, 1)));
        }
        out.printf("17 mean %.0f; bootstrap standard error %.0f (formula %.0f)%n", Moments.mean(pnl), Moments.stdDev(Vec.of(means), 1),
                Moments.stdDev(pnl, 1) / Math.sqrt(pnlData.length));
        // endregion

        // region r18
        out.printf("18 P(Z <= -2.326) = %.5f; the 97.5%% point is %.5f; erfc(1) = %.6f%n", Special.normalCdf(-2.326), Special.normalQuantile(0.975), Special.erfc(1));
        // endregion

        // region r19
        double[] rates = new double[300 * 3];
        for (int i = 0; i < 300; i++) {
            double level = gen.nextGaussian();
            for (int j = 0; j < 3; j++) {
                rates[3 * i + j] = level + (j - 1) * 0.3 * gen.nextGaussian();
            }
        }
        double[] share = Pca.fit(Mat.rowMajor(rates, 300, 3), false).explainedRatio();
        out.printf("19 share of variance: %.3f %.3f %.3f%n", share[0], share[1], share[2]);
        // endregion

        // region r20
        double[] skewed = new double[500];
        for (int i = 0; i < skewed.length; i++) {
            skewed[i] = Math.exp(0.8 * gen.nextGaussian());
        }
        out.printf("20 skewness %.3f (population %.3f), excess kurtosis %.3f%n", Moments.skewness(Vec.of(skewed), Bias.SAMPLE),
                Moments.skewness(Vec.of(skewed), Bias.POPULATION), Moments.excessKurtosis(Vec.of(skewed), Bias.SAMPLE));
        // endregion

        out.flush();
        return page.toString().replace("\r\n", "\n");
    }
}
