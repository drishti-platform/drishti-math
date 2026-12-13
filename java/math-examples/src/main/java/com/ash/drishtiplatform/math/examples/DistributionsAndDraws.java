/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.linalg.Decompose;
import com.ash.drishtiplatform.math.random.Philox4x32;
import com.ash.drishtiplatform.math.random.Sobol;
import com.ash.drishtiplatform.math.random.Xoshiro256PlusPlus;
import com.ash.drishtiplatform.math.stats.test.Alternative;
import com.ash.drishtiplatform.math.stats.descriptive.Covariance;
import com.ash.drishtiplatform.math.stats.distribution.Distribution;
import com.ash.drishtiplatform.math.stats.distribution.Distributions;
import com.ash.drishtiplatform.math.stats.distribution.Draws;
import com.ash.drishtiplatform.math.stats.test.HypothesisTests;
import com.ash.drishtiplatform.math.special.Special;
import com.ash.drishtiplatform.math.stats.test.TestResult;
import java.io.PrintWriter;
import java.io.StringWriter;

/**
 * Tutorial 5: special functions, distributions, reproducible random streams, Sobol points, correlated draws and tests. The code between
 * the {@code region} markers is the code shown in {@code docs/tutorials/05-distributions-and-draws.md}; {@code DocsExamplesTest} checks the
 * page against it and against {@link #run()}.
 */
public final class DistributionsAndDraws {
    private DistributionsAndDraws() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);

        // region special
        out.printf("Gamma(1/2) = %.12f (sqrt(pi) = %.12f)%n", Special.gamma(0.5), Math.sqrt(Math.PI));
        out.printf("erfc(5) = %.6e, 1 - erf(5) = %.6e (the second has lost its digits)%n", Special.erfc(5), 1 - Special.erf(5));
        out.printf("99%% and 99.9%% normal quantiles: %.6f and %.6f%n", Special.normalQuantile(0.99), Special.normalQuantile(0.999));
        out.printf("P(chi-squared with 10 degrees of freedom > 18.307) = %.6f%n", Special.regularizedGammaQ(5, 18.307 / 2));
        // endregion

        // region distributions
        Distribution t4 = Distributions.studentT(4);
        Distribution normal = Distributions.normal(0, 1);
        out.printf("99.9%% quantile: normal %.4f, Student t(4) %.4f, ratio %.3f%n", normal.quantile(0.999), t4.quantile(0.999),
                t4.quantile(0.999) / normal.quantile(0.999));
        Distribution tail = Distributions.gpd(0, 0.8, 0.25); // excesses over a threshold, heavy tail
        out.printf("generalised Pareto (xi = 0.25): 99%% excess %.4f, mean %.4f, P(excess > 10) = %.5f%n", tail.quantile(0.99), tail.mean(), tail.survival(10));
        Distribution breaks = Distributions.binomial(250, 0.01);
        out.printf("exceptions in 250 days at a 99%% VaR: mean %.2f, P(5 or more) = %.4f, 95%% limit %.0f%n", breaks.mean(), breaks.survival(4), breaks.quantile(0.95));
        // endregion

        // region streams
        Philox4x32 left = new Philox4x32(2026, 0);
        Philox4x32 right = left.stream(1);
        long a = left.nextLong();
        long b = right.nextLong();
        Philox4x32 again = new Philox4x32(2026, 0);
        again.seek(0);
        out.printf("stream 0 and 1 differ: %b; stream 0 repeats: %b%n", a != b, again.nextLong() == a);
        Philox4x32 third = new Philox4x32(2026, 0);
        third.seek(1_000_000); // constant time, no draws are made on the way
        out.printf("the millionth number of stream 0 is available at once: %b%n", third.nextLong() != 0);
        Xoshiro256PlusPlus lane = new Xoshiro256PlusPlus(7);
        Xoshiro256PlusPlus lane2 = lane.nextStream(); // 2^128 numbers apart, no overlap
        out.printf("two xoshiro lanes start differently: %b%n", lane.nextLong() != lane2.nextLong());
        // endregion

        // region sobol
        int dim = 6;
        int n = 1 << 14;
        Sobol sobol = new Sobol(dim);
        double[] point = new double[dim];
        double qmc = 0;
        for (int i = 0; i < n; i++) {
            sobol.next(point);
            qmc += integrand(point);
        }
        Philox4x32 pseudo = new Philox4x32(5);
        double mc = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < dim; j++) {
                point[j] = pseudo.nextDouble();
            }
            mc += integrand(point);
        }
        out.printf("integral (true value 1): Sobol %.4f, pseudo-random %.4f, Monte Carlo standard error %.4f%n", qmc / n, mc / n,
                Math.sqrt(Math.pow(Math.PI * Math.PI / 8, dim) - 1) / Math.sqrt(n));
        // endregion

        // region correlated
        Mat cov = Mat.ofRows(new double[] {0.04, 0.018}, new double[] {0.018, 0.09}); // volatilities 20% and 30%, correlation 0.3
        Mat l = Decompose.cholesky(cov).l();
        Mat draws = Draws.multivariateNormal(new Philox4x32(11), Vec.of(0, 0), l, 50_000);
        Mat sample = Covariance.correlationMatrix(draws);
        out.printf("50000 correlated draws: sample correlation %.3f (target 0.300)%n", sample.get(0, 1));
        Mat fat = Draws.multivariateT(new Philox4x32(12), Vec.of(0, 0), l, 4, 50_000);
        out.printf("same with 4 degrees of freedom: sample correlation %.3f, largest move %.2f against %.2f for normal draws%n",
                Covariance.correlationMatrix(fat).get(0, 1), maxAbs(fat.col(1)), maxAbs(draws.col(1)));
        // endregion

        // region tests
        double[] pnl = new double[2000];
        Distribution fatTail = Distributions.studentT(3);
        Philox4x32 gen = new Philox4x32(99);
        for (int i = 0; i < pnl.length; i++) {
            pnl[i] = fatTail.sample(gen);
        }
        TestResult ks = HypothesisTests.kolmogorovSmirnov(Vec.of(pnl), normal);
        TestResult jb = HypothesisTests.jarqueBera(Vec.of(pnl));
        out.printf("t(3) draws against the normal distribution: KS p = %.2e, Jarque-Bera p = %.2e%n", ks.pValue(), jb.pValue());
        TestResult kupiec = HypothesisTests.kupiecProportionOfFailures(250, 8, 0.01);
        out.printf("8 exceptions in 250 days at 99%%: LR %.3f, p %.4f, rejected at 5%%: %b%n", kupiec.statistic(), kupiec.pValue(), kupiec.rejects(0.05));
        TestResult t = HypothesisTests.tTest(Vec.of(pnl), 0, Alternative.TWO_SIDED);
        out.printf("mean of the draws against 0: t = %.3f with %.0f degrees of freedom, p = %.3f%n", t.statistic(), t.degreesOfFreedom(), t.pValue());
        // endregion

        out.flush();
        return page.toString().replace("\r\n", "\n");
    }

    private static double integrand(double[] x) {
        double f = 1;
        for (double v : x) {
            f *= Math.PI / 2 * Math.sin(Math.PI * v);
        }
        return f;
    }

    private static double maxAbs(Vec v) {
        double m = 0;
        for (int i = 0; i < v.length(); i++) {
            m = Math.max(m, Math.abs(v.get(i)));
        }
        return m;
    }
}
