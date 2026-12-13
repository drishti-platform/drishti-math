/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.random.Philox4x32;
import com.ash.drishtiplatform.math.stats.descriptive.Covariance;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.descriptive.Ranks;
import com.ash.drishtiplatform.math.stats.descriptive.TieRule;
import com.ash.drishtiplatform.math.stats.distribution.Distributions;
import com.ash.drishtiplatform.math.stats.robust.Robust;
import com.ash.drishtiplatform.math.stats.test.Alternative;
import com.ash.drishtiplatform.math.stats.test.HypothesisTests;
import com.ash.drishtiplatform.math.stats.test.TestResult;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.Arrays;

/**
 * Tutorial 12: ranks and rank correlation, and the hypothesis tests on a profit-and-loss series: means, distribution shape, counts and the
 * clustering of exceptions. The code between the {@code region} markers is the code shown in {@code docs/tutorials/12-ranks-and-tests.md};
 * {@code DocsExamplesTest} checks the page against it and against {@link #run()}.
 */
public final class RanksAndTests {
    private RanksAndTests() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);
        Philox4x32 gen = new Philox4x32(12, 1);

        // region ranks
        Vec v = Vec.of(30, 10, 20, 20, 40, 20);
        for (TieRule rule : TieRule.values()) {
            out.println(rule + ": " + Arrays.toString(Ranks.rank(v, rule)));
        }
        double[] x = new double[100];
        double[] y = new double[100];
        for (int i = 0; i < 100; i++) {
            x[i] = 0.05 * (i + 1);
            y[i] = Math.exp(x[i]); // a perfect monotone relation that is far from a line
        }
        y[99] = 5000; // and one wild value
        out.printf("Pearson %.4f, Spearman %.4f%n", Covariance.correlation(Vec.of(x), Vec.of(y)), Ranks.spearman(Vec.of(x), Vec.of(y)));
        // endregion

        // region means
        double[] a = new double[60];
        double[] b = new double[60];
        for (int i = 0; i < 60; i++) {
            a[i] = 0.4 + 2.0 * gen.nextGaussian(); // a desk that earns 0.4 a day on a standard deviation of 2
            b[i] = 0.0 + 3.5 * gen.nextGaussian(); // a desk with no edge and more noise
        }
        TestResult t = HypothesisTests.tTest(Vec.of(a), 0.0, Alternative.TWO_SIDED);
        out.printf("desk A: mean %.3f, t %.3f on %.0f degrees, p %.4f, rejects zero at 5%%: %b%n", Moments.mean(Vec.of(a)), t.statistic(),
                t.degreesOfFreedom(), t.pValue(), t.rejects(0.05));
        TestResult w = HypothesisTests.welchTTest(Vec.of(a), Vec.of(b), Alternative.GREATER);
        out.printf("A against B (A larger): t %.3f, %.1f degrees, p %.4f%n", w.statistic(), w.degreesOfFreedom(), w.pValue());
        // endregion

        // region shape
        double[] calm = new double[1000];
        double[] fat = new double[1000];
        for (int i = 0; i < 1000; i++) {
            calm[i] = gen.nextGaussian();
            fat[i] = Distributions.studentT(3).sample(gen) / Math.sqrt(3.0); // unit variance, heavy tails
        }
        out.printf("Jarque-Bera, normal sample: %.2f (p %.3f); Student t(3) sample: %.1f (p %.1e)%n", HypothesisTests.jarqueBera(Vec.of(calm)).statistic(),
                HypothesisTests.jarqueBera(Vec.of(calm)).pValue(), HypothesisTests.jarqueBera(Vec.of(fat)).statistic(),
                HypothesisTests.jarqueBera(Vec.of(fat)).pValue());
        out.printf("Kolmogorov-Smirnov against N(0,1): normal p %.3f, t(3) p %.1e%n",
                HypothesisTests.kolmogorovSmirnov(Vec.of(calm), Distributions.normal(0, 1)).pValue(),
                HypothesisTests.kolmogorovSmirnov(Vec.of(fat), Distributions.normal(0, 1)).pValue());
        out.printf("same distribution? calm against fat: p %.1e; calm against calm shifted by 0.3: p %.1e%n",
                HypothesisTests.kolmogorovSmirnovTwoSample(Vec.of(calm), Vec.of(fat)).pValue(),
                HypothesisTests.kolmogorovSmirnovTwoSample(Vec.of(calm), Vec.of(Arrays.stream(calm).map(d -> d + 0.3).toArray())).pValue());
        out.printf("robust spread of the t(3) sample: standard deviation %.3f, scaled MAD %.3f%n", Moments.stdDev(Vec.of(fat), 1), Robust.mad(Vec.of(fat), true));
        // endregion

        // region counts
        Vec weekday = Vec.of(61, 45, 38, 50, 66); // exceptions by weekday over a year, Monday to Friday
        Vec expect = Vec.of(52, 52, 52, 52, 52);
        TestResult c = HypothesisTests.chiSquaredGoodnessOfFit(weekday, expect, 0);
        out.printf("exceptions by weekday: chi-squared %.3f on %.0f degrees, p %.4f%n", c.statistic(), c.degreesOfFreedom(), c.pValue());
        // endregion

        // region clusters
        double[] hits = new double[500];
        for (int i = 0; i < 500; i++) {
            hits[i] = (i % 100 == 40 || i % 100 == 41 || i % 100 == 42) ? 1 : 0; // five bursts of three consecutive exceptions: 15 in 500
        }
        out.printf("%d exceptions in 500 days: Kupiec p %.4f", 15, HypothesisTests.kupiecProportionOfFailures(500, 15, 0.05).pValue());
        TestResult ind = HypothesisTests.christoffersenIndependence(Vec.of(hits));
        TestResult cc = HypothesisTests.christoffersenConditionalCoverage(Vec.of(hits), 0.05);
        out.printf("; independence LR %.2f (p %.1e); conditional coverage LR %.2f (p %.1e)%n", ind.statistic(), ind.pValue(), cc.statistic(), cc.pValue());
        // endregion

        out.flush();
        return page.toString().replace("\r\n", "\n");
    }
}
