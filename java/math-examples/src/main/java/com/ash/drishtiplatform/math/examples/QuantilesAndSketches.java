/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.stats.descriptive.Bias;
import com.ash.drishtiplatform.math.stats.descriptive.Covariance;
import com.ash.drishtiplatform.math.stats.sketch.HeavyHitter;
import com.ash.drishtiplatform.math.stats.sketch.HyperLogLog;
import com.ash.drishtiplatform.math.stats.sketch.KllSketch;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.descriptive.MomentsAccumulator;
import com.ash.drishtiplatform.math.stats.descriptive.QuantileRule;
import com.ash.drishtiplatform.math.stats.descriptive.Quantiles;
import com.ash.drishtiplatform.math.stats.sketch.Sketches;
import com.ash.drishtiplatform.math.stats.descriptive.Summary;
import com.ash.drishtiplatform.math.stats.sketch.TDigest;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.Arrays;
import java.util.SplittableRandom;

/**
 * Tutorial 4: descriptive statistics, the nine quantile rules, exact quantiles of a chunked span, covariance, and the sketches. The code
 * between the {@code region} markers is the code shown in {@code docs/tutorials/04-quantiles-and-sketches.md}; {@code DocsExamplesTest}
 * checks the page against it and against {@link #run()}.
 */
public final class QuantilesAndSketches {
    private QuantilesAndSketches() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);

        // region rules
        double[] pnl = new double[100];
        for (int i = 0; i < 100; i++) {
            pnl[i] = (i * 37) % 100 - 50; // a shuffled set of the numbers -50 .. 49
        }
        Vec scenarios = Vec.of(pnl);
        for (QuantileRule rule : new QuantileRule[] {QuantileRule.R1, QuantileRule.R6, QuantileRule.R7, QuantileRule.R8}) {
            out.printf("5%% quantile under %s: %.4f%n", rule, Quantiles.quantile(scenarios, 0.05, rule));
        }
        double[] tails = Quantiles.quantiles(scenarios, new double[] {0.01, 0.99}, QuantileRule.R7);
        out.printf("median %.1f, 1%% and 99%% under R7: %.2f and %.2f%n", Quantiles.median(scenarios), tails[0], tails[1]);
        // endregion

        // region span
        double[] big = new double[30_000];
        SplittableRandom rnd = new SplittableRandom(2026);
        for (int i = 0; i < big.length; i++) {
            big[i] = Math.sqrt(-2 * Math.log(1 - rnd.nextDouble())) * Math.cos(2 * Math.PI * rnd.nextDouble());
        }
        Span chunks = Span.ofArrays(Arrays.copyOfRange(big, 0, 11_111), Arrays.copyOfRange(big, 11_111, 20_000), Arrays.copyOfRange(big, 20_000, big.length));
        double exactSpan = Quantiles.quantileOfSpan(chunks, 0.99, QuantileRule.R7);
        double exactVec = Quantiles.quantile(Vec.of(big), 0.99, QuantileRule.R7);
        out.printf("99%% quantile of 30000 values in 3 chunks: %.6f, same bits as one vector: %b%n", exactSpan, exactSpan == exactVec);
        // endregion

        // region moments
        Summary s = Moments.summary(Vec.of(big));
        out.printf("n %d, mean %.4f, sd %.4f, skewness %.4f, excess kurtosis %.4f%n", s.count(), s.mean(), s.sampleStdDev(), s.sampleSkewness(),
                s.sampleExcessKurtosis());
        MomentsAccumulator left = new MomentsAccumulator();
        MomentsAccumulator right = new MomentsAccumulator();
        left.add(Vec.of(Arrays.copyOfRange(big, 0, 12_345)));
        right.add(Vec.of(Arrays.copyOfRange(big, 12_345, big.length)));
        left.merge(right);
        out.printf("two halves merged: sd %.4f, skewness %.4f (Bias.%s form)%n", left.result().sampleStdDev(), left.result().sampleSkewness(), Bias.SAMPLE);
        // endregion

        // region covariance
        Mat data = Mat.ofRows(new double[] {1, 2, 9}, new double[] {2, 4, 7}, new double[] {3, 6.5, 8}, new double[] {4, 8, 4}, new double[] {5, 10.5, 2});
        Mat cov = Covariance.covarianceMatrix(data, 1);
        Mat cor = Covariance.correlationMatrix(data);
        out.printf("cov(0,1) = %.4f, cov(0,0) = %.4f%n", cov.get(0, 1), cov.get(0, 0));
        out.printf("corr(0,1) = %.4f, corr(0,2) = %.4f, corr(1,2) = %.4f%n", cor.get(0, 1), cor.get(0, 2), cor.get(1, 2));
        // endregion

        // region sketches
        KllSketch kll = new KllSketch(200);
        kll.update(chunks);
        TDigest digest = new TDigest(100);
        digest.update(chunks);
        out.printf("kept %d of %d values; KLL median %.4f, t-digest median %.4f, KLL 99%% %.4f, t-digest 99%% %.4f, exact 99%% %.4f%n", kll.retained(),
                kll.count(), kll.quantile(0.5), digest.quantile(0.5), kll.quantile(0.99), digest.quantile(0.99), exactVec);
        double[] ids = new double[50_000];
        for (int i = 0; i < ids.length; i++) {
            ids[i] = i % 7_000; // 7000 distinct values, each seen 7 or 8 times
        }
        HyperLogLog hll = new HyperLogLog(14);
        hll.add(Span.ofArrays(ids));
        out.printf("distinct values: about %.0f (true 7000, standard error %.2f%%)%n", hll.estimate(), 100 * hll.standardError());
        double[] skew = new double[10_000];
        for (int i = 0; i < skew.length; i++) {
            skew[i] = i % 4 == 0 ? 1 : i % 4 == 1 ? 2 : 100 + (i % 977); // 1 and 2 are each a quarter of the data
        }
        HeavyHitter[] top = Sketches.heavyHitters(Span.ofArrays(skew), 20);
        out.println("most frequent: " + top[0].itemAsDouble() + " x " + top[0].count() + ", then " + top[1].itemAsDouble() + " x " + top[1].count()
                + " (error at most " + top[0].maxError() + ")");
        // endregion

        out.flush();
        return page.toString().replace("\r\n", "\n");
    }
}
