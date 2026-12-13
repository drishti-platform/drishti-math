/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.random.Philox4x32;
import com.ash.drishtiplatform.math.stats.descriptive.CovarianceAccumulator;
import com.ash.drishtiplatform.math.stats.series.Garch;
import com.ash.drishtiplatform.math.stats.series.GarchFit;
import com.ash.drishtiplatform.math.stats.regression.Line;
import com.ash.drishtiplatform.math.stats.multivariate.Pca;
import com.ash.drishtiplatform.math.stats.multivariate.PcaResult;
import com.ash.drishtiplatform.math.stats.regression.Regression;
import com.ash.drishtiplatform.math.stats.regression.RegressionAccumulator;
import com.ash.drishtiplatform.math.stats.regression.RegressionFit;
import com.ash.drishtiplatform.math.stats.robust.Robust;
import com.ash.drishtiplatform.math.stats.series.Series;
import java.io.PrintWriter;
import java.io.StringWriter;

/**
 * Tutorial 6: regression on tall data, robust fits, principal components and time series. The code between the {@code region} markers is
 * the code shown in {@code docs/tutorials/06-tall-regression.md}; {@code DocsExamplesTest} checks the page against it and against
 * {@link #run()}.
 */
public final class TallRegression {
    private TallRegression() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);

        // region tall
        int rows = 60_000; // a stand-in for a table that does not fit: the rows are made and consumed 5000 at a time
        int chunkRows = 5_000;
        Philox4x32 gen = new Philox4x32(2026, 6);
        RegressionAccumulator whole = new RegressionAccumulator(3, true);
        RegressionAccumulator firstHalf = new RegressionAccumulator(3, true);
        RegressionAccumulator secondHalf = new RegressionAccumulator(3, true);
        double[] chunk = new double[chunkRows * 4]; // x1, x2, x3, y per row
        for (int done = 0; done < rows; done += chunkRows) {
            for (int i = 0; i < chunkRows; i++) {
                double x1 = 100 + 5 * normal(gen); // a large level: the cross-products are centred, so it costs no digits
                double x2 = normal(gen);
                double x3 = 0.5 * x1 / 100 + normal(gen);
                chunk[4 * i] = x1;
                chunk[4 * i + 1] = x2;
                chunk[4 * i + 2] = x3;
                chunk[4 * i + 3] = 3 + 0.02 * x1 - 1.5 * x2 + 0.8 * x3 + 0.5 * normal(gen);
            }
            whole.add(Vec.of(chunk));
            (done < rows / 2 ? firstHalf : secondHalf).add(Vec.of(chunk));
        }
        RegressionFit fit = whole.result();
        out.printf("%d rows, intercept %.4f (se %.4f), slopes %.4f, %.4f, %.4f%n", fit.observations(), fit.coefficients()[0], fit.standardErrors()[0],
                fit.coefficients()[1], fit.coefficients()[2], fit.coefficients()[3]);
        out.printf("R squared %.4f, residual standard error %.4f, t statistic of x2 %.1f%n", fit.rSquared(), Math.sqrt(fit.residualVariance()), fit.tStatistics()[2]);
        firstHalf.merge(secondHalf);
        out.printf("two halves merged give the same slope to 1e-12: %b%n", Math.abs(firstHalf.result().coefficients()[2] - fit.coefficients()[2]) < 1e-12);
        // endregion

        // region inmemory
        double[] sample = new double[400 * 3];
        double[] y = new double[400];
        for (int i = 0; i < 400; i++) {
            sample[3 * i] = normal(gen);
            sample[3 * i + 1] = normal(gen);
            sample[3 * i + 2] = normal(gen) + 0.9 * sample[3 * i];
            y[i] = 1 + 2 * sample[3 * i] - sample[3 * i + 1] + 0.5 * sample[3 * i + 2] + 0.3 * normal(gen);
        }
        Mat x = Mat.rowMajor(sample, 400, 3);
        RegressionFit ols = Regression.ols(x, Vec.of(y), true);
        RegressionFit ridge = Regression.ridge(x, Vec.of(y), 50.0, true);
        out.printf("OLS   slopes %.4f %.4f %.4f%n", ols.coefficients()[1], ols.coefficients()[2], ols.coefficients()[3]);
        out.printf("ridge slopes %.4f %.4f %.4f (shrunk towards zero, intercept not penalised)%n", ridge.coefficients()[1], ridge.coefficients()[2], ridge.coefficients()[3]);
        // endregion

        // region robust
        double[] dirty = y.clone();
        for (int i = 0; i < 20; i++) {
            dirty[i] += 40; // five percent of the responses are wrong by a large amount
        }
        RegressionFit olsDirty = Regression.ols(x, Vec.of(dirty), true);
        RegressionFit huber = Regression.huber(x, Vec.of(dirty), 1.345, true);
        out.printf("true intercept 1, slope 2: OLS %.3f, %.3f; Huber %.3f, %.3f%n", olsDirty.coefficients()[0], olsDirty.coefficients()[1],
                huber.coefficients()[0], huber.coefficients()[1]);
        double[] line = new double[200];
        double[] t = new double[200];
        for (int i = 0; i < 200; i++) {
            t[i] = i * 0.05;
            line[i] = 4 + 1.5 * t[i] + 0.2 * normal(gen) + (i % 10 == 0 ? 25 : 0);
        }
        Line ts = Robust.theilSen(Vec.of(t), Vec.of(line));
        RegressionFit olsLine = Regression.ols(Mat.rowMajor(t, 200, 1), Vec.of(line), true);
        out.printf("slope (true 1.5): Theil-Sen %.3f, OLS %.3f; scaled median absolute deviation of the data %.3f%n", ts.slope(), olsLine.coefficients()[1],
                Robust.mad(Vec.of(line), true));
        out.printf("mean %.3f, 10%% trimmed mean %.3f, Huber location %.3f of the same values%n", com.ash.drishtiplatform.math.stats.descriptive.Moments.mean(Vec.of(line)),
                Robust.trimmedMean(Vec.of(line), 0.1), Robust.huberLocation(Vec.of(line), 1.345));
        // endregion

        // region pca
        int n = 5000;
        double[] data = new double[n * 4];
        for (int i = 0; i < n; i++) {
            double level = normal(gen);
            double slope = 0.4 * normal(gen);
            for (int j = 0; j < 4; j++) { // four rates driven by a level and a slope factor, plus noise
                data[4 * i + j] = 0.03 + 0.01 * level + 0.004 * slope * (j - 1.5) + 0.0005 * normal(gen);
            }
        }
        Mat rates = Mat.rowMajor(data, n, 4);
        PcaResult pca = Pca.fit(rates, false);
        out.printf("explained: %.3f %.3f %.3f %.3f; two components carry %.4f%n", pca.explainedRatio()[0], pca.explainedRatio()[1], pca.explainedRatio()[2],
                pca.explainedRatio()[3], pca.explainedRatio()[0] + pca.explainedRatio()[1]);
        out.printf("first component %.3f %.3f %.3f %.3f (a parallel shift)%n", pca.components().get(0, 0), pca.components().get(1, 0), pca.components().get(2, 0),
                pca.components().get(3, 0));
        CovarianceAccumulator acc = new CovarianceAccumulator(4);
        acc.add(Span.ofArrays(data)); // the same analysis from streamed cross-products
        out.printf("same first variance from the covariance summary: %b%n", Math.abs(Pca.ofCovariance(acc.result(), false).variances()[0] - pca.variances()[0]) < 1e-12);
        // endregion

        // region series
        int days = 1500;
        double[] ret = new double[days];
        double h = 0.0001 / (1 - 0.1 - 0.85);
        for (int i = 0; i < days; i++) {
            ret[i] = Math.sqrt(h) * normal(gen);
            h = 0.0001 + 0.1 * ret[i] * ret[i] + 0.85 * h;
        }
        double[] sq = new double[days];
        for (int i = 0; i < days; i++) {
            sq[i] = ret[i] * ret[i];
        }
        out.printf("autocorrelation at lag 1: returns %.3f, squared returns %.3f%n", Series.autocorrelation(Vec.of(ret), 1)[1], Series.autocorrelation(Vec.of(sq), 1)[1]);
        GarchFit g = Garch.fit(Vec.of(ret));
        out.printf("GARCH(1,1): alpha %.3f, beta %.3f, persistence %.3f, long-run volatility %.4f (true 0.0447), converged %b%n", g.alpha(), g.beta(),
                g.persistence(), Math.sqrt(g.unconditionalVariance()), g.converged());
        double[] ewma = Series.ewmaVariance(Vec.of(ret), 0.94, Double.NaN);
        double[] garchVar = g.variances(Vec.of(ret));
        out.printf("next-day volatility: GARCH %.4f, EWMA(0.94) %.4f%n", Math.sqrt(garchVar[days]), Math.sqrt(ewma[days]));
        // endregion

        out.flush();
        return page.toString().replace("\r\n", "\n");
    }

    private static double normal(Philox4x32 g) {
        double u1 = 1.0 - g.nextDouble();
        return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * g.nextDouble());
    }
}
