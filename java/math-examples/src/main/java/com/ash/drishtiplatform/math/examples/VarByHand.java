/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.quant.aggregate.Aggregate;
import com.ash.drishtiplatform.math.quant.backtest.Backtest;
import com.ash.drishtiplatform.math.quant.backtest.BacktestResult;
import com.ash.drishtiplatform.math.quant.risk.ParametricVar;
import com.ash.drishtiplatform.math.quant.risk.TailRule;
import com.ash.drishtiplatform.math.quant.risk.Var;
import com.ash.drishtiplatform.math.quant.risk.VarRule;
import com.ash.drishtiplatform.math.random.Philox4x32;
import com.ash.drishtiplatform.math.stats.descriptive.Bias;
import com.ash.drishtiplatform.math.stats.distribution.Distribution;
import com.ash.drishtiplatform.math.stats.distribution.Distributions;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.series.Series;
import java.io.PrintWriter;
import java.io.StringWriter;

/**
 * Tutorial 7: value-at-risk and expected shortfall by hand and by the library, components, weighted and filtered scenarios, the normal and
 * Student forms, a backtest and correlation aggregation. The code between the {@code region} markers is the code shown in
 * {@code docs/tutorials/07-var-by-hand.md}; {@code DocsExamplesTest} checks the page against it and against {@link #run()}.
 */
public final class VarByHand {
    private VarByHand() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);

        // region hand
        double[] twenty = new double[20];
        for (int i = 0; i < 20; i++) {
            twenty[i] = (i * 7 % 20) - 10.0; // the profit and loss -10, -9, ..., 9 in a scrambled order
        }
        Vec small = Vec.of(twenty);
        out.printf("90%%: tail of %.1f scenarios, VaR %.1f, ES %.2f%n", 20 * (1 - 0.9), Var.valueAtRisk(small, 0.9, VarRule.KTH_WORST),
                Var.expectedShortfall(small, 0.9, TailRule.FRACTIONAL));
        out.printf("87.5%%: tail of 2.5 scenarios, VaR kth-worst %.1f, interpolated %.1f, ES worst-k %.4f, fractional %.4f%n",
                Var.valueAtRisk(small, 0.875, VarRule.KTH_WORST), Var.valueAtRisk(small, 0.875, VarRule.INTERPOLATED),
                Var.expectedShortfall(small, 0.875, TailRule.WORST_K), Var.expectedShortfall(small, 0.875, TailRule.FRACTIONAL));
        // endregion

        // region book
        int scenarios = 509;
        int positions = 5;
        double[] size = {40_000, 25_000, 15_000, 30_000, 10_000}; // the daily standard deviation of each position
        Distribution normal = Distributions.normal(0, 1);
        Philox4x32 gen = new Philox4x32(2026, 7);
        double[] book = new double[scenarios * positions];
        for (int s = 0; s < scenarios; s++) {
            double market = normal.sample(gen);
            for (int j = 0; j < positions; j++) {
                double beta = j == 3 ? -0.5 : 0.8; // position 3 is a hedge
                book[s * positions + j] = size[j] * (beta * market + 0.6 * normal.sample(gen));
            }
        }
        Mat pnl = Mat.rowMajor(book, scenarios, positions);
        double[] total = new double[scenarios];
        for (int s = 0; s < scenarios; s++) {
            total[s] = Reduce.sum(pnl.row(s));
        }
        Vec portfolio = Vec.of(total);
        double var = Var.valueAtRisk(portfolio, 0.99, VarRule.INTERPOLATED);
        double es = Var.expectedShortfall(portfolio, 0.99, TailRule.FRACTIONAL);
        out.printf("%d scenarios: tail %.2f, 99%% VaR %.0f (kth-worst %.0f), 99%% ES %.0f%n", scenarios, scenarios * 0.01, var,
                Var.valueAtRisk(portfolio, 0.99, VarRule.KTH_WORST), es);
        // endregion

        // region components
        double[] comp = Var.componentVar(pnl, 0.99, VarRule.INTERPOLATED);
        double[] compEs = Var.componentExpectedShortfall(pnl, 0.99, TailRule.FRACTIONAL);
        out.printf("component VaR %.0f %.0f %.0f %.0f %.0f, sum %.0f%n", comp[0], comp[1], comp[2], comp[3], comp[4], Reduce.sum(Vec.of(comp)));
        out.printf("component ES  %.0f %.0f %.0f %.0f %.0f, sum %.0f%n", compEs[0], compEs[1], compEs[2], compEs[3], compEs[4], Reduce.sum(Vec.of(compEs)));
        double without3 = Var.incrementalVar(Vec.of(minus(total, pnl.col(3))), pnl.col(3), 0.99, VarRule.INTERPOLATED);
        out.printf("the hedge (position 3) changes the VaR by %.0f%n", without3);
        // endregion

        // region weighted
        double[] age = Var.ageWeights(scenarios, 0.99);
        out.printf("age-weighted (decay 0.99) VaR %.0f, ES %.0f%n", Var.weightedValueAtRisk(portfolio, Vec.of(age), 0.99),
                Var.weightedExpectedShortfall(portfolio, Vec.of(age), 0.99));
        double[] h = Series.ewmaVariance(portfolio, 0.94, Double.NaN); // h[i] forecasts day i, h[n] is today's
        double[] sigma = new double[scenarios];
        for (int i = 0; i < scenarios; i++) {
            sigma[i] = Math.sqrt(h[i]);
        }
        double[] filtered = Var.volatilityScaled(portfolio, Vec.of(sigma), Math.sqrt(h[scenarios]));
        out.printf("filtered (EWMA 0.94, volatility today %.0f against %.0f on average) VaR %.0f%n", Math.sqrt(h[scenarios]),
                Moments.mean(Vec.of(sigma)), Var.valueAtRisk(Vec.of(filtered), 0.99, VarRule.INTERPOLATED));
        // endregion

        // region parametric
        double mean = Moments.mean(portfolio);
        double sd = Moments.stdDev(portfolio, 1);
        out.printf("normal VaR %.0f, ES %.0f; Student t(5) VaR %.0f, ES %.0f%n", ParametricVar.normalVar(mean, sd, 0.99),
                ParametricVar.normalExpectedShortfall(mean, sd, 0.99), ParametricVar.studentTVar(mean, sd, 5, 0.99),
                ParametricVar.studentTExpectedShortfall(mean, sd, 5, 0.99));
        double skew = Moments.skewness(portfolio, Bias.SAMPLE);
        double kurt = Moments.excessKurtosis(portfolio, Bias.SAMPLE);
        out.printf("Cornish-Fisher with skewness %.2f and excess kurtosis %.2f: VaR %.0f%n", skew, kurt, ParametricVar.cornishFisherVar(mean, sd, skew, kurt, 0.99));
        // endregion

        // region backtest
        int days = 250;
        Distribution fat = Distributions.studentT(4); // the world is heavier-tailed and more volatile than the model
        Philox4x32 live = new Philox4x32(2026, 8);
        double[] daily = new double[days];
        double[] forecast = new double[days];
        for (int d = 0; d < days; d++) {
            daily[d] = 1.7 * sd * Math.sqrt(0.5) * fat.sample(live); // t(4) has variance 2; the market is 70% more volatile than the history
            forecast[d] = var;
        }
        BacktestResult bt = Backtest.run(Vec.of(daily), Vec.of(forecast), 0.99);
        out.printf("%d exceptions in %d days (expected %.1f): zone %s, Kupiec LR %.3f (p %.4f), conditional coverage p %.4f%n", bt.exceptions(), bt.trials(),
                bt.expected(), bt.zone(), bt.coverage().statistic(), bt.coverage().pValue(), bt.conditionalCoverage().pValue());
        // endregion

        // region aggregate
        Vec standalone = Vec.of(100, 80, 60);
        Mat rho = Mat.ofRows(new double[] {1, 0.5, 0.2}, new double[] {0.5, 1, 0.4}, new double[] {0.2, 0.4, 1});
        double total3 = Aggregate.aggregate(standalone, rho);
        double[] share = Aggregate.contributions(standalone, rho);
        out.printf("aggregate %.3f, benefit %.1f%%, shares %.3f %.3f %.3f%n", total3, 100 * Aggregate.diversificationBenefit(standalone, total3),
                share[0], share[1], share[2]);
        // endregion
        out.flush();
        return page.toString();
    }

    private static double[] minus(double[] total, Vec x) {
        double[] r = new double[total.length];
        for (int i = 0; i < r.length; i++) {
            r[i] = total[i] - x.get(i);
        }
        return r;
    }
}
