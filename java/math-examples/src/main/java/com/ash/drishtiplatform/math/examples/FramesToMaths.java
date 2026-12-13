/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.frame.Column;
import com.ash.drishtiplatform.math.frame.Expr;
import com.ash.drishtiplatform.math.frame.Frame;
import com.ash.drishtiplatform.math.frame.JavaFrameEngine;
import com.ash.drishtiplatform.math.frame.LazyFrame;
import com.ash.drishtiplatform.math.frame.Plan;
import com.ash.drishtiplatform.math.frame.model.Aggregation;
import com.ash.drishtiplatform.math.frame.model.JoinKind;
import com.ash.drishtiplatform.math.frame.model.SortKey;
import com.ash.drishtiplatform.math.stats.regression.Regression;
import com.ash.drishtiplatform.math.stats.regression.RegressionFit;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.List;
import java.util.Map;

/**
 * Tutorial 9: a frame prepares the data and the maths families read it. The code between the {@code region} markers is the code shown in
 * {@code docs/tutorials/09-frames-to-maths.md}; {@code DocsExamplesTest} checks the page against it and against {@link #run()}.
 */
public final class FramesToMaths {
    private FramesToMaths() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);

        // region build
        int n = 24; // three desks, eight days each: observations of a loss against an exposure and a rate
        String[] desk = new String[n];
        long[] day = new long[n];
        double[] exposure = new double[n];
        Double[] rate = new Double[n];
        double[] loss = new double[n];
        for (int i = 0; i < n; i++) {
            desk[i] = new String[] {"rates", "fx", "credit"}[i % 3];
            day[i] = i / 3 + 1;
            exposure[i] = 10 + 3 * Math.sin(i) + i % 5;
            rate[i] = i == 7 || i == 19 ? null : 0.02 + 0.001 * ((i * 7) % 11); // two missing readings
            loss[i] = 5 + 2 * exposure[i] - 40 * (rate[i] == null ? 0.025 : rate[i]) + 0.05 * Math.cos(3.0 * i);
        }
        Vec view = Vec.of(exposure); // a float64 column can be a view: the frame holds this vector itself, not a copy
        Frame obs = Frame.of(Column.strings("desk", desk), Column.longs("day", day), Column.doubles("exposure", view),
                Column.of("rate", (Object[]) rate), Column.doubles("loss", loss));
        out.printf("%d rows, columns %s%n", obs.rows(), obs.names());
        out.printf("the exposure column is the vector we gave it: %b%n", obs.column("exposure").vec() == view);
        // endregion

        // region lazy
        LazyFrame perDesk = obs.lazy("obs")
                .filter(Expr.col("rate").isNotNull())
                .withColumns(Expr.col("exposure").div(10).alias("scaled"))
                .groupBy("desk")
                .agg(Expr.len().alias("days"), Expr.col("scaled").mean().alias("mean_scaled"), Expr.col("loss").sum().alias("total_loss"),
                        Expr.col("loss").std(1).alias("loss_sd"))
                .sort(SortKey.desc("total_loss"));
        out.println(perDesk.explain());
        out.println(perDesk.collect().show(10));
        // endregion

        // region plantext
        String text = perDesk.plan().toJson();
        Frame again = JavaFrameEngine.INSTANCE.execute(Plan.fromJson(text), perDesk.sources());
        out.printf("the plan is %d characters of JSON; read back and run, it gives the same frame: %b%n", text.length(), again.sameAs(perDesk.collect()));
        // endregion

        // region reshape
        Frame wide = obs.lazy("obs").filter(Expr.col("day").le(4))
                .pivot(List.of("desk"), "day", "loss", Aggregation.SUM).collect();
        out.println(wide.show(5));
        Frame longAgain = wide.lazy("w").unpivot(List.of("desk"), List.of("1", "2", "3", "4"), "day", "loss").sort(SortKey.asc("desk"), SortKey.asc("day")).limit(4).collect();
        out.println(longAgain.show(4));
        // endregion

        // region asof
        Frame limits = Frame.of(Column.longs("day", 1, 4, 7), Column.doubles("limit", 20.0, 26.0, 31.0)); // a limit takes effect on a day
        Frame breach = obs.lazy("obs").filter(Expr.col("desk").eq(Expr.lit("fx")))
                .joinAsof(limits.lazy("limits"), "day")
                .select(Expr.col("day"), Expr.col("loss"), Expr.col("limit"), Expr.col("loss").gt(Expr.col("limit")).alias("over"))
                .collect();
        out.println(breach.show(8));
        // endregion

        // region window
        Frame trend = obs.lazy("obs").filter(Expr.col("desk").eq(Expr.lit("rates")))
                .select(Expr.col("day"), Expr.col("loss").rollingMean(3).alias("avg3"), Expr.col("loss").cumSum().alias("running"))
                .collect();
        out.println(trend.show(5));
        // endregion

        // region regression
        Frame clean = obs.lazy("obs").filter(Expr.col("rate").isNotNull()).collect();
        double[] cells = new double[2 * clean.rows()]; // the two regressors side by side, column-major
        for (int i = 0; i < clean.rows(); i++) {
            cells[i] = clean.column("exposure").vec().get(i);
            cells[clean.rows() + i] = clean.column("rate").vec().get(i);
        }
        Vec y = clean.column("loss").vec(); // a view: the frame's own column, no copy
        RegressionFit fit = Regression.ols(Mat.colMajor(cells, clean.rows(), 2), y, true);
        out.printf("%d rows: loss = %.3f + %.3f exposure %+.3f rate (truth 5, 2, -40), R squared %.5f%n", fit.observations(), fit.coefficients()[0],
                fit.coefficients()[1], fit.coefficients()[2], fit.rSquared());
        // endregion

        // region asmaths
        Frame stats = obs.lazy("obs").select(Expr.col("loss").mean().alias("mean"), Expr.col("loss").median().alias("median")).collect();
        Vec all = obs.column("loss").vec();
        out.printf("frame mean %.6f and the maths mean of the same column %.6f are the same bits: %b%n", stats.column("mean").getDouble(0),
                com.ash.drishtiplatform.math.stats.descriptive.Moments.mean(all),
                Double.doubleToLongBits(stats.column("mean").getDouble(0)) == Double.doubleToLongBits(com.ash.drishtiplatform.math.stats.descriptive.Moments.mean(all)));
        // endregion
        out.flush();
        return page.toString();
    }

    /** Prints the tutorial. */
    public static void main(String[] args) {
        System.out.print(run());
    }
}
