/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.regression;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.linalg.Cholesky;
import com.ash.drishtiplatform.math.linalg.Decompose;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.stats.descriptive.Accumulator;
import com.ash.drishtiplatform.math.stats.descriptive.CovarianceAccumulator;
import com.ash.drishtiplatform.math.stats.descriptive.CovarianceSummary;

/**
 * Ordinary least squares on tall data by streaming normal equations. Values arrive as rows of {@code regressors + 1} numbers (the regressors,
 * then the response), in chunks of any length. The state is the {@link CovarianceAccumulator} of the {@code p + 1} columns (centred
 * cross-products about the first row, merged by Pebay's formulas), so memory is {@code O((p + 1)^2)} whatever the number of rows, two partial
 * results merge into the result of the union, and the chunk lengths do not change a bit. The coefficients solve {@code S_xx b = S_xy} by Cholesky;
 * the condition number of {@code S_xx} is the square of that of the data, so use {@link Regression#ols} when the columns are nearly collinear.
 */
public final class RegressionAccumulator implements Accumulator<RegressionAccumulator, RegressionFit> {
    private final int p;
    private final boolean intercept;
    private final CovarianceAccumulator cov;

    /**
     * @param regressors the number of regressors {@code p}, at least 1
     * @param intercept whether to fit an intercept
     */
    public RegressionAccumulator(int regressors, boolean intercept) {
        if (regressors < 1) {
            throw new IllegalArgumentException("at least one regressor is needed: " + regressors);
        }
        this.p = regressors;
        this.intercept = intercept;
        this.cov = new CovarianceAccumulator(regressors + 1);
    }

    @Override
    public void add(Vec chunk) {
        cov.add(chunk);
    }

    @Override
    public void add(Span values) {
        cov.add(values);
    }

    @Override
    public void merge(RegressionAccumulator other) {
        if (other.p != p || other.intercept != intercept) {
            throw new IllegalArgumentException("the accumulators describe different models");
        }
        cov.merge(other.cov);
    }

    /** The fit for the rows added so far; fails in words when there are too few rows or the regressors are collinear. */
    @Override
    public RegressionFit result() {
        CovarianceSummary s = cov.result();
        long n = s.count();
        int k = p + (intercept ? 1 : 0);
        if (n <= k) {
            throw new MathException("a fit of " + k + " parameters needs more than " + k + " rows, " + n + " were added");
        }
        double[] mean = s.mean();
        Mat c = s.comoment();
        double[] g = new double[p * p]; // the Gram matrix of the model, centred with an intercept, raw without
        double[] gy = new double[p];
        double yy = c.get(p, p);
        double my = mean[p];
        for (int i = 0; i < p; i++) {
            gy[i] = c.get(i, p) + (intercept ? 0.0 : n * mean[i] * my);
            for (int j = 0; j < p; j++) {
                g[i * p + j] = c.get(i, j) + (intercept ? 0.0 : n * mean[i] * mean[j]);
            }
        }
        if (!intercept) {
            yy += n * my * my;
        }
        Cholesky ch = Decompose.cholesky(Mat.rowMajor(g, p, p));
        double[] b = ch.solve(Vec.of(gy));
        double sse = yy;
        for (int i = 0; i < p; i++) {
            sse -= b[i] * gy[i];
        }
        sse = Math.max(sse, 0.0);
        double[][] inv = new double[p][];
        for (int j = 0; j < p; j++) {
            double[] e = new double[p];
            e[j] = 1.0;
            inv[j] = ch.solve(Vec.of(e));
        }
        double[] beta = new double[k];
        double[] diag = new double[k];
        int off = intercept ? 1 : 0;
        for (int j = 0; j < p; j++) {
            beta[off + j] = b[j];
            diag[off + j] = inv[j][j];
        }
        if (intercept) {
            double b0 = my;
            double q = 1.0 / n;
            for (int i = 0; i < p; i++) {
                b0 -= b[i] * mean[i];
                for (int j = 0; j < p; j++) {
                    q += mean[i] * inv[i][j] * mean[j];
                }
            }
            beta[0] = b0;
            diag[0] = q;
        }
        return RegressionStats.build(beta, diag, sse, c.get(p, p) + (intercept ? 0.0 : n * my * my), n, n - k, k, intercept);
    }
}
