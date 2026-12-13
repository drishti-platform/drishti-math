/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.regression;

import com.ash.drishtiplatform.math.core.Vec;

/**
 * A fitted linear model {@code y = b0 + b1 x1 + ... + bp xp + error}. With an intercept the arrays have {@code p + 1} entries and the intercept
 * is entry 0; without, {@code p} entries. Standard errors, t statistics and p values are NaN where the method has no classical formula (ridge).
 *
 * @param coefficients the estimates
 * @param standardErrors their standard errors
 * @param tStatistics estimate divided by standard error
 * @param pValues two-sided p values of the t statistics with {@code degreesOfFreedom} degrees of freedom
 * @param rSquared the coefficient of determination (about the mean with an intercept, about zero without)
 * @param adjustedRSquared R squared corrected for the number of parameters
 * @param residualVariance the estimate of the error variance, residual sum of squares over the degrees of freedom
 * @param observations the number of observations used (rows with a positive weight)
 * @param degreesOfFreedom observations minus parameters (minus the effective extra parameters for ridge)
 * @param intercept whether entry 0 is an intercept
 */
public record RegressionFit(double[] coefficients, double[] standardErrors, double[] tStatistics, double[] pValues, double rSquared,
        double adjustedRSquared, double residualVariance, long observations, double degreesOfFreedom, boolean intercept) {
    /** The prediction {@code b0 + sum bj xj} for one row of regressors (length {@code p}). */
    public double predict(Vec x) {
        int off = intercept ? 1 : 0;
        if (x.length() != coefficients.length - off) {
            throw new IllegalArgumentException("the row has " + x.length() + " values, the model has " + (coefficients.length - off) + " regressors");
        }
        double s = intercept ? coefficients[0] : 0.0;
        for (int j = 0; j < x.length(); j++) {
            s += coefficients[off + j] * x.get(j);
        }
        return s;
    }
}
