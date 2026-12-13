/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.multivariate;

import com.ash.drishtiplatform.math.core.Mat;

/**
 * A principal component analysis. Component {@code j} (column {@code j} of {@code components}, a unit vector) is the direction of the
 * {@code j}-th largest variance of the centred (and, when asked, standardised) data; the sign of each is fixed so that its entry of largest
 * magnitude is positive (the first such entry on a tie).
 *
 * @param observations the number of rows analysed
 * @param mean the column means that were subtracted
 * @param scale the column standard deviations that were divided by (all 1 when the data were not standardised)
 * @param variances the variance along each component (eigenvalue of the covariance or correlation matrix, divisor n - 1), descending
 * @param explainedRatio each variance over the total variance
 * @param components a {@code p x k} matrix, one component per column
 */
public record PcaResult(long observations, double[] mean, double[] scale, double[] variances, double[] explainedRatio, Mat components) {
    /** The smallest number of components whose explained ratios add up to at least {@code fraction} (for example 0.95). */
    public int componentsFor(double fraction) {
        double c = 0;
        for (int j = 0; j < explainedRatio.length; j++) {
            c += explainedRatio[j];
            if (c >= fraction - 1e-12) {
                return j + 1;
            }
        }
        return explainedRatio.length;
    }

    /** The scores {@code ((x - mean) / scale) V_k} of the rows of {@code data} on the first {@code k} components, an {@code n x k} matrix. */
    public Mat transform(Mat data, int k) {
        int p = mean.length;
        if (data.cols() != p || k < 1 || k > components.cols()) {
            throw new IllegalArgumentException("data has " + data.cols() + " columns for " + p + " variables, or k = " + k + " is outside 1.." + components.cols());
        }
        double[] out = new double[data.rows() * k];
        for (int i = 0; i < data.rows(); i++) {
            for (int j = 0; j < k; j++) {
                double s = 0;
                for (int m = 0; m < p; m++) {
                    s += (data.get(i, m) - mean[m]) / scale[m] * components.get(m, j);
                }
                out[i * k + j] = s;
            }
        }
        return Mat.rowMajor(out, data.rows(), k);
    }

    /** The rows rebuilt from scores on the first {@code k = scores.cols()} components: {@code scores V_k' scale + mean}. */
    public Mat inverseTransform(Mat scores) {
        int p = mean.length;
        int k = scores.cols();
        if (k < 1 || k > components.cols()) {
            throw new IllegalArgumentException("scores have " + k + " columns, there are " + components.cols() + " components");
        }
        double[] out = new double[scores.rows() * p];
        for (int i = 0; i < scores.rows(); i++) {
            for (int m = 0; m < p; m++) {
                double s = 0;
                for (int j = 0; j < k; j++) {
                    s += scores.get(i, j) * components.get(m, j);
                }
                out[i * p + m] = s * scale[m] + mean[m];
            }
        }
        return Mat.rowMajor(out, scores.rows(), p);
    }
}
