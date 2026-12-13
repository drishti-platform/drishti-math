/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.multivariate;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.linalg.Decompose;
import com.ash.drishtiplatform.math.linalg.Svd;
import com.ash.drishtiplatform.math.linalg.SymmetricEigen;
import com.ash.drishtiplatform.math.stats.descriptive.CovarianceAccumulator;
import com.ash.drishtiplatform.math.stats.descriptive.CovarianceSummary;

/**
 * Principal component analysis, from the data matrix (SVD of the centred data, which keeps small variances accurate) or from a
 * {@link CovarianceSummary} (eigenvalues of the covariance or correlation matrix, for data streamed through a
 * {@link CovarianceAccumulator}). Both give the same result up to the accuracy stated, and the same sign rule.
 */
public final class Pca {
    private Pca() {
    }

    /**
     * The components of {@code data} (rows are observations): the right singular vectors of {@code (X - mean) / (scale sqrt(n - 1))}, so that
     * the squared singular values are the variances. With {@code standardise} each column is divided by its standard deviation (a PCA of the
     * correlation matrix); a constant column then fails in words. At most {@code min(n, p)} components are returned.
     */
    @MathFunction(family = "Pca", since = "0.1.0", complexity = "O(n p min(n, p)) time per Jacobi sweep, 6 to 10 sweeps; O(n p) memory",
            accuracy = "variances against numpy eigh of the covariance matrix to 1e-10 relative on seeded data, small variances to high relative accuracy; X V V' reproduces the centred data to 8 min(n, p) eps")
    public static PcaResult fit(Mat data, boolean standardise) {
        int n = data.rows();
        int p = data.cols();
        if (n < 2 || p < 1) {
            throw new MathException("a PCA needs at least 2 rows and 1 column, the data are " + n + " x " + p);
        }
        double[] mean = new double[p];
        double[] scale = new double[p];
        double[] z = new double[n * p];
        for (int j = 0; j < p; j++) {
            double m = 0;
            for (int i = 0; i < n; i++) {
                m += data.get(i, j);
            }
            m /= n;
            double c = 0;
            for (int i = 0; i < n; i++) {
                c += data.get(i, j) - m;
            }
            m += c / n; // second pass of the mean: removes the rounding left in the first
            double ss = 0;
            for (int i = 0; i < n; i++) {
                double d = data.get(i, j) - m;
                ss += d * d;
            }
            double sd = Math.sqrt(ss / (n - 1));
            if (standardise && !(sd > 0)) {
                throw new MathException("column " + j + " is constant (or not finite), it cannot be standardised");
            }
            mean[j] = m;
            scale[j] = standardise ? sd : 1.0;
            double f = scale[j] * Math.sqrt(n - 1.0);
            for (int i = 0; i < n; i++) {
                z[i * p + j] = (data.get(i, j) - m) / f;
            }
        }
        Svd svd = Decompose.svd(Mat.rowMajor(z, n, p));
        double[] s = svd.values();
        double[] var = new double[s.length];
        for (int j = 0; j < s.length; j++) {
            var[j] = s[j] * s[j];
        }
        return result(n, mean, scale, var, svd.v(), p);
    }

    /**
     * The components of a streamed data set from its {@link CovarianceSummary}: the eigenvectors of the covariance matrix (divisor n - 1), or of
     * the correlation matrix with {@code standardise}. The squares of the data's singular values are not available, so variances much
     * smaller than {@code 1e-8} of the largest are only accurate in absolute terms.
     */
    @MathFunction(family = "Pca", since = "0.1.0", complexity = "O(p^3) time per Jacobi sweep, O(p^2) memory (independent of the number of rows)",
            accuracy = "variances within 30 p eps of the largest to the SVD route's; eigenvectors to the same bound divided by the gap between neighbouring variances")
    public static PcaResult ofCovariance(CovarianceSummary summary, boolean standardise) {
        int p = summary.mean().length;
        long n = summary.count();
        if (n < 2) {
            throw new MathException("a PCA needs at least 2 rows, " + n + " were summarised");
        }
        Mat cv = summary.covariance(1);
        double[] scale = new double[p];
        double[] a = new double[p * p];
        for (int j = 0; j < p; j++) {
            double sd = Math.sqrt(cv.get(j, j));
            if (standardise && !(sd > 0)) {
                throw new MathException("variable " + j + " is constant (or not finite), it cannot be standardised");
            }
            scale[j] = standardise ? sd : 1.0;
        }
        for (int i = 0; i < p; i++) {
            for (int j = 0; j < p; j++) {
                a[i * p + j] = cv.get(i, j) / (scale[i] * scale[j]);
            }
        }
        SymmetricEigen e = Decompose.symmetricEigen(Mat.rowMajor(a, p, p));
        double[] w = e.values();
        double[] var = new double[p];
        double[] vec = new double[p * p];
        Mat v = e.vectors();
        for (int j = 0; j < p; j++) {
            var[j] = Math.max(w[p - 1 - j], 0.0);
            for (int i = 0; i < p; i++) {
                vec[i * p + j] = v.get(i, p - 1 - j);
            }
        }
        return result(n, summary.mean(), scale, var, Mat.rowMajor(vec, p, p), p);
    }

    private static PcaResult result(long n, double[] mean, double[] scale, double[] var, Mat v, int p) {
        int k = var.length;
        double total = 0;
        for (double x : var) {
            total += x;
        }
        double[] ratio = new double[k];
        double[] comp = new double[p * k];
        for (int j = 0; j < k; j++) {
            ratio[j] = total > 0 ? var[j] / total : Double.NaN;
            int big = 0;
            for (int i = 1; i < p; i++) {
                if (Math.abs(v.get(i, j)) > Math.abs(v.get(big, j))) {
                    big = i;
                }
            }
            double sign = v.get(big, j) < 0 ? -1.0 : 1.0;
            for (int i = 0; i < p; i++) {
                comp[i * k + j] = sign * v.get(i, j);
            }
        }
        return new PcaResult(n, mean.clone(), scale, var, ratio, Mat.rowMajor(comp, p, k));
    }
}
