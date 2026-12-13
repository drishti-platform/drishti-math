/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.PairwiseSum;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;

/**
 * Covariance and correlation of two variables and of whole data matrices (rows are observations, columns variables), by blocks, mergeable
 * and usable on data larger than the heap through {@link CovarianceAccumulator}. A constant variable has correlation NaN with everything.
 */
public final class Covariance {
    private static final int B = PairwiseSum.BLOCK;

    private Covariance() {
    }

    /** Returns {mean x, mean y, sum xy, sum xx, sum yy} of the centred values. */
    private static double[] centred(Vec x, Vec y) {
        if (x.length() != y.length()) {
            throw new IllegalArgumentException("the vectors differ in length: " + x.length() + " and " + y.length());
        }
        int n = x.length();
        PairwiseSum acc = new PairwiseSum(2);
        double[] cell = new double[3];
        double[] bx = new double[B];
        double[] by = new double[B];
        for (int i = 0; i < n; i += B) {
            int m = Math.min(B, n - i);
            x.read(i, bx, 0, m);
            y.read(i, by, 0, m);
            double sx = 0;
            double sy = 0;
            for (int k = 0; k < m; k++) {
                sx += bx[k];
                sy += by[k];
            }
            cell[0] = sx;
            cell[1] = sy;
            acc.addBlock(cell);
        }
        acc.finish(cell);
        double mx = cell[0] / n;
        double my = cell[1] / n;
        acc = new PairwiseSum(3);
        for (int i = 0; i < n; i += B) {
            int m = Math.min(B, n - i);
            x.read(i, bx, 0, m);
            y.read(i, by, 0, m);
            double sxy = 0;
            double sxx = 0;
            double syy = 0;
            for (int k = 0; k < m; k++) {
                double dx = bx[k] - mx;
                double dy = by[k] - my;
                sxy += dx * dy;
                sxx += dx * dx;
                syy += dy * dy;
            }
            cell[0] = sxy;
            cell[1] = sxx;
            cell[2] = syy;
            acc.addBlock(cell);
        }
        acc.finish(cell);
        return new double[] {mx, my, cell[0], cell[1], cell[2]};
    }

    /** Covariance of two vectors with divisor {@code n - ddof}; NaN when {@code n <= ddof}. */
    @MathFunction(family = "Covariance", since = "0.1.0", complexity = "O(n) time (two passes), O(log n) memory",
            accuracy = "relative error <= a few eps of sum |dx dy| / (n - ddof); compared with Apache Commons Math 3.6.1 Covariance to 1e-12")
    public static double covariance(Vec x, Vec y, int ddof) {
        double[] t = centred(x, y);
        int div = x.length() - ddof;
        return div > 0 ? t[2] / div : Double.NaN;
    }

    /** Pearson correlation of two vectors, clamped to [-1, 1]; NaN when either is constant or there are fewer than two values. */
    @MathFunction(family = "Covariance", since = "0.1.0", complexity = "O(n) time (two passes), O(log n) memory",
            accuracy = "absolute error <= a few eps; compared with Apache Commons Math 3.6.1 PearsonsCorrelation to 1e-12")
    public static double correlation(Vec x, Vec y) {
        double[] t = centred(x, y);
        if (x.length() < 2 || !(t[3] > 0) || !(t[4] > 0)) {
            return Double.NaN;
        }
        return Math.max(-1.0, Math.min(1.0, t[2] / Math.sqrt(t[3] * t[4])));
    }

    /** The covariance matrix of the columns of {@code data}, divisor {@code rows - ddof}; symmetric by construction. */
    @MathFunction(family = "Covariance", since = "0.1.0", complexity = "O(n p^2) time, O(p^2) memory beyond the 128-row block",
            accuracy = "each entry within a few eps (n/128 blocks combined exactly); compared with Apache Commons Math 3.6.1 Covariance to 1e-12")
    public static Mat covarianceMatrix(Mat data, int ddof) {
        return summarise(data).covariance(ddof);
    }

    /** The correlation matrix of the columns of {@code data}: unit diagonal, entries in [-1, 1]. */
    @MathFunction(family = "Covariance", since = "0.1.0", complexity = "O(n p^2) time, O(p^2) memory",
            accuracy = "as covarianceMatrix; compared with Apache Commons Math 3.6.1 PearsonsCorrelation to 1e-12")
    public static Mat correlationMatrix(Mat data) {
        return summarise(data).correlation();
    }

    private static CovarianceSummary summarise(Mat data) {
        CovarianceAccumulator a = new CovarianceAccumulator(data.cols());
        for (int i = 0; i < data.rows(); i++) {
            a.add(data.row(i));
        }
        return a.result();
    }

    /**
     * The mean vector and centred cross-products of a span holding {@code p} columns in row-major order, read chunk by chunk (a 1M x 509
     * store mapped from a file is never held in the heap). The summary gives covariance and correlation and can be merged with others
     * through {@link CovarianceAccumulator}.
     */
    @MathFunction(family = "Covariance", since = "0.1.0", complexity = "O(n p^2) time, O(p^2 + 128 p) memory",
            accuracy = "bit-identical to the same rows given as one matrix, whatever the chunk lengths")
    public static CovarianceSummary covarianceOfSpan(Span rowMajor, int columns) {
        CovarianceAccumulator a = new CovarianceAccumulator(columns);
        a.add(rowMajor);
        return a.result();
    }
}
