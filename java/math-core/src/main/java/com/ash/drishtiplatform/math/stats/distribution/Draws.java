/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.distribution;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.random.RandomStream;
import com.ash.drishtiplatform.math.special.Special;

/**
 * Correlated draws: multivariate normal and Student's t numbers from a Cholesky factor (or the factor of the pivoted Cholesky, which also
 * serves a matrix of deficient rank), and the mapping of ready-made uniform points (a Sobol sequence) to correlated normals. Rows are draws,
 * columns are variables.
 */
public final class Draws {
    private Draws() {
    }

    private static void check(Vec mean, Mat lower) {
        if (lower.cols() != mean.length() || lower.rows() != mean.length()) {
            throw new MathException("the factor is " + lower.rows() + " x " + lower.cols() + " but the mean has " + mean.length() + " values");
        }
    }

    private static void apply(Mat l, Vec mean, double[] z, double scale, double[] out, int at) {
        int p = mean.length();
        for (int i = 0; i < p; i++) {
            double s = 0;
            for (int j = 0; j <= i; j++) {
                s += l.get(i, j) * z[j];
            }
            out[at + i] = mean.get(i) + s * scale;
        }
    }

    /** {@code count} draws of the normal distribution with mean {@code mean} and covariance {@code L L^T}, one stream number per normal. */
    @MathFunction(family = "Draws", since = "0.1.0", complexity = "O(count p^2) time, O(count p) memory",
            accuracy = "exact given the stream: the normal quantile of the uniform numbers, then L z (left to right sums)")
    public static Mat multivariateNormal(RandomStream stream, Vec mean, Mat lower, int count) {
        check(mean, lower);
        int p = mean.length();
        double[] out = new double[count * p];
        double[] z = new double[p];
        for (int r = 0; r < count; r++) {
            for (int j = 0; j < p; j++) {
                z[j] = stream.nextGaussian();
            }
            apply(lower, mean, z, 1.0, out, r * p);
        }
        return Mat.rowMajor(out, count, p);
    }

    /**
     * {@code count} draws of the multivariate Student's t distribution with {@code nu} degrees of freedom, location {@code mean} and scale
     * matrix {@code L L^T}: the normal draw divided by the square root of an independent chi-squared draw over {@code nu}.
     */
    @MathFunction(family = "Draws", since = "0.1.0", complexity = "O(count p^2) time, O(count p) memory",
            accuracy = "exact given the stream (p + 1 uniform numbers per draw)")
    public static Mat multivariateT(RandomStream stream, Vec mean, Mat lower, double nu, int count) {
        check(mean, lower);
        if (!(nu > 0)) {
            throw new MathException("the degrees of freedom must be positive: " + nu);
        }
        Distribution chi = Distributions.chiSquared(nu);
        int p = mean.length();
        double[] out = new double[count * p];
        double[] z = new double[p];
        for (int r = 0; r < count; r++) {
            for (int j = 0; j < p; j++) {
                z[j] = stream.nextGaussian();
            }
            double w = chi.quantile(stream.nextDouble());
            apply(lower, mean, z, Math.sqrt(nu / w), out, r * p);
        }
        return Mat.rowMajor(out, count, p);
    }

    /** Turns each row of {@code uniforms} (points in (0, 1), for example from a Sobol sequence) into a correlated normal draw: quantile, then {@code mean + L z}. */
    @MathFunction(family = "Draws", since = "0.1.0", complexity = "O(rows p^2) time, O(rows p) memory",
            accuracy = "normal quantile relative 1e-15, then L z; a uniform of 0 or 1 is refused")
    public static Mat correlatedNormals(Mat uniforms, Vec mean, Mat lower) {
        check(mean, lower);
        if (uniforms.cols() != mean.length()) {
            throw new MathException("the points have " + uniforms.cols() + " coordinates but the mean has " + mean.length() + " values");
        }
        int p = mean.length();
        int n = uniforms.rows();
        double[] out = new double[n * p];
        double[] z = new double[p];
        for (int r = 0; r < n; r++) {
            for (int j = 0; j < p; j++) {
                double u = uniforms.get(r, j);
                if (!(u > 0 && u < 1)) {
                    throw new MathException("the uniform number must lie in (0, 1): " + u + " at row " + r);
                }
                z[j] = Special.normalQuantile(u);
            }
            apply(lower, mean, z, 1.0, out, r * p);
        }
        return Mat.rowMajor(out, n, p);
    }
}
