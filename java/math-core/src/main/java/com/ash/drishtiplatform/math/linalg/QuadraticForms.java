/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;

/**
 * Quadratic forms of a weight vector: the square root of {@code w' R w}, its two-level (bucketed) form with clamped part sums, the Euler
 * shares of the root, and the reduction of the root against the sum of its parts. The matrix {@code R} may be a correlation matrix (the
 * weights are already scaled values) or a covariance matrix (the weights are exposures); it must be square, symmetric to 1e-12 (relative to
 * its largest entry) and give a non-negative quadratic form. Which weights and which matrices to use is the caller's recipe; this class only
 * does the arithmetic.
 */
public final class QuadraticForms {
    private QuadraticForms() {
    }

    private static void square(Vec w, Mat r) {
        if (r.rows() != r.cols() || r.rows() != w.length()) {
            throw new MathException("the matrix must be square with one row per input: " + r.rows() + " x " + r.cols() + " for " + w.length() + " inputs");
        }
        double big = 0;
        for (int i = 0; i < w.length(); i++) {
            if (Double.isNaN(w.get(i)) || Double.isInfinite(w.get(i))) {
                throw new MathException("the input " + i + " is not finite: " + w.get(i));
            }
            for (int j = 0; j < w.length(); j++) {
                big = Math.max(big, Math.abs(r.get(i, j)));
            }
        }
        for (int i = 0; i < w.length(); i++) {
            for (int j = 0; j < i; j++) {
                if (Math.abs(r.get(i, j) - r.get(j, i)) > 1e-12 * Math.max(big, 1e-300)) {
                    throw new MathException("the matrix is not symmetric at (" + i + ", " + j + "): " + r.get(i, j) + " and " + r.get(j, i));
                }
            }
        }
    }

    /** {@code R w}, with each row summed in the library's pairwise order. */
    private static double[] times(Vec w, Mat r) {
        int n = w.length();
        double[] out = new double[n];
        double[] prod = new double[n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                prod[j] = r.get(i, j) * w.get(j);
            }
            out[i] = Reduce.sum(Vec.of(prod));
        }
        return out;
    }

    private static double form(Vec w, double[] rw, double scale) {
        double[] prod = new double[rw.length];
        double mag = 0;
        for (int i = 0; i < prod.length; i++) {
            prod[i] = w.get(i) * rw[i];
            mag += Math.abs(prod[i]);
        }
        double q = Reduce.sum(Vec.of(prod));
        if (q < -1e-12 * Math.max(mag, scale)) {
            throw new MathException("the quadratic form is negative (" + q + "): the matrix is not positive semi-definite; repair it first");
        }
        return Math.max(q, 0);
    }

    /** The root {@code sqrt(w' R w)}. A tiny negative form (within rounding) is read as zero; a clearly negative one is refused. */
    @MathFunction(family = "QuadraticForms", since = "0.1.0", complexity = "O(m^2) time, O(m) memory for m inputs",
            accuracy = "relative 1e-13 against numpy on seeded inputs; exact for one input (the absolute value times the square root of its variance)")
    public static double root(Vec w, Mat r) {
        square(w, r);
        return Math.sqrt(form(w, times(w, r), 0));
    }

    /**
     * The Euler shares of the root: {@code w_i (R w)_i / sqrt(w' R w)}. The shares add up to {@link #root} and each is the derivative of it
     * with respect to scaling weight {@code i}. All zeros when the root is zero.
     */
    @MathFunction(family = "QuadraticForms", since = "0.1.0", complexity = "O(m^2) time, O(m) memory",
            accuracy = "the shares sum to the root to 1e-13 relative (tested); checked against numpy")
    public static double[] eulerShares(Vec w, Mat r) {
        square(w, r);
        double[] rw = times(w, r);
        double k = Math.sqrt(form(w, rw, 0));
        double[] out = new double[rw.length];
        if (k > 0) {
            for (int i = 0; i < out.length; i++) {
                out[i] = w.get(i) * rw[i] / k;
            }
        }
        return out;
    }

    /**
     * Two-level root. {@code parts[b]} are the weights of group {@code b}, {@code within[b]} their matrix. Each group gives
     * {@code K_b = sqrt(s' R_b s)}; the groups then combine through {@code across} (the matrix between groups, zero or ignored on the
     * diagonal): {@code total = sqrt(sum_b K_b^2 + sum_{b != c} across[b][c] S_b S_c)}, where {@code S_b} is the sum of the group's weights,
     * clamped to the interval {@code [-K_b, K_b]} when {@code clamp} is true. A negative argument of the final root (beyond rounding) is refused.
     */
    @MathFunction(family = "QuadraticForms", since = "0.1.0", complexity = "O(sum m_b^2 + B^2) time, O(max m_b + B) memory",
            accuracy = "relative 1e-13 against numpy on seeded groups; with one group the total equals its own root exactly")
    public static BucketedRoot bucketedRoot(Vec[] parts, Mat[] within, Mat across, boolean clamp) {
        int b = parts.length;
        if (b < 1 || within.length != b || across.rows() != b || across.cols() != b) {
            throw new MathException("need one matrix per group and a square matrix across groups: " + b + " groups, " + within.length
                    + " matrices, across " + across.rows() + " x " + across.cols());
        }
        double[] k = new double[b];
        double[] s = new double[b];
        for (int i = 0; i < b; i++) {
            k[i] = root(parts[i], within[i]);
            double sum = Reduce.sum(parts[i]);
            s[i] = clamp ? Math.max(-k[i], Math.min(k[i], sum)) : sum;
        }
        for (int i = 0; i < b; i++) {
            for (int j = 0; j < i; j++) {
                if (Math.abs(across.get(i, j) - across.get(j, i)) > 1e-12) {
                    throw new MathException("the matrix across groups is not symmetric at (" + i + ", " + j + ")");
                }
            }
        }
        double[] terms = new double[b * b];
        double mag = 0;
        for (int i = 0; i < b; i++) {
            for (int j = 0; j < b; j++) {
                terms[i * b + j] = i == j ? k[i] * k[i] : across.get(i, j) * s[i] * s[j];
                mag += Math.abs(terms[i * b + j]);
            }
        }
        double q = Reduce.sum(Vec.of(terms));
        if (q < -1e-12 * mag) {
            throw new MathException("the root over groups is the square root of a negative number (" + q + "): repair the matrix across groups or clamp the group sums");
        }
        return new BucketedRoot(Math.sqrt(Math.max(q, 0)), k, s);
    }

    /**
     * The reduction of a root against its parts: {@code 1 - root / sum(parts)}, the fraction of the plain sum that the matrix removes. The
     * parts must not be negative and must have a positive sum.
     */
    @MathFunction(family = "QuadraticForms", since = "0.1.0", complexity = "O(m) time, O(1) memory", accuracy = "one subtraction and one division, exact to rounding")
    public static double rootReduction(Vec parts, double root) {
        for (int i = 0; i < parts.length(); i++) {
            if (!(parts.get(i) >= 0)) {
                throw new MathException("a part must not be negative: " + parts.get(i) + " at " + i);
            }
        }
        double total = Reduce.sum(parts);
        if (!(total > 0) || Double.isNaN(root)) {
            throw new MathException("the parts must have a positive sum and the root must be a number");
        }
        return 1 - root / total;
    }
}
