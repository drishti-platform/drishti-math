/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.interp;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;

/**
 * An interpolated surface through values on a rectangular grid, built by {@link Interpolate#surface}: the separable (tensor-product)
 * interpolant. The value at {@code (x, y)} interpolates along {@code y} in every grid row, then along {@code x} through those values;
 * for the linear kinds of curve this is bilinear and bicubic interpolation, and the order of the two passes does not matter. Immutable
 * and safe to share between threads.
 */
public final class Surface {
    private final double[] xs;
    private final InterpolationKind kind;
    private final Extrapolation extrapolation;
    private final Curve[] rows; // rows[i] interpolates along y at x = xs[i]

    Surface(double[] xs, Curve[] rows, InterpolationKind kind, Extrapolation extrapolation) {
        this.xs = xs;
        this.rows = rows;
        this.kind = kind;
        this.extrapolation = extrapolation;
    }

    private Curve alongX(double y, boolean slopes) {
        double[] v = new double[xs.length];
        for (int i = 0; i < v.length; i++) {
            v[i] = slopes ? rows[i].slope(y) : rows[i].value(y);
        }
        return Interpolate.curve(xs, v, kind, extrapolation);
    }

    /** The interpolated value at {@code (x, y)}. */
    public double value(double x, double y) {
        return alongX(y, false).value(x);
    }

    /** The partial derivative with respect to {@code x} at {@code (x, y)}. */
    public double slopeX(double x, double y) {
        return alongX(y, false).slope(x);
    }

    /** The partial derivative with respect to {@code y} at {@code (x, y)}. */
    public double slopeY(double x, double y) {
        return alongX(y, true).value(x);
    }

    /** The grid values at the points of {@code points} (rows of {@code (x, y)}). */
    public double[] values(Mat points) {
        if (points.cols() != 2) {
            throw new MathException("the points need two columns (x, y), they have " + points.cols());
        }
        double[] out = new double[points.rows()];
        for (int i = 0; i < out.length; i++) {
            out[i] = value(points.get(i, 0), points.get(i, 1));
        }
        return out;
    }
}
