/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.simd;

import com.ash.drishtiplatform.math.core.MathFunction;

/**
 * Element-wise kernels on {@code double[]} ranges, in place or into an output array (which may be one of the inputs). Each loop is a
 * counted loop over a primitive array with no branch that depends on the data, no call that is not an intrinsic and no cross-iteration
 * dependence, the shape the C2 compiler auto-vectorises; the result of every element is one correctly rounded operation, so the bits equal
 * those of a scalar loop whether or not the JIT vectorises (the {@code ScalarTwin} test class proves it).
 *
 * <p>Ranges are {@code (array, offset, length)}; arguments are checked once per call, never per element. Where an output overlaps an input
 * the overlap must be the same range (element {@code i} written only after element {@code i} was read), which is what {@code a[i] = a[i] + b[i]} needs.
 */
public final class Elementwise {
    private Elementwise() {
    }

    /** {@code out[i] = a[i] + b[i]}. */
    @MathFunction(family = "Elementwise", since = "0.1.0", complexity = "O(n) time, no allocation", accuracy = "exact IEEE addition, same bits as a scalar loop")
    public static void add(double[] a, int ao, double[] b, int bo, double[] out, int oo, int n) {
        check(a, ao, n, "a");
        check(b, bo, n, "b");
        check(out, oo, n, "out");
        for (int i = 0; i < n; i++) {
            out[oo + i] = a[ao + i] + b[bo + i];
        }
    }

    /** {@code out[i] = a[i] - b[i]}. */
    @MathFunction(family = "Elementwise", since = "0.1.0", complexity = "O(n) time, no allocation", accuracy = "exact IEEE subtraction, same bits as a scalar loop")
    public static void sub(double[] a, int ao, double[] b, int bo, double[] out, int oo, int n) {
        check(a, ao, n, "a");
        check(b, bo, n, "b");
        check(out, oo, n, "out");
        for (int i = 0; i < n; i++) {
            out[oo + i] = a[ao + i] - b[bo + i];
        }
    }

    /** {@code out[i] = a[i] * b[i]}, one rounding (never fused with a following addition). */
    @MathFunction(family = "Elementwise", since = "0.1.0", complexity = "O(n) time, no allocation", accuracy = "exact IEEE multiplication, same bits as a scalar loop")
    public static void mul(double[] a, int ao, double[] b, int bo, double[] out, int oo, int n) {
        check(a, ao, n, "a");
        check(b, bo, n, "b");
        check(out, oo, n, "out");
        for (int i = 0; i < n; i++) {
            out[oo + i] = a[ao + i] * b[bo + i];
        }
    }

    /** {@code out[i] = a[i] / b[i]}. */
    @MathFunction(family = "Elementwise", since = "0.1.0", complexity = "O(n) time, no allocation", accuracy = "exact IEEE division, same bits as a scalar loop")
    public static void div(double[] a, int ao, double[] b, int bo, double[] out, int oo, int n) {
        check(a, ao, n, "a");
        check(b, bo, n, "b");
        check(out, oo, n, "out");
        for (int i = 0; i < n; i++) {
            out[oo + i] = a[ao + i] / b[bo + i];
        }
    }

    /** {@code y[i] = y[i] + alpha * x[i]}: the product is rounded, then the sum is rounded (no fused multiply-add), as in {@code Blas.axpy}. */
    @MathFunction(family = "Elementwise", since = "0.1.0", complexity = "O(n) time, no allocation", accuracy = "two roundings per element, same bits as a scalar loop")
    public static void axpy(double alpha, double[] x, int xo, double[] y, int yo, int n) {
        check(x, xo, n, "x");
        check(y, yo, n, "y");
        for (int i = 0; i < n; i++) {
            double p = alpha * x[xo + i];
            y[yo + i] = y[yo + i] + p;
        }
    }

    /** {@code out[i] = alpha * a[i]}. */
    @MathFunction(family = "Elementwise", since = "0.1.0", complexity = "O(n) time, no allocation", accuracy = "exact IEEE multiplication")
    public static void scale(double alpha, double[] a, int ao, double[] out, int oo, int n) {
        check(a, ao, n, "a");
        check(out, oo, n, "out");
        for (int i = 0; i < n; i++) {
            out[oo + i] = alpha * a[ao + i];
        }
    }

    /** {@code out[i] = |a[i]|}. */
    @MathFunction(family = "Elementwise", since = "0.1.0", complexity = "O(n) time, no allocation", accuracy = "exact")
    public static void abs(double[] a, int ao, double[] out, int oo, int n) {
        check(a, ao, n, "a");
        check(out, oo, n, "out");
        for (int i = 0; i < n; i++) {
            out[oo + i] = Math.abs(a[ao + i]);
        }
    }

    /** {@code out[i] = sqrt(a[i])}, correctly rounded (NaN for a negative value). */
    @MathFunction(family = "Elementwise", since = "0.1.0", complexity = "O(n) time, no allocation", accuracy = "correctly rounded (IEEE square root)")
    public static void sqrt(double[] a, int ao, double[] out, int oo, int n) {
        check(a, ao, n, "a");
        check(out, oo, n, "out");
        for (int i = 0; i < n; i++) {
            out[oo + i] = Math.sqrt(a[ao + i]);
        }
    }

    /** {@code out[i] = min(max(a[i], lo), hi)}; a NaN stays NaN. {@code lo <= hi} is required. */
    @MathFunction(family = "Elementwise", since = "0.1.0", complexity = "O(n) time, no allocation", accuracy = "exact")
    public static void clamp(double[] a, int ao, double lo, double hi, double[] out, int oo, int n) {
        if (!(lo <= hi)) {
            throw new IllegalArgumentException("clamp needs lo <= hi: " + lo + ", " + hi);
        }
        check(a, ao, n, "a");
        check(out, oo, n, "out");
        for (int i = 0; i < n; i++) {
            out[oo + i] = Math.min(Math.max(a[ao + i], lo), hi);
        }
    }

    /** {@code out[i] = exp(a[i])} by {@link StrictMath#exp}: the same bits on every JVM, JIT level and CPU (the speed of a scalar call per element). */
    @MathFunction(family = "Elementwise", since = "0.1.0", complexity = "O(n) time, no allocation", accuracy = "StrictMath.exp, error below 1 ulp; same bits everywhere")
    public static void exp(double[] a, int ao, double[] out, int oo, int n) {
        check(a, ao, n, "a");
        check(out, oo, n, "out");
        for (int i = 0; i < n; i++) {
            out[oo + i] = StrictMath.exp(a[ao + i]);
        }
    }

    /** {@code out[i] = ln(a[i])} by {@link StrictMath#log}: the same bits on every JVM, JIT level and CPU. */
    @MathFunction(family = "Elementwise", since = "0.1.0", complexity = "O(n) time, no allocation", accuracy = "StrictMath.log, error below 1 ulp; same bits everywhere")
    public static void log(double[] a, int ao, double[] out, int oo, int n) {
        check(a, ao, n, "a");
        check(out, oo, n, "out");
        for (int i = 0; i < n; i++) {
            out[oo + i] = StrictMath.log(a[ao + i]);
        }
    }

    private static void check(double[] x, int off, int n, String name) {
        if (n < 0 || off < 0 || (long) off + n > x.length) {
            throw new IndexOutOfBoundsException(name + ": range " + off + "+" + n + " of " + x.length);
        }
    }
}
