/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.special;

import com.ash.drishtiplatform.math.core.MathFunction;

/**
 * Special functions: the gamma family, the error function and its inverses, the regularised incomplete gamma and beta functions with their
 * inverses, and the standard normal distribution. They are the base of {@code Distributions}. Arguments outside the domain give NaN; an
 * infinite or zero limit gives the limit. Every function is a pure function of its arguments. The members without {@code @MathFunction}
 * (the constants {@code SQRT_2PI} and {@code LN_SQRT_2PI}, {@code stirlerr}, {@code bd0}, {@code dpoisRaw}, {@code regularizedBetaUpper},
 * {@code gammaPdf}, {@code betaPdf} and {@code solve}) are kernels shared with the {@code stats.distribution} package: public only because
 * the package split requires it, not part of the supported surface.
 */
public final class Special {
    public static final double SQRT_2PI = 2.5066282746310002;
    public static final double LN_SQRT_2PI = 0.9189385332046727;
    private static final double SQRT_PI = 1.7724538509055159;
    private static final double SQRT2 = 1.4142135623730951;
    private static final double EPS = 0x1.0p-53;
    private static final double TINY = 1e-300;

    private Special() {
    }

    // ----------------------------------------------------------------------------------------------------------------------------------
    // gamma family

    /** sin(pi x) without the loss of accuracy of sin of a rounded product, by reducing x to [-1/2, 1/2] first. */
    private static double sinPi(double x) {
        double r = x - 2 * Math.rint(x / 2); // in [-1, 1]
        if (r > 0.5) {
            r = 1 - r;
        } else if (r < -0.5) {
            r = -1 - r;
        }
        return Math.sin(Math.PI * r);
    }

    private static double cosPi(double x) {
        double r = Math.abs(x - 2 * Math.rint(x / 2)); // in [0, 1]
        if (r > 0.5) {
            return -Math.cos(Math.PI * (1 - r));
        }
        return Math.cos(Math.PI * r);
    }

    /** Stirling series of lnGamma for x &gt;= 15: error below 1e-20 relative. */
    private static double stirling(double x) {
        double xx = 1.0 / (x * x);
        double s = (1.0 / 12 - xx * (1.0 / 360 - xx * (1.0 / 1260 - xx * (1.0 / 1680 - xx * (1.0 / 1188 - xx * (691.0 / 360360 - xx * (1.0 / 156
                - xx * 3617.0 / 122400))))))) / x;
        return (x - 0.5) * Math.log(x) - x + LN_SQRT_2PI + s;
    }

    /** Natural logarithm of the absolute value of the gamma function. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) time and memory",
            accuracy = "relative 1e-13 or absolute 5e-15, whichever is larger (the absolute floor matters near the zeros at 1 and 2), tested against mpmath at 40 digits")
    public static double lnGamma(double x) {
        if (x != x || Double.isInfinite(x)) {
            return x != x ? Double.NaN : Double.POSITIVE_INFINITY;
        }
        if (x <= 0 && x == Math.rint(x)) {
            return Double.POSITIVE_INFINITY;
        }
        if (x < 0.5) {
            return Math.log(Math.PI / Math.abs(sinPi(x))) - lnGamma(1 - x);
        }
        if (x >= 15) {
            return stirling(x);
        }
        double prod = 1;
        double y = x;
        while (y < 15) {
            prod *= y;
            y += 1;
        }
        return stirling(y) - Math.log(prod);
    }

    /** The gamma function, with its sign for negative arguments; poles give NaN. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) time and memory",
            accuracy = "relative 1e-13 for 0.5 <= x <= 170.5 (worst measured 1.2e-14), tested against mpmath")
    public static double gamma(double x) {
        if (x != x || (x <= 0 && x == Math.rint(x))) {
            return Double.NaN;
        }
        if (x > 171.7) {
            return Double.POSITIVE_INFINITY;
        }
        if (x == Math.rint(x) && x <= 23) {
            double f = 1;
            for (int i = 2; i < (int) x; i++) {
                f *= i;
            }
            return f;
        }
        if (x >= 0.5 && x < 15) { // exact recurrence from the Stirling value at 15 or more keeps the product error to a few u
            double prod = 1;
            double y = x;
            while (y < 15) {
                prod *= y;
                y += 1;
            }
            return Math.exp(stirling(y)) / prod;
        }
        double sign = 1;
        if (x < 0 && ((long) Math.floor(x) & 1L) == 1L) {
            sign = -1;
        }
        return sign * Math.exp(lnGamma(x));
    }

    /** The digamma function, the derivative of lnGamma; poles give NaN. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) time and memory",
            accuracy = "relative 1e-14 (worst measured 2e-16) away from its zero near 1.4616, tested against mpmath; Commons Math 3.6.1 digamma is only good to 3e-9")
    public static double digamma(double x) {
        if (x != x || (x <= 0 && x == Math.rint(x))) {
            return Double.NaN;
        }
        if (x < 0) {
            return digamma(1 - x) - Math.PI * cosPi(x) / sinPi(x);
        }
        double acc = 0;
        while (x < 10) {
            acc -= 1.0 / x;
            x += 1;
        }
        double xx = 1.0 / (x * x);
        double series = xx * (1.0 / 12 - xx * (1.0 / 120 - xx * (1.0 / 252 - xx * (1.0 / 240 - xx * (1.0 / 132 - xx * (691.0 / 32760 - xx / 12))))));
        return acc + Math.log(x) - 0.5 / x - series;
    }

    /** ln B(a, b) = lnGamma(a) + lnGamma(b) - lnGamma(a + b), for positive a and b. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) time and memory",
            accuracy = "relative 1e-13 (worst measured 1e-15) for the tested range up to a + b = 4000, tested against mpmath")
    public static double lnBeta(double a, double b) {
        if (!(a > 0) || !(b > 0)) {
            return Double.NaN;
        }
        return lnGamma(a) + lnGamma(b) - lnGamma(a + b);
    }

    /** The error of Stirling's formula, lnGamma(n + 1) - (n + 1/2) ln n + n - ln sqrt(2 pi), for n &gt; 0. */
    public static double stirlerr(double n) {
        if (n <= 15) {
            return lnGamma(n + 1) - (n + 0.5) * Math.log(n) + n - LN_SQRT_2PI;
        }
        double nn = n * n;
        if (n > 500) {
            return (1.0 / 12 - 1.0 / 360 / nn) / n;
        }
        if (n > 80) {
            return (1.0 / 12 - (1.0 / 360 - 1.0 / 1260 / nn) / nn) / n;
        }
        if (n > 35) {
            return (1.0 / 12 - (1.0 / 360 - (1.0 / 1260 - 1.0 / 1680 / nn) / nn) / nn) / n;
        }
        return (1.0 / 12 - (1.0 / 360 - (1.0 / 1260 - (1.0 / 1680 - 1.0 / 1188 / nn) / nn) / nn) / nn) / n;
    }

    /** The deviance term x ln(x / np) + np - x, computed without cancellation when x is close to np (Loader, 2000). */
    public static double bd0(double x, double np) {
        if (Math.abs(x - np) < 0.1 * (x + np)) {
            double v = (x - np) / (x + np);
            double s = (x - np) * v;
            double ej = 2 * x * v;
            v *= v;
            for (int j = 1; j < 1000; j++) {
                ej *= v;
                double s1 = s + ej / (2 * j + 1);
                if (s1 == s) {
                    return s1;
                }
                s = s1;
            }
            return s;
        }
        return x * Math.log(x / np) + np - x;
    }

    /** The Poisson mass exp(-lambda) lambda^x / Gamma(x + 1) for real x &gt; 0, without the cancellation of the direct form. */
    public static double dpoisRaw(double x, double lambda) {
        if (lambda == 0) {
            return x == 0 ? 1 : 0;
        }
        if (x == 0) {
            return Math.exp(-lambda);
        }
        return Math.exp(-stirlerr(x) - bd0(x, lambda)) / Math.sqrt(2 * Math.PI * x);
    }

    // ----------------------------------------------------------------------------------------------------------------------------------
    // incomplete gamma

    /** x^a e^-x / Gamma(a) = a * dpoisRaw(a, x). */
    private static double gammaPrefactor(double a, double x) {
        return a * dpoisRaw(a, x);
    }

    /** P(a, x) by the series sum x^n / (a + 1)_n times the Poisson mass at a. */
    private static double gammaSeries(double a, double x) {
        double term = 1;
        double sum = 1;
        double ap = a;
        for (int n = 0; n < 1_000_000; n++) {
            ap += 1;
            term *= x / ap;
            sum += term;
            if (term < sum * EPS * 0.5) {
                break;
            }
        }
        return dpoisRaw(a, x) * sum;
    }

    /** Q(a, x) by the continued fraction of Legendre evaluated with the modified Lentz method; for x &gt; a + 1. */
    private static double gammaFraction(double a, double x, double prefactor) {
        double b = x + 1 - a;
        double c = 1 / TINY;
        double d = 1 / b;
        double h = d;
        for (int i = 1; i < 1_000_000; i++) {
            double an = -i * (i - a);
            b += 2;
            d = an * d + b;
            if (Math.abs(d) < TINY) {
                d = TINY;
            }
            c = b + an / c;
            if (Math.abs(c) < TINY) {
                c = TINY;
            }
            d = 1 / d;
            double del = d * c;
            h *= del;
            if (Math.abs(del - 1) < EPS) {
                break;
            }
        }
        return prefactor * h;
    }

    /** The regularised lower incomplete gamma function P(a, x) = (1 / Gamma(a)) times the integral of t^(a-1) e^-t from 0 to x. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(sqrt(a)) iterations for large a, O(1) memory",
            accuracy = "relative 1e-13 for a from 0.1 to 1e4 (worst measured 5.5e-14), tested against mpmath on a grid of a and x/a")
    public static double regularizedGammaP(double a, double x) {
        if (!(a > 0) || x != x || x < 0) {
            return Double.NaN;
        }
        if (x == 0) {
            return 0;
        }
        if (Double.isInfinite(x)) {
            return 1;
        }
        if (x < a + 1) {
            return gammaSeries(a, x);
        }
        return 1 - gammaFraction(a, x, gammaPrefactor(a, x));
    }

    /** The regularised upper incomplete gamma function Q(a, x) = 1 - P(a, x), accurate in the upper tail. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(sqrt(a)) iterations for large a, O(1) memory",
            accuracy = "relative 1e-13 for a from 0.1 to 1e4 including the far tail (worst measured 3.6e-14), tested against mpmath")
    public static double regularizedGammaQ(double a, double x) {
        if (!(a > 0) || x != x || x < 0) {
            return Double.NaN;
        }
        if (x == 0) {
            return 1;
        }
        if (Double.isInfinite(x)) {
            return 0;
        }
        if (x < a + 1) {
            return 1 - gammaSeries(a, x);
        }
        return gammaFraction(a, x, gammaPrefactor(a, x));
    }

    // ----------------------------------------------------------------------------------------------------------------------------------
    // error function

    /** exp(-z^2) with the square split so that the rounding error of z^2 does not reach the result. */
    private static double expNegSquare(double z) {
        double zh = Math.rint(z * 16) / 16;
        return Math.exp(-zh * zh) * Math.exp(-(z - zh) * (z + zh));
    }

    private static double erfcLarge(double z) { // z >= 1.5: Q(1/2, z^2) with the exact prefactor z e^-z^2 / sqrt(pi)
        double x = z * z;
        double b = x + 0.5;
        double c = 1 / TINY;
        double d = 1 / b;
        double h = d;
        for (int i = 1; i < 10_000; i++) {
            double an = -i * (i - 0.5);
            b += 2;
            d = an * d + b;
            if (Math.abs(d) < TINY) {
                d = TINY;
            }
            c = b + an / c;
            if (Math.abs(c) < TINY) {
                c = TINY;
            }
            d = 1 / d;
            double del = d * c;
            h *= del;
            if (Math.abs(del - 1) < EPS) {
                break;
            }
        }
        return z / SQRT_PI * expNegSquare(z) * h;
    }

    private static double erfSmall(double z) { // |z| < 1.5: 2 z e^-z^2 / sqrt(pi) * sum (2 z^2)^n / (1 3 5 ... (2n + 1)), all terms positive
        double zz2 = 2 * z * z;
        double term = 1;
        double sum = 1;
        for (int n = 1; n < 200; n++) {
            term *= zz2 / (2 * n + 1);
            sum += term;
            if (term < sum * EPS * 0.25) {
                break;
            }
        }
        return 2 * z / SQRT_PI * Math.exp(-z * z) * sum;
    }

    /** The error function, 2 / sqrt(pi) times the integral of e^(-t^2) from 0 to x. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) time and memory",
            accuracy = "relative 1e-15 (worst measured 2.5e-16), tested against mpmath at 40 digits")
    public static double erf(double x) {
        if (x != x) {
            return x;
        }
        double z = Math.abs(x);
        double r = z < 1.5 ? erfSmall(z) : (z > 6 ? 1.0 : 1 - erfcLarge(z));
        return x < 0 ? -r : r;
    }

    /** The complementary error function 1 - erf(x), accurate in the upper tail (down to the underflow of the double range). */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) time and memory",
            accuracy = "relative 1e-14 out to x = 27 (worst measured 8e-15), tested against mpmath at 40 digits")
    public static double erfc(double x) {
        if (x != x) {
            return x;
        }
        if (x < 0) {
            return 2 - erfc(-x);
        }
        if (x < 1.5) {
            return 1 - erfSmall(x);
        }
        if (x > 27.3) {
            return 0;
        }
        return erfcLarge(x);
    }

    /** P(Z &gt; x) for x &gt;= 3 by the continued fraction for Mills' ratio (Lentz), with the exponent split so that x^2 / 2 is not rounded. */
    private static double normalTail(double x) {
        double f = x;
        double c = x;
        double d = 0;
        for (int n = 1; n < 5000; n++) {
            d = x + n * d;
            c = x + n / c;
            d = 1 / d;
            double delta = c * d;
            f *= delta;
            if (Math.abs(delta - 1) < EPS) {
                break;
            }
        }
        double xh = Math.rint(x * 16) / 16;
        return Math.exp(-0.5 * xh * xh) * Math.exp(-0.5 * (x - xh) * (x + xh)) / (SQRT_2PI * f);
    }

    /** The standard normal cumulative distribution function. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) time and memory",
            accuracy = "relative 3e-15 in both tails (Mills' continued fraction beyond 3 standard deviations, erfc inside), tested against mpmath")
    public static double normalCdf(double x) {
        if (x != x) {
            return x;
        }
        if (x < -3) {
            return normalTail(-x);
        }
        if (x > 3) {
            return 1 - normalTail(x);
        }
        return 0.5 * erfc(-x / SQRT2);
    }

    // Acklam's rational approximation (relative error 1.2e-9), the start of the refinement of normalQuantile
    private static final double[] A = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
        -3.066479806614716e+01, 2.506628277459239e+00};
    private static final double[] B = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
        -1.328068155288572e+01};
    private static final double[] C = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
        4.374664141464968e+00, 2.938163982698783e+00};
    private static final double[] D = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};

    /** The quantile of the standard normal distribution: the x with normalCdf(x) = p. For p &lt; 0 or p &gt; 1 NaN; 0 and 1 give -/+ infinity. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) time and memory (a rational start and two Halley steps)",
            accuracy = "relative 2e-15 from p = 1e-300 up to 1 - 1e-12 (the upper half by symmetry, exact in 1 - p for p >= 0.5; worst measured 7e-16), tested against mpmath")
    public static double normalQuantile(double p) {
        if (p != p || p < 0 || p > 1) {
            return Double.NaN;
        }
        if (p == 0) {
            return Double.NEGATIVE_INFINITY;
        }
        if (p == 1) {
            return Double.POSITIVE_INFINITY;
        }
        if (p > 0.5) {
            return -normalQuantile(1 - p);
        }
        if (p == 0.5) {
            return 0;
        }
        double x;
        if (p < 0.02425) {
            double q = Math.sqrt(-2 * Math.log(p));
            x = (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1);
        } else {
            double q = p - 0.5;
            double r = q * q;
            x = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
                    / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1);
        }
        for (int i = 0; i < 3; i++) { // Halley's method on the relative error of the cdf
            double e = (normalCdf(x) - p) * SQRT_2PI * Math.exp(0.5 * x * x);
            double step = e / (1 + 0.5 * x * e);
            if (Double.isNaN(step) || Double.isInfinite(step)) {
                break;
            }
            x -= step;
            if (Math.abs(step) < 1e-16 * Math.abs(x)) {
                break;
            }
        }
        return x;
    }

    /** The inverse complementary error function: the x with erfc(x) = c, for c in [0, 2]. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) time and memory",
            accuracy = "relative 2e-15 including c down to 1e-300 (worst measured 1.1e-15), tested against mpmath")
    public static double erfcInv(double c) {
        if (c != c || c < 0 || c > 2) {
            return Double.NaN;
        }
        return -normalQuantile(c / 2) / SQRT2;
    }

    /** The inverse error function: the x with erf(x) = y, for y in [-1, 1]. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) time and memory",
            accuracy = "relative 2e-15, including y near 0 (Halley on erf) and near 1 (through erfcInv of the exact 1 - y), tested against mpmath")
    public static double erfInv(double y) {
        if (y != y || y < -1 || y > 1) {
            return Double.NaN;
        }
        if (y < 0) {
            return -erfInv(-y);
        }
        if (y == 0) {
            return 0;
        }
        if (y >= 0.5) {
            return erfcInv(1 - y);
        }
        double z = SQRT_PI / 2 * (y + Math.PI * y * y * y / 12 + 7 * Math.PI * Math.PI * Math.pow(y, 5) / 480
                + 127 * Math.PI * Math.PI * Math.PI * Math.pow(y, 7) / 40320);
        for (int i = 0; i < 4; i++) {
            double f = erf(z) - y;
            double step = f / (2 / SQRT_PI * Math.exp(-z * z) + z * f);
            z -= step;
            if (Math.abs(step) < 1e-16 * Math.abs(z)) {
                break;
            }
        }
        return z;
    }

    // ----------------------------------------------------------------------------------------------------------------------------------
    // incomplete beta

    private static double betaFraction(double x, double a, double b) { // modified Lentz on the continued fraction of the incomplete beta
        double qab = a + b;
        double qap = a + 1;
        double qam = a - 1;
        double c = 1;
        double d = 1 - qab * x / qap;
        if (Math.abs(d) < TINY) {
            d = TINY;
        }
        d = 1 / d;
        double h = d;
        for (int m = 1; m < 1_000_000; m++) {
            int m2 = 2 * m;
            double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1 + aa * d;
            if (Math.abs(d) < TINY) {
                d = TINY;
            }
            c = 1 + aa / c;
            if (Math.abs(c) < TINY) {
                c = TINY;
            }
            d = 1 / d;
            h *= d * c;
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1 + aa * d;
            if (Math.abs(d) < TINY) {
                d = TINY;
            }
            c = 1 + aa / c;
            if (Math.abs(c) < TINY) {
                c = TINY;
            }
            d = 1 / d;
            double del = d * c;
            h *= del;
            if (Math.abs(del - 1) < EPS) {
                break;
            }
        }
        return h;
    }

    /** x^a (1-x)^b / B(a, b), by the saddle-point form for large parameters. */
    private static double betaPrefactor(double x, double a, double b) {
        double ab = a + b;
        if (a + b < 30) {
            return Math.exp(a * Math.log(x) + b * Math.log1p(-x) - lnBeta(a, b));
        }
        // B(a, b)^-1 x^a (1-x)^b = sqrt(a b / (2 pi (a + b))) exp(stirlerr(ab) - stirlerr(a) - stirlerr(b) - bd0(a, ab x) - bd0(b, ab (1-x)))
        double lc = stirlerr(ab) - stirlerr(a) - stirlerr(b) - bd0(a, ab * x) - bd0(b, ab * (1 - x));
        return Math.exp(lc) * Math.sqrt(a * b / (2 * Math.PI * ab));
    }

    /** The regularised incomplete beta function I_x(a, b), the cumulative distribution function of the beta distribution. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(sqrt(max(a, b))) iterations, O(1) memory",
            accuracy = "relative 1e-12 for a, b from 0.5 to 1e3 (worst measured 2.3e-13), tested against mpmath on a grid; the symmetry I_x(a,b) = 1 - I_(1-x)(b,a) picks the stable side")
    public static double regularizedBeta(double x, double a, double b) {
        if (x != x || !(a > 0) || !(b > 0) || x < 0 || x > 1) {
            return Double.NaN;
        }
        if (x == 0) {
            return 0;
        }
        if (x == 1) {
            return 1;
        }
        double front = betaPrefactor(x, a, b);
        if (x < (a + 1) / (a + b + 2)) {
            return front * betaFraction(x, a, b) / a;
        }
        return 1 - front * betaFraction(1 - x, b, a) / b;
    }

    /** The upper incomplete beta 1 - I_x(a, b), accurate when it is small. */
    public static double regularizedBetaUpper(double x, double a, double b) {
        if (x != x || !(a > 0) || !(b > 0) || x < 0 || x > 1) {
            return Double.NaN;
        }
        if (x == 0) {
            return 1;
        }
        if (x == 1) {
            return 0;
        }
        double front = betaPrefactor(x, a, b);
        if (x < (a + 1) / (a + b + 2)) {
            return 1 - front * betaFraction(x, a, b) / a;
        }
        return front * betaFraction(1 - x, b, a) / b;
    }

    // ----------------------------------------------------------------------------------------------------------------------------------
    // inverses of the incomplete functions: safeguarded Newton, bracketing kept

    /** The x with P(a, x) = p: the quantile of the gamma distribution with unit scale. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) evaluations of P on average (Newton with bisection kept as a fallback)",
            accuracy = "P(a, result) = p to relative 1e-12 of min(p, 1 - p) (p below 1/2: on P; above: on Q = 1 - p, exact for p >= 1/2); quantile tables tested against mpmath")
    public static double inverseRegularizedGammaP(double a, double p) {
        if (!(a > 0) || p != p || p < 0 || p > 1) {
            return Double.NaN;
        }
        if (p == 0) {
            return 0;
        }
        if (p == 1) {
            return Double.POSITIVE_INFINITY;
        }
        boolean upper = p > 0.5;
        double target = upper ? 1 - p : p;
        // start: Wilson-Hilferty for a > 1, else a power-law start from the small-x form of P
        double z = normalQuantile(target);
        double x0;
        if (upper) {
            z = -z;
        }
        if (a > 1) {
            double t = 1 - 1 / (9 * a) + z / (3 * Math.sqrt(a));
            x0 = a * t * t * t;
            if (!(x0 > 0)) {
                x0 = Math.exp((Math.log(target * a) + lnGamma(a)) / a);
            }
        } else {
            x0 = Math.exp((Math.log(target) + lnGamma(a + 1)) / a);
        }
        if (upper) { // solving Q(a,x) = target = 1 - p; Q decreases with x
            return solve(x -> regularizedGammaQ(a, x) - target, x -> -gammaPdf(a, x), false, x0, 0, Double.POSITIVE_INFINITY, target);
        }
        return solve(x -> regularizedGammaP(a, x) - target, x -> gammaPdf(a, x), true, x0, 0, Double.POSITIVE_INFINITY, target);
    }

    public static double gammaPdf(double a, double x) {
        return x <= 0 ? (a < 1 ? Double.POSITIVE_INFINITY : (a == 1 ? 1 : 0)) : gammaPrefactor(a, x) / x;
    }

    /** The x with I_x(a, b) = p: the quantile of the beta distribution. */
    @MathFunction(family = "Special", since = "0.1.0", complexity = "O(1) evaluations of I on average (Newton with bisection kept as a fallback)",
            accuracy = "I(result) = p to relative 1e-11 of min(p, 1 - p); for p above 1/2 the equation is solved on the upper tail 1 - p; tested against mpmath")
    public static double inverseRegularizedBeta(double p, double a, double b) {
        if (!(a > 0) || !(b > 0) || p != p || p < 0 || p > 1) {
            return Double.NaN;
        }
        if (p == 0) {
            return 0;
        }
        if (p == 1) {
            return 1;
        }
        boolean upper = p > 0.5;
        double target = upper ? 1 - p : p;
        double mean = a / (a + b);
        double sd = Math.sqrt(a * b / ((a + b) * (a + b) * (a + b + 1)));
        double z = normalQuantile(target) * (upper ? -1 : 1);
        double x0 = Math.min(Math.max(mean + z * sd, 1e-10), 1 - 1e-10);
        if (upper) {
            return solve(x -> regularizedBetaUpper(x, a, b) - target, x -> -betaPdf(a, b, x), false, x0, 0, 1, target);
        }
        return solve(x -> regularizedBeta(x, a, b) - target, x -> betaPdf(a, b, x), true, x0, 0, 1, target);
    }

    public static double betaPdf(double a, double b, double x) {
        if (x <= 0 || x >= 1) {
            return 0;
        }
        return betaPrefactor(x, a, b) / (x * (1 - x));
    }

    /**
     * Root of a monotone function {@code f} (with derivative {@code df}) in {@code (lo, hi)}: Newton steps kept inside a shrinking bracket,
     * bisection (by a fixed ratio towards a zero bound, by doubling towards an infinite one) whenever a step leaves the bracket.
     * {@code scale} is the target the residual is measured against.
     */
    public static double solve(java.util.function.DoubleUnaryOperator f, java.util.function.DoubleUnaryOperator df, boolean increasing, double x0,
            double lo, double hi, double scale) {
        double a = lo;
        double b = hi;
        double x = Math.min(Math.max(x0, lo), hi);
        if (!(x > lo) || !(x < hi) || Double.isNaN(x)) {
            x = Double.isInfinite(hi) ? Math.max(1.0, lo + 1) : 0.5 * (lo + hi);
        }
        for (int it = 0; it < 500; it++) {
            double fx = f.applyAsDouble(x);
            if (fx == 0 || Math.abs(fx) <= 2e-17 * scale) {
                return x;
            }
            if ((fx < 0) == increasing) {
                a = x;
            } else {
                b = x;
            }
            double d = df.applyAsDouble(x);
            double nx = x - fx / d;
            if (!(nx > a && nx < b)) {
                if (Double.isInfinite(b)) {
                    nx = 2 * x;
                } else if (a == 0 && b > 1e-300) {
                    nx = b * 0.01;
                } else {
                    nx = 0.5 * (a + b);
                }
            }
            if (Math.abs(nx - x) <= 8e-16 * Math.abs(x) || nx == x) {
                return nx;
            }
            x = nx;
        }
        return x;
    }
}
