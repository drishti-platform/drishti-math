/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quadrature;

import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.optim.Scalar;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** PREVIEW: Integrals of a function of one variable. Both rules are deterministic; a NaN from the function gives NaN. */
public final class Quadrature {
    /** Gauss-Kronrod 15-point nodes on [-1, 1]: the positive half, descending, the last the centre. */
    private static final double[] XGK = {0.991455371120812639206854697526329, 0.949107912342758524526189684047851, 0.864864423359769072789712788640926,
        0.741531185599394439863864773280788, 0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
        0.207784955007898467600689403773245, 0.0};
    /** The Kronrod weights of those nodes. */
    private static final double[] WGK = {0.022935322010529224963732008058970, 0.063092092629978553290700663189204, 0.104790010322250183839876322541518,
        0.140653259715525918745189590510238, 0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
        0.204432940075298892414161999234649, 0.209482141084727828012999174891714};
    /** The weights of the embedded 7-point Gauss rule (nodes 1, 3, 5 and the centre). */
    private static final double[] WG = {0.129484966168869693270611432679082, 0.279705391489276667901467771423780, 0.381830050505118944950369775488975,
        0.417959183673469387755102040816327};

    private Quadrature() {
    }

    /**
     * PREVIEW: The composite Simpson rule on {@code n} equal intervals ({@code n} even, at least 2):
     * {@code (h / 3) (f0 + 4 f1 + 2 f2 + ... + 4 f(n-1) + fn)}, so cubics are exact. {@code a > b} gives the negative of the integral over
     * {@code [b, a]}; {@code a = b} gives 0. The bounds must be finite.
     */
    @MathFunction(family = "Quadrature", since = "0.4.0", complexity = "n + 1 evaluations, O(1) memory",
            accuracy = "the error of the rule is -(b - a) h^4 f''''(xi) / 180: exact for cubics, against closed forms")
    public static double simpson(Scalar f, double a, double b, int n) {
        Objects.requireNonNull(f, "f");
        if (n < 2 || n % 2 != 0) {
            throw new IllegalArgumentException("simpson needs an even number of intervals of at least 2: " + n);
        }
        if (!Double.isFinite(a) || !Double.isFinite(b)) {
            throw new IllegalArgumentException("simpson needs finite bounds; integrate takes an infinite one");
        }
        if (a == b) {
            return 0;
        }
        double h = (b - a) / n;
        double odd = 0;
        double even = 0;
        for (int i = 1; i < n; i++) {
            double y = f.value(a + i * h);
            if (i % 2 == 1) {
                odd += y;
            } else {
                even += y;
            }
        }
        return (h / 3) * (f.value(a) + 4 * odd + 2 * even + f.value(b));
    }

    /**
     * PREVIEW: The integral of {@code f} over {@code [a, b]} by the adaptive Gauss-Kronrod 7-15 rule: the interval of largest error estimate (the first
     * on a tie) is halved until the total estimate meets the tolerance, or the partition reaches {@code maxIntervals} ({@code converged} false).
     * Either bound may be infinite: {@code [a, inf)} is mapped by {@code x = a + t / (1 - t)}, {@code (-inf, b]} by
     * {@code x = b - (1 - t) / t}, {@code (-inf, inf)} by {@code x = t / (1 - t^2)}. No end point is ever evaluated, so an integrable end-point
     * singularity is handled by the bisection. {@code a > b} gives the negative of the integral over {@code [b, a]}.
     */
    @MathFunction(family = "Quadrature", since = "0.4.0", complexity = "at most 15 (2 maxIntervals - 1) evaluations, O(maxIntervals^2) time beyond them, O(maxIntervals) memory",
            accuracy = "closed-form integrals (finite, infinite and singular end points) to 1e-12 relative, 1e-9 with an end-point singularity; the error returned is an estimate, not a bound")
    public static IntegralResult integrate(Scalar f, double a, double b, IntegrateOptions options) {
        Objects.requireNonNull(f, "f");
        if (options == null) {
            throw new IllegalArgumentException("integrate needs its options: tolerance, relTolerance, maxIntervals");
        }
        if (Double.isNaN(a) || Double.isNaN(b)) {
            throw new IllegalArgumentException("the bounds must not be NaN");
        }
        double abs = options.tolerance();
        double rel = options.relTolerance();
        if (!(abs >= 0) || !(rel >= 0) || !(abs > 0 || rel > 0)) {
            throw new IllegalArgumentException("a tolerance must be positive and neither negative: " + abs + ", " + rel);
        }
        if (options.maxIntervals() < 1) {
            throw new IllegalArgumentException("maxIntervals must be a positive integer: " + options.maxIntervals());
        }
        if (a == b) {
            return new IntegralResult(0, 0, 0, 0, true);
        }
        if (a > b) {
            IntegralResult r = adaptive(f, b, a, options);
            return new IntegralResult(-r.value(), r.error(), r.evaluations(), r.intervals(), r.converged());
        }
        return adaptive(f, a, b, options);
    }

    /** {@code a < b}, options checked: maps an infinite range onto a finite one and bisects. */
    private static IntegralResult adaptive(Scalar f, double a, double b, IntegrateOptions o) {
        int[] count = {0};
        Scalar counted = x -> {
            count[0]++;
            return f.value(x);
        };
        Scalar g;
        double lo;
        double hi;
        if (Double.isFinite(a) && Double.isFinite(b)) {
            g = counted;
            lo = a;
            hi = b;
        } else if (Double.isFinite(a)) {
            g = t -> {
                double u = 1 - t;
                return counted.value(a + t / u) / (u * u);
            };
            lo = 0;
            hi = 1;
        } else if (Double.isFinite(b)) {
            g = t -> counted.value(b - (1 - t) / t) / (t * t);
            lo = 0;
            hi = 1;
        } else {
            g = t -> {
                double u = 1 - t * t;
                return counted.value(t / u) * (1 + t * t) / (u * u);
            };
            lo = -1;
            hi = 1;
        }
        List<Part> parts = new ArrayList<>();
        parts.add(gk15(g, lo, hi));
        double value = parts.get(0).value();
        double error = parts.get(0).error();
        while (true) {
            if (Double.isNaN(value) || Double.isNaN(error)) {
                return new IntegralResult(Double.NaN, Double.NaN, count[0], parts.size(), false);
            }
            if (error <= Math.max(o.tolerance(), o.relTolerance() * Math.abs(value))) {
                return new IntegralResult(value, error, count[0], parts.size(), true);
            }
            if (parts.size() >= o.maxIntervals()) {
                return new IntegralResult(value, error, count[0], parts.size(), false);
            }
            int worst = 0;
            for (int i = 1; i < parts.size(); i++) {
                if (parts.get(i).error() > parts.get(worst).error()) {
                    worst = i;
                }
            }
            Part p = parts.get(worst);
            double mid = 0.5 * (p.a() + p.b());
            if (!(mid > p.a() && mid < p.b())) {
                return new IntegralResult(value, error, count[0], parts.size(), false);
            }
            parts.set(worst, gk15(g, p.a(), mid));
            parts.add(worst + 1, gk15(g, mid, p.b()));
            value = total(parts, false);
            error = total(parts, true);
        }
    }

    private record Part(double a, double b, double value, double error) {
    }

    /** The Kronrod estimate on {@code [a, b]} and its distance from the Gauss estimate. */
    private static Part gk15(Scalar g, double a, double b) {
        double c = 0.5 * (a + b);
        double h = 0.5 * (b - a);
        double fc = g.value(c);
        double k = WGK[7] * fc;
        double gauss = WG[3] * fc;
        for (int j = 0; j < 7; j++) {
            double dx = h * XGK[j];
            double s = g.value(c - dx) + g.value(c + dx);
            k += WGK[j] * s;
            if (j % 2 == 1) {
                gauss += WG[(j - 1) / 2] * s;
            }
        }
        return new Part(a, b, k * h, Math.abs((k - gauss) * h));
    }

    /** The Neumaier sum of the values, or of the error estimates, of the intervals. */
    private static double total(List<Part> parts, boolean errors) {
        double s = 0;
        double c = 0;
        for (Part p : parts) {
            double v = errors ? p.error() : p.value();
            double t = s + v;
            c += Math.abs(s) >= Math.abs(v) ? (s - t) + v : (v - t) + s;
            s = t;
        }
        return s + c;
    }
}
