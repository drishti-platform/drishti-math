/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Vec;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Optimisation and root finding on numbers: Brent's root finder and minimiser for one variable, the Nelder-Mead simplex (no derivatives),
 * L-BFGS (large smooth problems), Levenberg-Marquardt (least squares), and dense linear and quadratic programs for small constrained
 * problems. Every function is deterministic: the same inputs give the same bits.
 */
public final class Optimise {
    private static final double EPS = Math.ulp(1.0);

    private Optimise() {
    }

    // ---------------------------------------------------------------- one variable

    /**
     * A root of {@code f} in {@code [a, b]} by Brent's method (bisection, secant and inverse quadratic interpolation, never worse than
     * bisection). {@code f(a)} and {@code f(b)} must differ in sign (or one of them be zero).
     */
    @MathFunction(family = "Optimise", since = "0.1.0", complexity = "at most about 3 log2((b - a) / tolerance) evaluations; O(1) memory",
            accuracy = "the root is within 2 eps |x| + tolerance / 2 of an exact root of the bracket")
    public static RootResult findRoot(Scalar f, double a, double b, double tolerance) {
        if (!(tolerance > 0) || !Double.isFinite(a) || !Double.isFinite(b)) {
            throw new IllegalArgumentException("the bracket must be finite and the tolerance positive");
        }
        double fa = f.value(a);
        double fb = f.value(b);
        if (fa == 0) {
            return new RootResult(a, 0, 0, true);
        }
        if (fb == 0) {
            return new RootResult(b, 0, 0, true);
        }
        if (fa * fb > 0 || Double.isNaN(fa * fb)) {
            throw new MathException("the function has the same sign at both ends of [" + a + ", " + b + "]: " + fa + " and " + fb);
        }
        double c = a;
        double fc = fa;
        double d = b - a;
        double e = d;
        for (int it = 1; it <= 300; it++) {
            if (fb * fc > 0) {
                c = a;
                fc = fa;
                d = b - a;
                e = d;
            }
            if (Math.abs(fc) < Math.abs(fb)) {
                a = b;
                b = c;
                c = a;
                fa = fb;
                fb = fc;
                fc = fa;
            }
            double tol1 = 2 * EPS * Math.abs(b) + 0.5 * tolerance;
            double xm = 0.5 * (c - b);
            if (Math.abs(xm) <= tol1 || fb == 0) {
                return new RootResult(b, fb, it, true);
            }
            if (Math.abs(e) >= tol1 && Math.abs(fa) > Math.abs(fb)) {
                double s = fb / fa;
                double p;
                double q;
                if (a == c) {
                    p = 2 * xm * s;
                    q = 1 - s;
                } else {
                    q = fa / fc;
                    double r = fb / fc;
                    p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1));
                    q = (q - 1) * (r - 1) * (s - 1);
                }
                if (p > 0) {
                    q = -q;
                }
                p = Math.abs(p);
                if (2 * p < Math.min(3 * xm * q - Math.abs(tol1 * q), Math.abs(e * q))) {
                    e = d;
                    d = p / q;
                } else {
                    d = xm;
                    e = d;
                }
            } else {
                d = xm;
                e = d;
            }
            a = b;
            fa = fb;
            b += Math.abs(d) > tol1 ? d : Math.copySign(tol1, xm);
            fb = f.value(b);
        }
        return new RootResult(b, fb, 300, false);
    }

    /**
     * The minimiser of {@code f} in {@code [a, b]} by Brent's method (golden section with parabolic interpolation). It finds a local minimum
     * of a unimodal function; the position is accurate to about {@code sqrt(eps)} relative, the limit of any method that compares values.
     */
    @MathFunction(family = "Optimise", since = "0.1.0", complexity = "about 10 to 40 evaluations; O(1) memory",
            accuracy = "position within 1.5e-8 |x| + tolerance / 3 of a local minimum of a smooth function")
    public static MinResult minimiseScalar(Scalar f, double a, double b, double tolerance) {
        if (!(a < b) || !(tolerance > 0)) {
            throw new IllegalArgumentException("need a < b and a positive tolerance");
        }
        final double golden = 0.3819660112501051;
        double sqrtEps = Math.sqrt(EPS);
        double x = a + golden * (b - a);
        double w = x;
        double v = x;
        double fx = f.value(x);
        double fw = fx;
        double fv = fx;
        double d = 0;
        double e = 0;
        int evals = 1;
        for (int it = 1; it <= 500; it++) {
            double xm = 0.5 * (a + b);
            double tol1 = sqrtEps * Math.abs(x) + tolerance / 3;
            double tol2 = 2 * tol1;
            if (Math.abs(x - xm) <= tol2 - 0.5 * (b - a)) {
                return new MinResult(new double[] {x}, fx, it, evals, true);
            }
            boolean golden_ = true;
            if (Math.abs(e) > tol1) {
                double r = (x - w) * (fx - fv);
                double q = (x - v) * (fx - fw);
                double p = (x - v) * q - (x - w) * r;
                q = 2 * (q - r);
                if (q > 0) {
                    p = -p;
                }
                q = Math.abs(q);
                double etemp = e;
                e = d;
                if (!(Math.abs(p) >= Math.abs(0.5 * q * etemp) || p <= q * (a - x) || p >= q * (b - x))) {
                    d = p / q;
                    double u = x + d;
                    if (u - a < tol2 || b - u < tol2) {
                        d = Math.copySign(tol1, xm - x);
                    }
                    golden_ = false;
                }
            }
            if (golden_) {
                e = x >= xm ? a - x : b - x;
                d = golden * e;
            }
            double u = Math.abs(d) >= tol1 ? x + d : x + Math.copySign(tol1, d);
            double fu = f.value(u);
            evals++;
            if (fu <= fx) {
                if (u >= x) {
                    a = x;
                } else {
                    b = x;
                }
                v = w;
                w = x;
                x = u;
                fv = fw;
                fw = fx;
                fx = fu;
            } else {
                if (u < x) {
                    a = u;
                } else {
                    b = u;
                }
                if (fu <= fw || w == x) {
                    v = w;
                    w = u;
                    fv = fw;
                    fw = fu;
                } else if (fu <= fv || v == x || v == w) {
                    v = u;
                    fv = fu;
                }
            }
        }
        return new MinResult(new double[] {x}, fx, 500, evals, false);
    }

    // ---------------------------------------------------------------- Nelder-Mead

    /**
     * Minimises {@code f} from {@code start} by the Nelder-Mead simplex (reflection 1, expansion 2, contraction 1/2, shrink 1/2), restarted
     * from the best point while a restart still improves the value (see {@link NelderMeadOptions}). It needs no derivatives and
     * tolerates noise at the level of the tolerances; it is slow in many variables (use it up to about ten) and can stall on ridges,
     * which is what the restarts are for.
     */
    @MathFunction(family = "Optimise", since = "0.1.0", complexity = "O(n) evaluations per iteration, O(n^2) memory",
            accuracy = "value within fTolerance of a local minimum on smooth problems; the point is accurate to about sqrt(fTolerance) relative on a non-degenerate minimum (the Rosenbrock and Powell tables)")
    public static MinResult nelderMead(Objective f, double[] start, NelderMeadOptions options) {
        int d = start.length;
        if (d == 0) {
            throw new IllegalArgumentException("no variables");
        }
        double[] x = start.clone();
        int[] counts = new int[1];
        double best = f.value(x);
        counts[0]++;
        int iterations = 0;
        boolean converged = false;
        for (int run = 0; run < Math.max(1, options.maxRuns()); run++) {
            double[] result = new double[d];
            int[] info = new int[2];
            double fv = simplex(f, x, run == 0 ? options.step() : options.restartStep(), options, result, info, counts);
            iterations += info[0];
            converged = info[1] == 1;
            boolean improved = best - fv > 1e-12 * (1.0 + Math.abs(best));
            if (fv <= best) {
                best = fv;
                x = result;
            }
            if (!improved && run > 0) {
                break;
            }
        }
        return new MinResult(x, best, iterations, counts[0], converged);
    }

    /** One simplex run from {@code start}; the best vertex goes to {@code out}, {@code info} gets the iterations and 1 when converged. */
    private static double simplex(Objective f, double[] start, double step, NelderMeadOptions o, double[] out, int[] info, int[] counts) {
        int d = start.length;
        double[][] v = new double[d + 1][];
        double[] fv = new double[d + 1];
        v[0] = start.clone();
        for (int i = 1; i <= d; i++) {
            v[i] = start.clone();
            v[i][i - 1] += step;
        }
        for (int i = 0; i <= d; i++) {
            fv[i] = f.value(v[i]);
        }
        counts[0] += d + 1;
        int it = 0;
        boolean done = false;
        for (; it < o.maxIterations() && !done; it++) {
            Integer[] idx = new Integer[d + 1];
            for (int i = 0; i <= d; i++) {
                idx[i] = i;
            }
            final double[] ff = fv;
            Arrays.sort(idx, (a, b) -> Double.compare(ff[a], ff[b]));
            double[][] nv = new double[d + 1][];
            double[] nf = new double[d + 1];
            for (int i = 0; i <= d; i++) {
                nv[i] = v[idx[i]];
                nf[i] = fv[idx[i]];
            }
            v = nv;
            fv = nf;
            double size = 0;
            for (int i = 1; i <= d; i++) {
                for (int j = 0; j < d; j++) {
                    size = Math.max(size, Math.abs(v[i][j] - v[0][j]));
                }
            }
            if (fv[d] - fv[0] <= o.fTolerance() * (1.0 + Math.abs(fv[0])) && size <= o.xTolerance()) {
                done = true;
                break;
            }
            double[] c = new double[d];
            for (int i = 0; i < d; i++) {
                for (int j = 0; j < d; j++) {
                    c[j] += v[i][j] / d;
                }
            }
            double[] xr = along(c, v[d], 1.0);
            double fr = f.value(xr);
            counts[0]++;
            if (fr < fv[0]) {
                double[] xe = along(c, v[d], 2.0);
                double fe = f.value(xe);
                counts[0]++;
                if (fe < fr) {
                    v[d] = xe;
                    fv[d] = fe;
                } else {
                    v[d] = xr;
                    fv[d] = fr;
                }
            } else if (fr < fv[d - 1]) {
                v[d] = xr;
                fv[d] = fr;
            } else {
                double[] xc = fr < fv[d] ? along(c, v[d], 0.5) : along(c, v[d], -0.5);
                double fc = f.value(xc);
                counts[0]++;
                if (fc < Math.min(fr, fv[d])) {
                    v[d] = xc;
                    fv[d] = fc;
                } else {
                    for (int i = 1; i <= d; i++) {
                        for (int j = 0; j < d; j++) {
                            v[i][j] = v[0][j] + 0.5 * (v[i][j] - v[0][j]);
                        }
                        fv[i] = f.value(v[i]);
                    }
                    counts[0] += d;
                }
            }
        }
        int best = 0;
        for (int i = 1; i <= d; i++) {
            if (fv[i] < fv[best]) {
                best = i;
            }
        }
        System.arraycopy(v[best], 0, out, 0, d);
        info[0] = it;
        info[1] = done ? 1 : 0;
        return fv[best];
    }

    /** The point {@code c + t (c - worst)}: reflection t = 1, expansion 2, outside contraction 0.5, inside contraction -0.5. */
    private static double[] along(double[] c, double[] worst, double t) {
        double[] p = new double[c.length];
        for (int j = 0; j < c.length; j++) {
            p[j] = c[j] + t * (c[j] - worst[j]);
        }
        return p;
    }

    // ---------------------------------------------------------------- gradients and L-BFGS

    /** The gradient of {@code f} at {@code x} by central differences with steps {@code cbrt(eps) max(1, |x_i|)}. */
    @MathFunction(family = "Optimise", since = "0.1.0", complexity = "2n evaluations; O(n) memory",
            accuracy = "relative error about eps^(2/3) (3.7e-11) times the third derivative scale on smooth functions")
    public static double[] numericalGradient(Objective f, double[] x) {
        double[] g = new double[x.length];
        central(f, x.clone(), g);
        return g;
    }

    private static void central(Objective f, double[] x, double[] g) {
        double base = Math.cbrt(EPS);
        for (int i = 0; i < x.length; i++) {
            double xi = x[i];
            double h = base * Math.max(1.0, Math.abs(xi));
            x[i] = xi + h;
            double up = f.value(x);
            x[i] = xi - h;
            double down = f.value(x);
            x[i] = xi;
            g[i] = (up - down) / (2 * h);
        }
    }

    /**
     * Minimises a smooth function by limited-memory BFGS: the inverse Hessian is built from the last {@code memory} steps by the two-loop
     * recursion, the step length satisfies the strong Wolfe conditions (so the curvature pairs are always usable). {@code gradient} may
     * be null, then central differences are used (2n evaluations per gradient).
     */
    @MathFunction(family = "Optimise", since = "0.1.0", complexity = "O(n memory) work per iteration plus the gradient and 1 to 5 function evaluations; O(n memory) memory",
            accuracy = "the gradient's largest component is at most gradientTolerance max(1, |f|) at convergence (the Rosenbrock and quadratic tables)")
    public static MinResult lbfgs(Objective f, GradientFn gradient, double[] start, LbfgsOptions options) {
        int n = start.length;
        int mem = Math.max(1, options.memory());
        double[] x = start.clone();
        double[] g = new double[n];
        int[] evals = new int[1];
        double fx = evaluate(f, gradient, x, g, evals);
        double[][] s = new double[mem][];
        double[][] y = new double[mem][];
        double[] rho = new double[mem];
        int stored = 0;
        int head = 0;
        for (int it = 0; it < options.maxIterations(); it++) {
            if (norm(g) <= options.gradientTolerance() * Math.max(1.0, Math.abs(fx))) {
                return new MinResult(x, fx, it, evals[0], true);
            }
            double[] q = g.clone();
            double[] alpha = new double[mem];
            for (int k = 0; k < stored; k++) {
                int i = (head - 1 - k + 2 * mem) % mem;
                alpha[i] = rho[i] * dot(s[i], q);
                for (int j = 0; j < n; j++) {
                    q[j] -= alpha[i] * y[i][j];
                }
            }
            if (stored > 0) {
                int last = (head - 1 + mem) % mem;
                double gamma = dot(s[last], y[last]) / dot(y[last], y[last]);
                for (int j = 0; j < n; j++) {
                    q[j] *= gamma;
                }
            }
            for (int k = stored - 1; k >= 0; k--) {
                int i = (head - 1 - k + 2 * mem) % mem;
                double beta = rho[i] * dot(y[i], q);
                for (int j = 0; j < n; j++) {
                    q[j] += s[i][j] * (alpha[i] - beta);
                }
            }
            double[] p = new double[n];
            for (int j = 0; j < n; j++) {
                p[j] = -q[j];
            }
            double d0 = dot(g, p);
            if (!(d0 < 0)) { // not a descent direction: restart from steepest descent
                stored = 0;
                for (int j = 0; j < n; j++) {
                    p[j] = -g[j];
                }
                d0 = -dot(g, g);
            }
            double[] xt = new double[n];
            double[] gt = new double[n];
            double[] found = wolfe(f, gradient, x, fx, p, d0, it == 0 && stored == 0 ? Math.min(1.0, 1.0 / length(g)) : 1.0, xt, gt, evals);
            if (found == null) {
                if (stored > 0) { // the memory misled the direction: retry from steepest descent once
                    stored = 0;
                    continue;
                }
                return new MinResult(x, fx, it, evals[0], false);
            }
            double ft = found[1];
            double[] sk = new double[n];
            double[] yk = new double[n];
            for (int j = 0; j < n; j++) {
                sk[j] = xt[j] - x[j];
                yk[j] = gt[j] - g[j];
            }
            double sy = dot(sk, yk);
            if (sy > 1e-12 * length(sk) * length(yk)) {
                s[head] = sk;
                y[head] = yk;
                rho[head] = 1.0 / sy;
                head = (head + 1) % mem;
                stored = Math.min(stored + 1, mem);
            }
            x = xt;
            g = gt;
            fx = ft;
        }
        return new MinResult(x, fx, options.maxIterations(), evals[0], false);
    }

    private static double evaluate(Objective f, GradientFn gradient, double[] x, double[] g, int[] evals) {
        double v = f.value(x);
        evals[0]++;
        if (gradient != null) {
            gradient.gradient(x, g);
        } else {
            central(f, x, g);
            evals[0] += 2 * x.length;
        }
        return v;
    }

    /** A step length satisfying the strong Wolfe conditions as {@code {step, value}}, with the point and gradient in {@code xt}, {@code gt}; null if none was found. */
    private static double[] wolfe(Objective f, GradientFn grad, double[] x, double f0, double[] p, double d0, double first,
            double[] xt, double[] gt, int[] evals) {
        double c1 = 1e-4;
        double c2 = 0.9;
        int n = x.length;
        double prev = 0;
        double fPrev = f0;
        double a = first;
        double lo = Double.NaN;
        double hi = Double.NaN;
        double fLo = f0;
        for (int i = 0; i < 25 && Double.isNaN(lo); i++) {
            double[] t = trial(f, grad, x, p, a, xt, gt, evals);
            double fa = t[0];
            double da = dot(gt, p);
            if (!Double.isFinite(fa)) {
                hi = a;
                lo = prev;
                fLo = fPrev;
                break;
            }
            if (fa > f0 + c1 * a * d0 || (i > 0 && fa >= fPrev)) {
                lo = prev;
                hi = a;
                fLo = fPrev;
            } else if (Math.abs(da) <= -c2 * d0) {
                return new double[] {a, fa};
            } else if (da >= 0) {
                lo = a;
                hi = prev;
                fLo = fa;
            } else {
                prev = a;
                fPrev = fa;
                a *= 2;
            }
        }
        if (Double.isNaN(lo)) {
            return null;
        }
        for (int i = 0; i < 40; i++) {
            a = 0.5 * (lo + hi);
            double[] t = trial(f, grad, x, p, a, xt, gt, evals);
            double fa = t[0];
            if (!Double.isFinite(fa) || fa > f0 + c1 * a * d0 || fa >= fLo) {
                hi = a;
            } else {
                double da = dot(gt, p);
                if (Math.abs(da) <= -c2 * d0) {
                    return new double[] {a, fa};
                }
                if (da * (hi - lo) >= 0) {
                    hi = lo;
                }
                lo = a;
                fLo = fa;
            }
            if (Math.abs(hi - lo) < 1e-16 * Math.max(1.0, Math.abs(lo))) {
                break;
            }
        }
        if (lo > 0 && fLo < f0) { // the sufficient decrease alone: take the best point found
            double[] t = trial(f, grad, x, p, lo, xt, gt, evals);
            return new double[] {lo, t[0]};
        }
        return null;
    }

    private static double[] trial(Objective f, GradientFn grad, double[] x, double[] p, double a, double[] xt, double[] gt, int[] evals) {
        for (int j = 0; j < x.length; j++) {
            xt[j] = x[j] + a * p[j];
        }
        double v = evaluate(f, grad, xt, gt, evals);
        return new double[] {v};
    }

    private static double dot(double[] a, double[] b) {
        double s = 0;
        for (int i = 0; i < a.length; i++) {
            s += a[i] * b[i];
        }
        return s;
    }

    private static double length(double[] a) {
        return Math.sqrt(dot(a, a));
    }

    private static double norm(double[] a) {
        double m = 0;
        for (double v : a) {
            m = Math.max(m, Math.abs(v));
        }
        return m;
    }

    // ---------------------------------------------------------------- Levenberg-Marquardt

    /**
     * Minimises {@code 1/2 sum r_i(p)^2} by the Levenberg-Marquardt method: the step solves {@code (J^T J + lambda diag(J^T J)) d = -J^T r},
     * {@code lambda} falls tenfold after a step that lowers the cost and rises tenfold after one that does not. The Jacobian {@code J} is
     * taken by central differences (2n residual evaluations). {@code count} is the number of residuals.
     */
    @MathFunction(family = "Optimise", since = "0.1.0", complexity = "O(count n^2 + n^3) per iteration plus 2n residual evaluations; O(count n) memory",
            accuracy = "parameters of an exactly fitting model to 1e-8 relative, of a noisy fit to the accuracy of the finite-difference Jacobian (the exponential and rational fit tables against scipy)")
    public static MinResult levenbergMarquardt(Residuals residuals, int count, double[] start, LmOptions options) {
        int n = start.length;
        if (n == 0 || count < n) {
            throw new IllegalArgumentException("need at least as many residuals as parameters: " + count + " residuals, " + n + " parameters");
        }
        double[] p = start.clone();
        double[] r = new double[count];
        residuals.evaluate(p, r);
        int evals = 1;
        double cost = 0.5 * dot(r, r);
        if (!Double.isFinite(cost)) {
            throw new MathException("the residuals are not finite at the starting point");
        }
        double lambda = 1e-3;
        double[][] jac = new double[count][n];
        double[] up = new double[count];
        double[] down = new double[count];
        double[] rt = new double[count];
        double hBase = Math.cbrt(EPS);
        for (int it = 1; it <= options.maxIterations(); it++) {
            for (int j = 0; j < n; j++) {
                double pj = p[j];
                double h = hBase * Math.max(1.0, Math.abs(pj));
                p[j] = pj + h;
                residuals.evaluate(p, up);
                p[j] = pj - h;
                residuals.evaluate(p, down);
                p[j] = pj;
                for (int i = 0; i < count; i++) {
                    jac[i][j] = (up[i] - down[i]) / (2 * h);
                }
            }
            evals += 2 * n;
            double[] g = new double[n];
            double[][] a = new double[n][n];
            for (int i = 0; i < count; i++) {
                for (int j = 0; j < n; j++) {
                    g[j] += jac[i][j] * r[i];
                    for (int k = 0; k <= j; k++) {
                        a[j][k] += jac[i][j] * jac[i][k];
                    }
                }
            }
            for (int j = 0; j < n; j++) {
                for (int k = j + 1; k < n; k++) {
                    a[j][k] = a[k][j];
                }
            }
            if (norm(g) <= options.gradientTolerance()) {
                return new MinResult(p, cost, it, evals, true);
            }
            boolean accepted = false;
            for (int tries = 0; tries < 40 && !accepted; tries++) {
                double[][] m = new double[n][];
                for (int j = 0; j < n; j++) {
                    m[j] = a[j].clone();
                    m[j][j] += lambda * Math.max(a[j][j], 1e-12);
                }
                double[] rhs = new double[n];
                for (int j = 0; j < n; j++) {
                    rhs[j] = -g[j];
                }
                double[] delta = solveDense(m, rhs);
                if (delta != null) {
                    double[] pt = new double[n];
                    for (int j = 0; j < n; j++) {
                        pt[j] = p[j] + delta[j];
                    }
                    residuals.evaluate(pt, rt);
                    evals++;
                    double ct = 0.5 * dot(rt, rt);
                    if (Double.isFinite(ct) && ct < cost) {
                        double gain = cost - ct;
                        double stepSize = norm(delta);
                        double scale = 1.0 + norm(p);
                        p = pt;
                        System.arraycopy(rt, 0, r, 0, count);
                        cost = ct;
                        lambda = Math.max(lambda / 10, 1e-15);
                        accepted = true;
                        if (gain <= options.fTolerance() * Math.max(cost, Double.MIN_NORMAL) || stepSize <= options.xTolerance() * scale) {
                            return new MinResult(p, cost, it, evals, true);
                        }
                        continue;
                    }
                }
                lambda *= 10;
                if (lambda > 1e16) {
                    return new MinResult(p, cost, it, evals, norm(g) <= 1e-6 * Math.max(1.0, cost));
                }
            }
            if (!accepted) {
                return new MinResult(p, cost, it, evals, false);
            }
        }
        return new MinResult(p, cost, options.maxIterations(), evals, false);
    }

    /** Solves {@code a x = b} by Gaussian elimination with partial pivoting (the arrays are overwritten); null if singular. */
    private static double[] solveDense(double[][] a, double[] b) {
        int n = b.length;
        double scale = 0;
        for (double[] row : a) {
            for (double v : row) {
                scale = Math.max(scale, Math.abs(v));
            }
        }
        for (int c = 0; c < n; c++) {
            int piv = c;
            for (int r = c + 1; r < n; r++) {
                if (Math.abs(a[r][c]) > Math.abs(a[piv][c])) {
                    piv = r;
                }
            }
            if (!(Math.abs(a[piv][c]) > 1e-14 * scale)) {
                return null;
            }
            double[] t = a[c];
            a[c] = a[piv];
            a[piv] = t;
            double tb = b[c];
            b[c] = b[piv];
            b[piv] = tb;
            for (int r = c + 1; r < n; r++) {
                double m = a[r][c] / a[c][c];
                if (m != 0) {
                    for (int k = c; k < n; k++) {
                        a[r][k] -= m * a[c][k];
                    }
                    b[r] -= m * b[c];
                }
            }
        }
        double[] x = new double[n];
        for (int r = n - 1; r >= 0; r--) {
            double s = b[r];
            for (int k = r + 1; k < n; k++) {
                s -= a[r][k] * x[k];
            }
            x[r] = s / a[r][r];
        }
        return x;
    }

    // ---------------------------------------------------------------- linear and quadratic programs

    /**
     * Solves {@code minimise c.x subject to A_ub x <= b_ub, A_eq x = b_eq, x >= 0} by the two-phase simplex method on a dense tableau with
     * Bland's rule (no cycling). Either constraint block may be null. Meant for small problems (up to a few hundred variables and
     * constraints); it reports infeasible and unbounded problems in the status.
     */
    @MathFunction(family = "Optimise", since = "0.1.0", complexity = "O(rows (rows + n)) per pivot, usually O(rows) pivots; O(rows (rows + n)) memory",
            accuracy = "exact vertex up to the pivot tolerance 1e-9 of the scaled data; the objective of the test problems matches scipy's HiGHS to 1e-9")
    public static ConstrainedResult linearProgram(Vec c, Mat aUb, Vec bUb, Mat aEq, Vec bEq) {
        int n = c.length();
        int mUb = aUb == null ? 0 : aUb.rows();
        int mEq = aEq == null ? 0 : aEq.rows();
        checkBlock(aUb, bUb, n, "inequality");
        checkBlock(aEq, bEq, n, "equality");
        int m = mUb + mEq;
        double[][] rows = new double[m][];
        double[] rhs = new double[m];
        int[] kind = new int[m]; // 0 <=, 1 >=, 2 =
        for (int i = 0; i < m; i++) {
            Mat src = i < mUb ? aUb : aEq;
            int r = i < mUb ? i : i - mUb;
            rows[i] = new double[n];
            for (int j = 0; j < n; j++) {
                rows[i][j] = src.get(r, j);
            }
            rhs[i] = i < mUb ? bUb.get(r) : bEq.get(r);
            kind[i] = i < mUb ? 0 : 2;
            if (rhs[i] < 0) {
                for (int j = 0; j < n; j++) {
                    rows[i][j] = -rows[i][j];
                }
                rhs[i] = -rhs[i];
                kind[i] = kind[i] == 0 ? 1 : 2;
            }
        }
        int slacks = 0;
        int arts = 0;
        for (int i = 0; i < m; i++) {
            slacks += kind[i] == 2 ? 0 : 1;
            arts += kind[i] == 0 ? 0 : 1;
        }
        int cols = n + slacks + arts;
        double[][] t = new double[m + 1][cols + 1];
        int[] basis = new int[m];
        int sc = n;
        int ac = n + slacks;
        for (int i = 0; i < m; i++) {
            System.arraycopy(rows[i], 0, t[i], 0, n);
            t[i][cols] = rhs[i];
            if (kind[i] != 2) {
                t[i][sc] = kind[i] == 0 ? 1 : -1;
                if (kind[i] == 0) {
                    basis[i] = sc;
                }
                sc++;
            }
            if (kind[i] != 0) {
                t[i][ac] = 1;
                basis[i] = ac;
                ac++;
            }
        }
        int[] pivots = new int[1];
        double[] cost = new double[cols];
        for (int j = n + slacks; j < cols; j++) {
            cost[j] = 1;
        }
        setObjective(t, basis, cost, m, cols);
        simplex(t, basis, m, cols, cols, pivots);
        double scale = 1.0;
        for (double v : rhs) {
            scale = Math.max(scale, Math.abs(v));
        }
        if (-t[m][cols] > 1e-9 * scale) {
            return new ConstrainedResult(Status.INFEASIBLE, new double[0], Double.NaN, pivots[0]);
        }
        for (int i = 0; i < m; i++) { // an artificial variable left in the basis at zero: pivot it out or drop its (redundant) row
            if (basis[i] >= n + slacks) {
                for (int j = 0; j < n + slacks; j++) {
                    if (Math.abs(t[i][j]) > 1e-9) {
                        pivot(t, basis, i, j, m, cols);
                        pivots[0]++;
                        break;
                    }
                }
            }
        }
        double[] cost2 = new double[cols];
        for (int j = 0; j < n; j++) {
            cost2[j] = c.get(j);
        }
        setObjective(t, basis, cost2, m, cols);
        if (!simplex(t, basis, m, cols, n + slacks, pivots)) {
            return new ConstrainedResult(Status.UNBOUNDED, new double[0], Double.NaN, pivots[0]);
        }
        double[] x = new double[n];
        for (int i = 0; i < m; i++) {
            if (basis[i] < n) {
                x[basis[i]] = t[i][cols];
            }
        }
        double value = 0;
        for (int j = 0; j < n; j++) {
            value += c.get(j) * x[j];
        }
        return new ConstrainedResult(Status.OPTIMAL, x, value, pivots[0]);
    }

    private static void checkBlock(Mat a, Vec b, int n, String what) {
        if ((a == null) != (b == null)) {
            throw new IllegalArgumentException("the " + what + " matrix and vector must both be given or both be null");
        }
        if (a != null && (a.cols() != n || b.length() != a.rows())) {
            throw new MathException("the " + what + " constraints are " + a.rows() + " x " + a.cols() + " with " + b.length() + " bounds for " + n + " variables");
        }
    }

    /** The reduced costs {@code cost_j - sum_i cost_basis(i) t[i][j]} in the last row, and minus the objective value in its last entry. */
    private static void setObjective(double[][] t, int[] basis, double[] cost, int m, int cols) {
        for (int j = 0; j <= cols; j++) {
            double z = j < cols ? cost[j] : 0;
            for (int i = 0; i < m; i++) {
                z -= cost[basis[i]] * t[i][j];
            }
            t[m][j] = z;
        }
    }

    /** Pivots until no reduced cost of a column below {@code enterLimit} is negative; false if the objective is unbounded. */
    private static boolean simplex(double[][] t, int[] basis, int m, int cols, int enterLimit, int[] pivots) {
        double tol = 1e-9;
        for (int guard = 0; guard < 100000; guard++) {
            int enter = -1;
            for (int j = 0; j < enterLimit; j++) {
                if (t[m][j] < -tol) {
                    enter = j;
                    break;
                }
            }
            if (enter < 0) {
                return true;
            }
            int leave = -1;
            double bestRatio = Double.POSITIVE_INFINITY;
            for (int i = 0; i < m; i++) {
                if (t[i][enter] > tol) {
                    double ratio = t[i][cols] / t[i][enter];
                    if (ratio < bestRatio - 1e-12 || (Math.abs(ratio - bestRatio) <= 1e-12 && leave >= 0 && basis[i] < basis[leave])) {
                        bestRatio = ratio;
                        leave = i;
                    }
                }
            }
            if (leave < 0) {
                return false;
            }
            pivot(t, basis, leave, enter, m, cols);
            pivots[0]++;
        }
        throw new MathException("the simplex method did not finish: the problem is numerically degenerate");
    }

    private static void pivot(double[][] t, int[] basis, int row, int col, int m, int cols) {
        double p = t[row][col];
        for (int j = 0; j <= cols; j++) {
            t[row][j] /= p;
        }
        for (int i = 0; i <= m; i++) {
            if (i != row && t[i][col] != 0) {
                double f = t[i][col];
                for (int j = 0; j <= cols; j++) {
                    t[i][j] -= f * t[row][j];
                }
            }
        }
        basis[row] = col;
    }

    /**
     * Solves {@code minimise 1/2 x.H x + q.x subject to A_eq x = b_eq, G x <= h} for a symmetric positive semi-definite {@code H} by the
     * primal active-set method. A feasible start comes from {@link #linearProgram} (variables split into positive and negative parts), the
     * working set starts empty, and each step solves the KKT system of the equality and working constraints. {@code H} must be positive
     * definite on the null space of the working constraints at every step (a strictly convex problem always is); otherwise the call
     * fails with a {@link MathException}. Either constraint block may be null. Meant for small problems.
     */
    @MathFunction(family = "Optimise", since = "0.1.0", complexity = "O((n + m)^3) per active-set step, at most a few times n + m steps; O((n + m)^2) memory",
            accuracy = "the KKT conditions hold to 1e-9 of the data scale; the long-only minimum-variance tables match scipy SLSQP's value to 1e-9")
    public static ConstrainedResult quadraticProgram(Mat h, Vec q, Mat aEq, Vec bEq, Mat g, Vec hUb) {
        int n = q.length();
        if (h.rows() != n || h.cols() != n) {
            throw new MathException("H is " + h.rows() + " x " + h.cols() + " but there are " + n + " variables");
        }
        checkBlock(aEq, bEq, n, "equality");
        checkBlock(g, hUb, n, "inequality");
        int me = aEq == null ? 0 : aEq.rows();
        int mi = g == null ? 0 : g.rows();
        double[] x = new double[n];
        int iterations = 0;
        if (mi > 0 || me > 0) {
            ConstrainedResult start = feasiblePoint(n, aEq, bEq, g, hUb);
            if (start.status() != Status.OPTIMAL) {
                return start;
            }
            x = start.x();
        }
        List<Integer> work = new ArrayList<>();
        double scale = 1.0;
        for (int i = 0; i < n; i++) {
            scale = Math.max(scale, Math.abs(q.get(i)));
            for (int j = 0; j < n; j++) {
                scale = Math.max(scale, Math.abs(h.get(i, j)));
            }
        }
        for (int step = 0; step < 100 * (n + me + mi + 1); step++) {
            iterations = step + 1;
            int w = work.size();
            int size = n + me + w;
            double[][] kkt = new double[size][size];
            double[] rhs = new double[size];
            double[] grad = new double[n];
            for (int i = 0; i < n; i++) {
                double s = q.get(i);
                for (int j = 0; j < n; j++) {
                    kkt[i][j] = h.get(i, j);
                    s += h.get(i, j) * x[j];
                }
                grad[i] = s;
                rhs[i] = -s;
            }
            for (int k = 0; k < me + w; k++) {
                for (int j = 0; j < n; j++) {
                    double a = k < me ? aEq.get(k, j) : g.get(work.get(k - me), j);
                    kkt[n + k][j] = a;
                    kkt[j][n + k] = a;
                }
            }
            double[] sol = solveDense(kkt, rhs);
            if (sol == null) {
                throw new MathException("the quadratic program has no unique step: H must be positive definite on the null space of the active constraints");
            }
            double pmax = 0;
            for (int i = 0; i < n; i++) {
                pmax = Math.max(pmax, Math.abs(sol[i]));
            }
            if (pmax <= 1e-11 * (1.0 + norm(x))) {
                int drop = -1;
                double worst = -1e-9 * scale;
                for (int k = 0; k < w; k++) {
                    if (sol[n + me + k] < worst) {
                        worst = sol[n + me + k];
                        drop = k;
                    }
                }
                if (drop < 0) {
                    return new ConstrainedResult(Status.OPTIMAL, x, quadraticValue(h, q, x), iterations);
                }
                work.remove(drop);
                continue;
            }
            double alpha = 1.0;
            int block = -1;
            for (int i = 0; i < mi; i++) {
                if (work.contains(i)) {
                    continue;
                }
                double ap = 0;
                double ax = 0;
                for (int j = 0; j < n; j++) {
                    ap += g.get(i, j) * sol[j];
                    ax += g.get(i, j) * x[j];
                }
                if (ap > 1e-12 * (1.0 + Math.abs(ax))) {
                    double a = Math.max(0.0, (hUb.get(i) - ax) / ap);
                    if (a < alpha) {
                        alpha = a;
                        block = i;
                    }
                }
            }
            for (int i = 0; i < n; i++) {
                x[i] += alpha * sol[i];
            }
            if (block >= 0) {
                work.add(block);
            }
        }
        throw new MathException("the active-set method did not finish within its step limit");
    }

    private static double quadraticValue(Mat h, Vec q, double[] x) {
        double v = 0;
        for (int i = 0; i < x.length; i++) {
            double hx = 0;
            for (int j = 0; j < x.length; j++) {
                hx += h.get(i, j) * x[j];
            }
            v += x[i] * (0.5 * hx + q.get(i));
        }
        return v;
    }

    /** A point satisfying the constraints, from the linear program over {@code x = u - v}, {@code u, v >= 0} with a zero objective. */
    private static ConstrainedResult feasiblePoint(int n, Mat aEq, Vec bEq, Mat g, Vec hUb) {
        double[] cost = new double[2 * n];
        int me = aEq == null ? 0 : aEq.rows();
        int mi = g == null ? 0 : g.rows();
        double[] ubRows = new double[mi * 2 * n];
        double[] eqRows = new double[me * 2 * n];
        for (int i = 0; i < mi; i++) {
            for (int j = 0; j < n; j++) {
                ubRows[i * 2 * n + j] = g.get(i, j);
                ubRows[i * 2 * n + n + j] = -g.get(i, j);
            }
        }
        for (int i = 0; i < me; i++) {
            for (int j = 0; j < n; j++) {
                eqRows[i * 2 * n + j] = aEq.get(i, j);
                eqRows[i * 2 * n + n + j] = -aEq.get(i, j);
            }
        }
        ConstrainedResult r = linearProgram(Vec.of(cost), mi == 0 ? null : Mat.rowMajor(ubRows, mi, 2 * n), mi == 0 ? null : hUb,
                me == 0 ? null : Mat.rowMajor(eqRows, me, 2 * n), me == 0 ? null : bEq);
        if (r.status() != Status.OPTIMAL) {
            return r;
        }
        double[] x = new double[n];
        for (int j = 0; j < n; j++) {
            x[j] = r.x()[j] - r.x()[n + j];
        }
        return new ConstrainedResult(Status.OPTIMAL, x, 0, r.iterations());
    }
}
