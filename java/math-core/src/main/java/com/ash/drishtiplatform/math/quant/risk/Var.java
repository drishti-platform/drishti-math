/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quant.risk;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Sorting;
import com.ash.drishtiplatform.math.core.Vec;

/**
 * Value-at-risk and expected shortfall of scenario profit and loss (the historical and the weighted-scenario forms), their allocation to
 * positions and the effect of adding a position. Profit is positive and loss is negative in the input; the results are losses, so a
 * positive number is money at risk (a negative one means the chosen tail of the scenarios is a gain). The confidence level {@code c} lies
 * in (0, 1) (0.99 for a 99 percent measure). The tail size is {@code t = n (1 - c)} scenarios; a value within 1e-9 (relative) of a whole
 * number is taken as that number, so that 500 scenarios at 0.99 are 5 and not 5.000000000000004. The rules and their formulae are in the
 * quant guide. A NaN in the input is refused in words, because a loss measure of data with a hole has no meaning.
 */
public final class Var {
    private static final double NEAR = 1e-9;

    private Var() {
    }

    private static double level(double c) {
        if (!(c > 0 && c < 1)) {
            throw new MathException("the confidence level must lie in (0, 1): " + c);
        }
        return c;
    }

    private static double tailSize(int n, double c) {
        if (n < 1) {
            throw new MathException("a value-at-risk needs at least one scenario");
        }
        double t = n * (1 - level(c));
        double r = Math.rint(t);
        return Math.abs(t - r) <= NEAR * Math.max(1, t) ? r : t;
    }

    private static void refuseNaN(Vec x, String what) {
        for (int i = 0; i < x.length(); i++) {
            double v = x.get(i);
            if (v != v) {
                throw new MathException(what + " contains NaN at " + i + ": a loss measure of data with a hole is refused");
            }
        }
    }

    /** Weights over the worst scenarios: {@code w[p]} multiplies the p-th smallest profit; the result is the sum divided by {@code div}. */
    private record Tail(double[] w, double div) {
        double of(double[] sortedPnl) {
            double[] prod = new double[w.length];
            for (int p = 0; p < prod.length; p++) {
                prod[p] = w[p] == 0 ? 0 : w[p] * sortedPnl[p];
            }
            return -Reduce.sum(Vec.of(prod)) / div;
        }
    }

    private static Tail varTail(int n, double c, VarRule rule) {
        double t = tailSize(n, c);
        if (rule == VarRule.KTH_WORST) {
            int k = Math.max(1, (int) Math.ceil(t));
            double[] w = new double[k];
            w[k - 1] = 1;
            return new Tail(w, 1);
        }
        int fl = (int) Math.floor(t);
        double f = t - fl;
        if (fl < 1) {
            return new Tail(new double[] {1}, 1);
        }
        if (f == 0) {
            double[] w = new double[fl];
            w[fl - 1] = 1;
            return new Tail(w, 1);
        }
        double[] w = new double[fl + 1];
        w[fl - 1] = 1 - f;
        w[fl] = f;
        return new Tail(w, 1);
    }

    private static Tail esTail(int n, double c, TailRule rule) {
        double t = tailSize(n, c);
        if (rule == TailRule.WORST_K) {
            int k = Math.max(1, (int) Math.ceil(t));
            double[] w = new double[k];
            java.util.Arrays.fill(w, 1);
            return new Tail(w, k);
        }
        int fl = (int) Math.floor(t);
        if (fl < 1) {
            return new Tail(new double[] {1}, 1);
        }
        double f = t - fl;
        double[] w = new double[f == 0 ? fl : fl + 1];
        java.util.Arrays.fill(w, 0, fl, 1);
        if (f != 0) {
            w[fl] = f;
        }
        return new Tail(w, t);
    }

    /** The value-at-risk of the scenario profit and loss {@code pnl} at confidence {@code c}, read under the rank rule. */
    @MathFunction(family = "Var", since = "0.1.0", complexity = "O(n log n) time (one sort), O(n) memory",
            accuracy = "exact order statistics of the input; the interpolated form is one multiply-add pair; checked against a numpy sort of seeded P&L and by hand")
    public static double valueAtRisk(Vec pnl, double c, VarRule rule) {
        refuseNaN(pnl, "the profit and loss");
        Tail tail = varTail(pnl.length(), c, rule);
        return tail.of(Sorting.sorted(pnl));
    }

    /** The expected shortfall of {@code pnl} at confidence {@code c}: the average loss over the tail, under the tail rule. */
    @MathFunction(family = "Var", since = "0.1.0", complexity = "O(n log n) time (one sort), O(n) memory",
            accuracy = "the tail is summed in the library's pairwise order; checked against numpy on seeded P&L; never below the value-at-risk of the same tail")
    public static double expectedShortfall(Vec pnl, double c, TailRule rule) {
        refuseNaN(pnl, "the profit and loss");
        Tail tail = esTail(pnl.length(), c, rule);
        return tail.of(Sorting.sorted(pnl));
    }

    private static double[] checkedWeights(Vec pnl, Vec weights) {
        if (weights.length() != pnl.length() || pnl.length() < 1) {
            throw new MathException("one weight per scenario is needed: " + weights.length() + " weights, " + pnl.length() + " scenarios");
        }
        refuseNaN(pnl, "the profit and loss");
        double[] w = weights.toArray();
        for (int i = 0; i < w.length; i++) {
            if (!(w[i] >= 0) || Double.isInfinite(w[i])) {
                throw new MathException("a scenario weight must be finite and not negative: " + w[i] + " at " + i);
            }
        }
        if (!(Reduce.sum(Vec.of(w)) > 0)) {
            throw new MathException("the scenario weights sum to zero");
        }
        return w;
    }

    /** Index in the order of the first scenario whose cumulative weight reaches the tail mass, and the cumulative weight before it. */
    private static double[] weightedTail(double[] w, int[] order, double mass) {
        double cum = 0;
        for (int p = 0; p < order.length; p++) {
            double before = cum;
            cum += w[order[p]];
            if (cum >= mass - 1e-12 * mass) {
                return new double[] {p, before};
            }
        }
        return new double[] {order.length - 1, cum - w[order[order.length - 1]]};
    }

    /**
     * The value-at-risk of weighted scenarios: the loss of the first scenario, from the worst, whose cumulative weight reaches the tail mass
     * {@code (1 - c)} of the total weight. With equal weights it is the {@link VarRule#KTH_WORST} value. Weights from {@link #ageWeights}
     * give an age-weighted measure; weights concentrated on a region give a tail-weighted one.
     */
    @MathFunction(family = "Var", since = "0.1.0", complexity = "O(n log n) time (one stable argsort), O(n) memory",
            accuracy = "exact: a weighted order statistic; equals the kth-worst value for equal weights (tested)")
    public static double weightedValueAtRisk(Vec pnl, Vec weights, double c) {
        double[] w = checkedWeights(pnl, weights);
        int[] order = Sorting.argsort(pnl);
        double mass = (1 - level(c)) * Reduce.sum(Vec.of(w));
        return -pnl.get(order[(int) weightedTail(w, order, mass)[0]]);
    }

    /**
     * The expected shortfall of weighted scenarios: the weighted mean loss over the tail of mass {@code (1 - c)} of the total weight, the
     * scenario that straddles the boundary counted for the part of its weight inside. With equal weights it is the {@link TailRule#FRACTIONAL} value.
     */
    @MathFunction(family = "Var", since = "0.1.0", complexity = "O(n log n) time (one stable argsort), O(n) memory",
            accuracy = "the Acerbi-Tasche tail mean of a discrete distribution; equals the fractional expected shortfall for equal weights (tested)")
    public static double weightedExpectedShortfall(Vec pnl, Vec weights, double c) {
        double[] w = checkedWeights(pnl, weights);
        int[] order = Sorting.argsort(pnl);
        double mass = (1 - level(c)) * Reduce.sum(Vec.of(w));
        double[] at = weightedTail(w, order, mass);
        int j = (int) at[0];
        double[] prod = new double[j + 1];
        for (int p = 0; p < j; p++) {
            prod[p] = w[order[p]] * pnl.get(order[p]);
        }
        double part = Math.min(Math.max(mass - at[1], 0), w[order[j]]);
        prod[j] = part * pnl.get(order[j]);
        return -Reduce.sum(Vec.of(prod)) / mass;
    }

    /**
     * Exponentially decaying weights for {@code n} scenarios in time order (index 0 the oldest, {@code n - 1} the newest):
     * {@code w[i] = lambda^(n-1-i) (1 - lambda) / (1 - lambda^n)}, summing to 1. {@code lambda = 1} gives equal weights.
     */
    @MathFunction(family = "Var", since = "0.1.0", complexity = "O(n) time, O(n) memory",
            accuracy = "closed form, relative 1e-15 per weight; the weights sum to 1 within n eps")
    public static double[] ageWeights(int n, double lambda) {
        if (n < 1 || !(lambda > 0 && lambda <= 1)) {
            throw new MathException("age weights need n >= 1 and a decay in (0, 1]: " + n + ", " + lambda);
        }
        double[] w = new double[n];
        if (lambda == 1) {
            java.util.Arrays.fill(w, 1.0 / n);
            return w;
        }
        double norm = (1 - lambda) / (1 - Math.pow(lambda, n));
        for (int i = 0; i < n; i++) {
            w[i] = Math.pow(lambda, n - 1 - i) * norm;
        }
        return w;
    }

    /**
     * Rescales each historical profit and loss from the volatility of its day to the volatility of today: {@code pnl[i] * sigmaNow / sigma[i]}
     * (the filtered historical simulation of Barone-Adesi and Giannopoulos). {@code sigma} is supplied by the caller (for example from
     * {@code Series.ewmaVariance} or a GARCH fit) and must be positive.
     */
    @MathFunction(family = "Var", since = "0.1.0", complexity = "O(n) time, O(n) memory", accuracy = "one multiplication and one division per scenario, exact to rounding")
    public static double[] volatilityScaled(Vec pnl, Vec sigma, double sigmaNow) {
        if (sigma.length() != pnl.length()) {
            throw new MathException("one volatility per scenario is needed: " + sigma.length() + " against " + pnl.length());
        }
        if (!(sigmaNow > 0) || Double.isInfinite(sigmaNow)) {
            throw new MathException("the volatility of today must be positive and finite: " + sigmaNow);
        }
        double[] out = new double[pnl.length()];
        for (int i = 0; i < out.length; i++) {
            double s = sigma.get(i);
            if (!(s > 0) || Double.isInfinite(s)) {
                throw new MathException("the volatility of scenario " + i + " must be positive and finite: " + s);
            }
            out[i] = pnl.get(i) * sigmaNow / s;
        }
        return out;
    }

    private static double[] portfolio(Mat positions) {
        if (positions.rows() < 1 || positions.cols() < 1) {
            throw new MathException("the scenario matrix is empty");
        }
        double[] total = new double[positions.rows()];
        for (int s = 0; s < total.length; s++) {
            total[s] = Reduce.sum(positions.row(s));
        }
        refuseNaN(Vec.of(total), "the profit and loss of the positions");
        return total;
    }

    private static double[] components(Mat positions, Tail tail, int[] order) {
        int m = positions.cols();
        double[] out = new double[m];
        double[] prod = new double[tail.w().length];
        for (int j = 0; j < m; j++) {
            for (int p = 0; p < prod.length; p++) {
                prod[p] = tail.w()[p] == 0 ? 0 : tail.w()[p] * positions.get(order[p], j);
            }
            out[j] = -Reduce.sum(Vec.of(prod)) / tail.div();
        }
        return out;
    }

    /**
     * The component value-at-risk of each position: rows of {@code positions} are scenarios, columns are positions, entries are profit and loss.
     * The portfolio is the row sum; each component is the position's own loss in the scenario (or the blend of two) that sets the portfolio
     * value-at-risk, so the components add up to {@link #valueAtRisk} of the portfolio (to rounding) and each is the derivative of the
     * measure with respect to scaling that position (Euler allocation). Ties between scenarios go to the lower row.
     */
    @MathFunction(family = "Var", since = "0.1.0", complexity = "O(n log n + n m) time, O(n + m) memory",
            accuracy = "components sum to the portfolio value-at-risk to 1e-12 relative (tested); the same scenario as valueAtRisk")
    public static double[] componentVar(Mat positions, double c, VarRule rule) {
        double[] total = portfolio(positions);
        Tail tail = varTail(total.length, c, rule);
        return components(positions, tail, Sorting.argsort(Vec.of(total)));
    }

    /**
     * The component expected shortfall of each position: the average loss of the position over the scenarios of the portfolio tail (the
     * boundary scenario for its fraction). The components add up to {@link #expectedShortfall} of the portfolio under the same tail rule.
     */
    @MathFunction(family = "Var", since = "0.1.0", complexity = "O(n log n + n m) time, O(n + m) memory",
            accuracy = "components sum to the portfolio expected shortfall to 1e-12 relative (tested)")
    public static double[] componentExpectedShortfall(Mat positions, double c, TailRule rule) {
        double[] total = portfolio(positions);
        Tail tail = esTail(total.length, c, rule);
        return components(positions, tail, Sorting.argsort(Vec.of(total)));
    }

    /**
     * The incremental value-at-risk of adding a position: {@code VaR(base + added) - VaR(base)}, both profit and loss vectors over the same
     * scenarios. To measure removing a position {@code x} from a portfolio {@code P}, ask for the effect of adding it back to {@code P - x} and
     * read the same number: the contribution of {@code x} to {@code P}.
     */
    @MathFunction(family = "Var", since = "0.1.0", complexity = "O(n log n) time, O(n) memory", accuracy = "difference of two exact order statistics")
    public static double incrementalVar(Vec base, Vec added, double c, VarRule rule) {
        if (base.length() != added.length()) {
            throw new MathException("the two profit and loss vectors must cover the same scenarios: " + base.length() + " and " + added.length());
        }
        double[] sum = new double[base.length()];
        for (int i = 0; i < sum.length; i++) {
            sum[i] = base.get(i) + added.get(i);
        }
        return valueAtRisk(Vec.of(sum), c, rule) - valueAtRisk(base, c, rule);
    }
}
