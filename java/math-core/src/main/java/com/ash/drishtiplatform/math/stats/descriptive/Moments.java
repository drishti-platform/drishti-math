/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.PairwiseSum;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;

/**
 * Descriptive statistics: mean, variance, standard deviation, skewness, excess kurtosis, the whole {@link Summary} at once, and the
 * weighted mean and variance. Every unweighted figure comes from one {@link MomentsAccumulator}, so a figure is the same whether it is asked
 * for alone, in a summary, or from a merge of partial results. Heap use: O(1) (a block of 128 values).
 */
public final class Moments {
    private static final int B = PairwiseSum.BLOCK;

    private Moments() {
    }

    /** All descriptive figures of the values in one pass (count, mean, min, max, variances, skewness, excess kurtosis). */
    @MathFunction(family = "Moments", since = "0.1.0", complexity = "O(n) time, O(1) memory (one pass; a span is read chunk by chunk)",
            accuracy = "mean and variance within a few eps of the exact value for blocks combined by Pebay's formulas; skewness and kurtosis compared with Apache Commons Math 3.6.1 to 1e-10 relative")
    public static Summary summary(Vec x) {
        MomentsAccumulator a = new MomentsAccumulator();
        a.add(x);
        return a.result();
    }

    /** As {@link #summary} for a chunked span; the chunk borders do not change a bit of the result. */
    @MathFunction(family = "Moments", since = "0.1.0", complexity = "O(n) time, O(1) memory", accuracy = "bit-identical to the summary of the same values in one vector")
    public static Summary summaryOfSpan(Span x) {
        MomentsAccumulator a = new MomentsAccumulator();
        a.add(x);
        return a.result();
    }

    /** Arithmetic mean; NaN for no values. */
    @MathFunction(family = "Moments", since = "0.1.0", complexity = "O(n) time, O(1) memory",
            accuracy = "relative error <= a few eps (blockwise two-pass, then pairwise combination)")
    public static double mean(Vec x) {
        return summary(x).mean();
    }

    /** Variance with divisor {@code n - ddof} ({@code ddof} 1 is the sample variance, 0 the population variance); NaN when {@code n <= ddof}. */
    @MathFunction(family = "Moments", since = "0.1.0", complexity = "O(n) time, O(1) memory",
            accuracy = "relative error <= a few eps; compared with a two-pass BigDecimal computation in the tests, no cancellation for data with a large mean")
    public static double variance(Vec x, int ddof) {
        if (ddof < 0) {
            throw new IllegalArgumentException("ddof must not be negative: " + ddof);
        }
        Summary s = summary(x);
        if (s.count() <= ddof) {
            return Double.NaN;
        }
        if (ddof == 0) {
            return s.populationVariance();
        }
        return ddof == 1 ? s.sampleVariance() : s.populationVariance() * s.count() / (s.count() - ddof);
    }

    /** Standard deviation, the square root of {@link #variance}. */
    @MathFunction(family = "Moments", since = "0.1.0", complexity = "O(n) time, O(1) memory", accuracy = "as variance")
    public static double stdDev(Vec x, int ddof) {
        return Math.sqrt(variance(x, ddof));
    }

    /** Skewness, with the moment or the small-sample form; NaN when undefined (zero variance, too few values). */
    @MathFunction(family = "Moments", since = "0.1.0", complexity = "O(n) time, O(1) memory",
            accuracy = "compared with Apache Commons Math 3.6.1 Skewness (sample form) to 1e-10 relative")
    public static double skewness(Vec x, Bias bias) {
        Summary s = summary(x);
        return bias == Bias.SAMPLE ? s.sampleSkewness() : s.populationSkewness();
    }

    /** Excess kurtosis (0 for a normal distribution), with the moment or the small-sample form; NaN when undefined. */
    @MathFunction(family = "Moments", since = "0.1.0", complexity = "O(n) time, O(1) memory",
            accuracy = "compared with Apache Commons Math 3.6.1 Kurtosis (sample form) to 1e-10 relative")
    public static double excessKurtosis(Vec x, Bias bias) {
        Summary s = summary(x);
        return bias == Bias.SAMPLE ? s.sampleExcessKurtosis() : s.populationExcessKurtosis();
    }

    /** Weighted mean {@code sum(w x) / sum(w)}; NaN when the weights sum to zero. Weights must not be negative. */
    @MathFunction(family = "Moments", since = "0.1.0", complexity = "O(n) time, O(log n) memory",
            accuracy = "relative error <= (log2(n/128) + 130) eps for positive weights (pairwise sums)")
    public static double weightedMean(Vec x, Vec w) {
        double[] t = sums(x, w, 0.0);
        return t[1] / t[0];
    }

    /**
     * Weighted variance about the weighted mean. {@link WeightKind#FREQUENCY}: {@code sum(w (x-m)^2) / (sum(w) - ddof)};
     * {@link WeightKind#RELIABILITY}: {@code sum(w (x-m)^2) / (sum(w) - sum(w^2)/sum(w))} (ddof is ignored). NaN when the divisor is not
     * positive.
     */
    @MathFunction(family = "Moments", since = "0.1.0", complexity = "O(n) time (two passes), O(log n) memory",
            accuracy = "relative error <= (log2(n/128) + 130) eps; unit weights agree with variance to 1e-12 in the tests")
    public static double weightedVariance(Vec x, Vec w, WeightKind kind, int ddof) {
        double[] t = sums(x, w, 0.0);
        double m = t[1] / t[0];
        double[] u = sums(x, w, m);
        double div = kind == WeightKind.FREQUENCY ? t[0] - ddof : t[0] - t[2] / t[0];
        return div > 0 ? u[3] / div : Double.NaN;
    }

    /** Returns {sum w, sum w x, sum w^2, sum w (x-c)^2} with c the centre given (the last cell is 0 when c is 0 on the first pass). */
    private static double[] sums(Vec x, Vec w, double c) {
        if (x.length() != w.length()) {
            throw new IllegalArgumentException("the vectors differ in length: " + x.length() + " and " + w.length());
        }
        PairwiseSum acc = new PairwiseSum(4);
        double[] cell = new double[4];
        double[] bx = new double[B];
        double[] bw = new double[B];
        for (int i = 0; i < x.length(); i += B) {
            int m = Math.min(B, x.length() - i);
            x.read(i, bx, 0, m);
            w.read(i, bw, 0, m);
            double sw = 0;
            double swx = 0;
            double sw2 = 0;
            double sd = 0;
            for (int k = 0; k < m; k++) {
                if (bw[k] < 0) {
                    throw new IllegalArgumentException("weights must not be negative: " + bw[k]);
                }
                sw += bw[k];
                swx += bw[k] * bx[k];
                sw2 += bw[k] * bw[k];
                double d = bx[k] - c;
                sd += bw[k] * d * d;
            }
            cell[0] = sw;
            cell[1] = swx;
            cell[2] = sw2;
            cell[3] = sd;
            acc.addBlock(cell);
        }
        acc.finish(cell);
        return cell;
    }

    /**
     * PREVIEW: A histogram of {@code bins} equal-width bins over {@code [lo, hi]}; NaN for {@code lo} or {@code hi} takes the values' own minimum or maximum.
     * Bin {@code i} counts the values with {@code edge_i <= v < edge_{i+1}}, the last bin also holding {@code hi}; values outside the range are
     * counted only in {@code outside}. A single repeated value with no range given gets {@code [v - 0.5, v + 0.5]};
     * with one bound given and equal to the data's, the other is set 1 beyond it: a given bound is never changed. NaN in the values is refused,
     * as are no values without both bounds.
     */
    @MathFunction(family = "Moments", since = "0.4.0", complexity = "O(n) time, O(bins) memory",
            accuracy = "counts are exact against the returned edges; each edge is lo + i (hi - lo) / bins in double and the last is hi")
    public static Histogram histogram(Vec x, int bins, double lo, double hi) {
        if (bins < 1) {
            throw new IllegalArgumentException("bins must be at least 1: " + bins);
        }
        int n = x.length();
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            double v = x.get(i);
            if (Double.isNaN(v)) {
                throw new IllegalArgumentException("a histogram of data with a NaN is refused (index " + i + ")");
            }
            min = Math.min(min, v);
            max = Math.max(max, v);
        }
        boolean own = Double.isNaN(lo) || Double.isNaN(hi);
        if (own && n == 0) {
            throw new IllegalArgumentException("a histogram of no values needs lo and hi");
        }
        double from = Double.isNaN(lo) ? min : lo;
        double to = Double.isNaN(hi) ? max : hi;
        if (!Double.isFinite(from) || !Double.isFinite(to) || to < from) {
            throw new IllegalArgumentException("the histogram range must be finite with lo <= hi: " + from + ", " + to);
        }
        if (from == to) {
            if (!own) {
                throw new IllegalArgumentException("the histogram range is empty: " + from);
            }
            if (!Double.isNaN(lo)) {
                to += 1;
            } else if (!Double.isNaN(hi)) {
                from -= 1;
            } else {
                from -= 0.5;
                to += 0.5;
            }
        }
        double[] edges = new double[bins + 1];
        double[] counts = new double[bins];
        boolean huge = !Double.isFinite(to - from);             // bounds of opposite sign near the largest double
        double width = huge ? to / bins - from / bins : (to - from) / bins;
        for (int i = 0; i <= bins; i++) {
            double t = (double) i / bins;
            edges[i] = i == bins ? to : huge ? from * (1 - t) + to * t : from + i * width;
        }
        int outside = 0;
        for (int i = 0; i < n; i++) {
            double v = x.get(i);
            if (v < from || v > to) {
                outside++;
                continue;
            }
            int b = v == to ? bins - 1 : (int) Math.min(bins - 1, Math.floor(huge ? v / width - from / width : (v - from) / width));
            while (b > 0 && v < edges[b]) {
                b--;
            }
            while (b < bins - 1 && v >= edges[b + 1]) {
                b++;
            }
            counts[b]++;
        }
        return new Histogram(edges, counts, outside);
    }
}
