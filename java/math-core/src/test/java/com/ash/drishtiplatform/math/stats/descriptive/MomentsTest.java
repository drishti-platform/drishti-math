/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import java.math.BigDecimal;
import java.math.MathContext;
import java.util.Arrays;
import java.util.SplittableRandom;
import org.apache.commons.math3.stat.descriptive.moment.Kurtosis;
import org.apache.commons.math3.stat.descriptive.moment.Skewness;
import org.apache.commons.math3.stat.descriptive.moment.Variance;
import org.junit.jupiter.api.Test;

class MomentsTest {
    static double[] data(int n, long seed, double shift) {
        SplittableRandom r = new SplittableRandom(seed);
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            double u = r.nextDouble();
            x[i] = shift + Math.exp(2 * u) - 3 * r.nextDouble() + (i % 17 == 0 ? 5 : 0);
        }
        return x;
    }

    @Test
    void matchesCommonsMath() {
        for (int n : new int[] {4, 5, 127, 128, 129, 1000, 12345}) {
            double[] x = data(n, n, 3.0);
            Summary s = Moments.summary(Vec.of(x));
            assertEquals(n, s.count());
            assertEquals(new Variance(true).evaluate(x), s.sampleVariance(), 1e-12 * s.sampleVariance());
            assertEquals(new Skewness().evaluate(x), s.sampleSkewness(), 1e-10 * Math.abs(s.sampleSkewness()));
            assertEquals(new Kurtosis().evaluate(x), s.sampleExcessKurtosis(), 1e-9 * Math.abs(s.sampleExcessKurtosis()) + 1e-12);
            assertEquals(Arrays.stream(x).min().getAsDouble(), s.min());
            assertEquals(Arrays.stream(x).max().getAsDouble(), s.max());
        }
    }

    @Test
    void noCancellationWithALargeMean() {
        double[] x = data(5000, 1, 1e9);
        BigDecimal sum = BigDecimal.ZERO;
        for (double v : x) {
            sum = sum.add(new BigDecimal(v));
        }
        BigDecimal mean = sum.divide(BigDecimal.valueOf(x.length), MathContext.DECIMAL128);
        BigDecimal ss = BigDecimal.ZERO;
        for (double v : x) {
            BigDecimal d = new BigDecimal(v).subtract(mean);
            ss = ss.add(d.multiply(d));
        }
        double exact = ss.divide(BigDecimal.valueOf(x.length - 1), MathContext.DECIMAL128).doubleValue();
        assertEquals(exact, Moments.variance(Vec.of(x), 1), 1e-12 * exact);
        assertEquals(Math.sqrt(exact), Moments.stdDev(Vec.of(x), 1), 1e-12 * Math.sqrt(exact));
    }

    @Test
    void chunkLengthsAndMergesDoNotChangeTheResult() {
        double[] x = data(10007, 3, 0.0);
        Summary whole = Moments.summary(Vec.of(x));
        Summary chunked = Moments.summaryOfSpan(Span.ofArrays(Arrays.copyOfRange(x, 0, 1), Arrays.copyOfRange(x, 1, 5000), Arrays.copyOfRange(x, 5000, x.length)));
        assertEquals(whole, chunked, "same bits whatever the chunks");
        MomentsAccumulator a = new MomentsAccumulator();
        MomentsAccumulator b = new MomentsAccumulator();
        a.add(Vec.of(Arrays.copyOfRange(x, 0, 4000)));
        b.add(Vec.of(Arrays.copyOfRange(x, 4000, x.length)));
        a.merge(b);
        Summary merged = a.result();
        assertEquals(whole.sampleVariance(), merged.sampleVariance(), 1e-13 * whole.sampleVariance());
        assertEquals(whole.sampleSkewness(), merged.sampleSkewness(), 1e-11);
        assertEquals(whole.sampleExcessKurtosis(), merged.sampleExcessKurtosis(), 1e-10);
        assertEquals(whole.mean(), merged.mean(), 1e-13);
        assertEquals(10007 - 4000, b.result().count(), "merge leaves the other accumulator alone");
    }

    @Test
    void edgeCases() {
        assertEquals(0, Moments.summary(Vec.of()).count());
        assertTrue(Double.isNaN(Moments.mean(Vec.of())));
        assertTrue(Double.isNaN(Moments.variance(Vec.of(1.0), 1)));
        assertEquals(0.0, Moments.variance(Vec.of(1.0), 0));
        assertTrue(Double.isNaN(Moments.skewness(Vec.of(2, 2, 2, 2), Bias.SAMPLE)));
        assertTrue(Double.isNaN(Moments.mean(Vec.of(1, Double.NaN, 3))));
        assertEquals(1.0, Moments.skewness(Vec.of(0, 0, 0, 4), Bias.POPULATION) > 0 ? 1.0 : -1.0);
        assertThrows(IllegalArgumentException.class, () -> Moments.variance(Vec.of(1, 2), -1));
        // a normal-like symmetric set has zero skewness
        assertEquals(0.0, Moments.skewness(Vec.of(-2, -1, 0, 1, 2), Bias.POPULATION), 1e-15);
    }

    @Test
    void weightedForms() {
        Vec x = Vec.of(1, 2, 3, 4);
        assertEquals(3.0, Moments.weightedMean(x, Vec.of(0, 0, 1, 1)) - 0.5, 1e-15);
        // frequency weights equal repeated values
        Vec rep = Vec.of(1, 2, 2, 2, 3, 3);
        Vec xs = Vec.of(1, 2, 3);
        Vec w = Vec.of(1, 3, 2);
        assertEquals(Moments.mean(rep), Moments.weightedMean(xs, w), 1e-15);
        assertEquals(Moments.variance(rep, 1), Moments.weightedVariance(xs, w, WeightKind.FREQUENCY, 1), 1e-14);
        // unit weights reproduce the plain variance under both kinds
        double[] d = data(777, 9, 1.0);
        Vec ones = Vec.of(new double[777]);
        double[] o = new double[777];
        Arrays.fill(o, 1.0);
        ones = Vec.of(o);
        double v = Moments.variance(Vec.of(d), 1);
        assertEquals(v, Moments.weightedVariance(Vec.of(d), ones, WeightKind.FREQUENCY, 1), 1e-12 * v);
        assertEquals(v, Moments.weightedVariance(Vec.of(d), ones, WeightKind.RELIABILITY, 1), 1e-12 * v);
        assertThrows(IllegalArgumentException.class, () -> Moments.weightedMean(Vec.of(1, 2), Vec.of(1, -1)));
        assertThrows(IllegalArgumentException.class, () -> Moments.weightedMean(Vec.of(1, 2), Vec.of(1)));
    }
}
