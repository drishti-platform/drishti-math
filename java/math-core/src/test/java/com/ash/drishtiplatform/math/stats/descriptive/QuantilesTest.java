/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import java.util.Arrays;
import java.util.SplittableRandom;
import org.apache.commons.math3.stat.descriptive.rank.Percentile;
import org.apache.commons.math3.stat.descriptive.rank.Percentile.EstimationType;
import org.apache.commons.math3.stat.ranking.NaNStrategy;
import org.apache.commons.math3.stat.correlation.SpearmansCorrelation;
import org.apache.commons.math3.linear.Array2DRowRealMatrix;
import org.junit.jupiter.api.Test;

class QuantilesTest {
    private static final EstimationType[] TYPES = {EstimationType.R_1, EstimationType.R_2, EstimationType.R_3, EstimationType.R_4,
        EstimationType.R_5, EstimationType.R_6, EstimationType.R_7, EstimationType.R_8, EstimationType.R_9};

    @Test
    void allNineRulesMatchCommonsMath() {
        double[] x = MomentsTest.data(101, 4, 0.0);
        SplittableRandom r = new SplittableRandom(7);
        QuantileRule[] rules = QuantileRule.values();
        for (int t = 0; t < 9; t++) {
            Percentile ref = new Percentile().withEstimationType(TYPES[t]);
            for (int i = 0; i < 60; i++) {
                double p = r.nextDouble() * 0.998 + 0.001;
                assertEquals(ref.evaluate(x, p * 100), Quantiles.quantile(Vec.of(x), p, rules[t]), 1e-12, rules[t] + " p=" + p);
            }
        }
    }

    @Test
    void knownValuesByHand() {
        Vec x = Vec.of(10, 20, 30, 40); // n = 4
        assertEquals(20.0, Quantiles.quantile(x, 0.5, QuantileRule.R1), 1e-12); // ceil(2) = 2 -> 20
        assertEquals(25.0, Quantiles.quantile(x, 0.5, QuantileRule.R2), 1e-12);
        assertEquals(20.0, Quantiles.quantile(x, 0.5, QuantileRule.R3), 1e-12); // nearest even of 2 is 2
        assertEquals(20.0, Quantiles.quantile(x, 0.5, QuantileRule.R4), 1e-12); // h = n p = 2 -> 20
        assertEquals(25.0, Quantiles.quantile(x, 0.5, QuantileRule.R7), 1e-12);
        assertEquals(10.0, Quantiles.quantile(x, 0.0, QuantileRule.R7));
        assertEquals(40.0, Quantiles.quantile(x, 1.0, QuantileRule.R7));
        assertEquals(40.0, Quantiles.quantile(x, 1.0, QuantileRule.R6));
        assertEquals(25.0, Quantiles.median(x));
        // the 95% one-day loss of 100 scenarios: the 5th worst under R1 when losses are sorted ascending as gains
        double[] pnl = new double[100];
        for (int i = 0; i < 100; i++) {
            pnl[i] = i + 1;
        }
        assertEquals(5.0, Quantiles.quantile(Vec.of(pnl), 0.05, QuantileRule.R1));
        assertEquals(5.95, Quantiles.quantile(Vec.of(pnl), 0.05, QuantileRule.R7), 1e-12);
    }

    @Test
    void manyAtOnceAndSortedAgreeWithOne() {
        double[] x = MomentsTest.data(500, 8, 0.0);
        double[] p = {0.01, 0.25, 0.5, 0.975, 1.0};
        for (QuantileRule rule : QuantileRule.values()) {
            double[] many = Quantiles.quantiles(Vec.of(x), p, rule);
            double[] s = x.clone();
            Arrays.sort(s);
            for (int i = 0; i < p.length; i++) {
                assertEquals(Quantiles.quantile(Vec.of(x), p[i], rule), many[i], 1e-12);
                assertEquals(many[i], Quantiles.quantileSorted(Vec.of(s), p[i], rule), 1e-12);
            }
        }
    }

    @Test
    void spanQuantileIsExactAcrossChunksAndAwkwardData() {
        SplittableRandom r = new SplittableRandom(11);
        double[][] cases = new double[5][];
        cases[0] = MomentsTest.data(5003, 2, 0.0);
        cases[1] = new double[3000]; // all equal
        cases[2] = new double[3000]; // few distinct values, both signs and zeros
        cases[3] = new double[2001]; // huge dynamic range
        cases[4] = new double[1];
        for (int i = 0; i < 3000; i++) {
            cases[1][i] = 7.25;
            cases[2][i] = (i % 5) - 2;
        }
        for (int i = 0; i < cases[3].length; i++) {
            cases[3][i] = (r.nextBoolean() ? 1 : -1) * Math.pow(10, r.nextInt(600) - 300) * r.nextDouble();
        }
        cases[3][5] = Double.POSITIVE_INFINITY;
        cases[3][6] = Double.NEGATIVE_INFINITY;
        cases[4][0] = -3;
        for (double[] x : cases) {
            int cut1 = x.length / 3;
            int cut2 = x.length - 1;
            Span span = Span.ofArrays(Arrays.copyOfRange(x, 0, cut1), Arrays.copyOfRange(x, cut1, cut2), Arrays.copyOfRange(x, cut2, x.length));
            for (QuantileRule rule : QuantileRule.values()) {
                for (double p : new double[] {0, 0.001, 0.05, 0.5, 0.9, 0.999, 1}) {
                    double want = Quantiles.quantile(Vec.of(x), p, rule);
                    double got = Quantiles.quantileOfSpan(span, p, rule);
                    assertEquals(Double.doubleToLongBits(want), Double.doubleToLongBits(got), rule + " p=" + p + " n=" + x.length + " " + want + " vs " + got);
                }
            }
        }
    }

    @Test
    void refusalsAreInWords() {
        assertThrows(MathException.class, () -> Quantiles.quantile(Vec.of(1, Double.NaN), 0.5, QuantileRule.R7));
        assertThrows(MathException.class, () -> Quantiles.quantileOfSpan(Span.ofArrays(new double[] {1, Double.NaN}), 0.5, QuantileRule.R7));
        assertThrows(MathException.class, () -> Quantiles.quantile(Vec.of(), 0.5, QuantileRule.R7));
        assertThrows(MathException.class, () -> Quantiles.quantile(Vec.of(1, 2), 1.5, QuantileRule.R7));
        assertThrows(MathException.class, () -> Quantiles.quantile(Vec.of(1, 2), Double.NaN, QuantileRule.R7));
        assertTrue(assertThrows(MathException.class, () -> Quantiles.quantile(Vec.of(1, 2), -0.1, QuantileRule.R7)).getMessage().contains("[0, 1]"));
    }

    @Test
    void ranksAndSpearman() {
        Vec x = Vec.of(10, 20, 20, 5, 30);
        assertArrayEquals(new double[] {2, 3.5, 3.5, 1, 5}, Ranks.rank(x, TieRule.AVERAGE));
        assertArrayEquals(new double[] {2, 3, 3, 1, 5}, Ranks.rank(x, TieRule.MIN));
        assertArrayEquals(new double[] {2, 4, 4, 1, 5}, Ranks.rank(x, TieRule.MAX));
        assertArrayEquals(new double[] {2, 3, 4, 1, 5}, Ranks.rank(x, TieRule.ORDINAL));
        double[] a = MomentsTest.data(300, 21, 0);
        double[] b = MomentsTest.data(300, 22, 0);
        for (int i = 0; i < 300; i += 4) {
            b[i] = a[i] * 2 + 1;
            a[i + 1 < 300 ? i + 1 : i] = a[i];
        }
        double want = new SpearmansCorrelation().correlation(a, b);
        assertEquals(want, Ranks.spearman(Vec.of(a), Vec.of(b)), 1e-12);
        assertEquals(1.0, Ranks.spearman(Vec.of(1, 2, 3, 4), Vec.of(1, 8, 27, 64)), 1e-15);
        assertThrows(MathException.class, () -> Ranks.rank(Vec.of(1, Double.NaN), TieRule.AVERAGE));
    }
}
