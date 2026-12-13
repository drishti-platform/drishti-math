/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.robust;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.stats.descriptive.Covariance;
import com.ash.drishtiplatform.math.stats.descriptive.CovarianceAccumulator;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.multivariate.Pca;
import com.ash.drishtiplatform.math.stats.multivariate.PcaResult;
import com.ash.drishtiplatform.math.stats.regression.Line;
import com.ash.drishtiplatform.math.stats.robust.PairwiseSlopes;
import com.ash.drishtiplatform.math.stats.robust.Robust;
import com.ash.drishtiplatform.math.stats.robust.RobustCovariance;
import com.ash.drishtiplatform.math.testsupport.Tables;
import java.util.Arrays;
import java.util.Map;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** PCA and the robust estimators against numpy and scipy tables (tools/math_tables.py s6), and their defining properties. */
class PcaRobustTest {
    @Test
    void pcaMatchesTheEigenDecompositionOfTheCovariance() {
        for (Map<String, Object> r : Tables.s6("pca")) {
            Mat z = Mat.rowMajor(Tables.arr(r.get("x")), 200, 4);
            boolean std = Tables.flag(r, "std");
            PcaResult fit = Pca.fit(z, std);
            double[] var = Tables.arr(r.get("var"));
            double[] v = Tables.arr(r.get("v"));
            Tables.close(var, fit.variances(), 1e-10, "variances");
            for (int i = 0; i < 16; i++) {
                assertEquals(v[i], fit.components().get(i / 4, i % 4), 1e-8, "component entry " + i);
            }
            double total = Arrays.stream(var).sum();
            assertEquals(var[0] / total, fit.explainedRatio()[0], 1e-12);
            // the streamed route gives the same components
            CovarianceAccumulator acc = new CovarianceAccumulator(4);
            acc.add(Vec.of(Tables.arr(r.get("x"))));
            PcaResult viaCov = Pca.ofCovariance(acc.result(), std);
            Tables.close(var, viaCov.variances(), 1e-9, "variances via covariance");
            for (int i = 0; i < 16; i++) {
                assertEquals(v[i], viaCov.components().get(i / 4, i % 4), 1e-6, "streamed component entry " + i);
            }
        }
    }

    @Test
    void scoresRoundTripAndComponentsForFraction() {
        Map<String, Object> r = Tables.s6("pca").get(0);
        Mat z = Mat.rowMajor(Tables.arr(r.get("x")), 200, 4);
        PcaResult fit = Pca.fit(z, false);
        Mat scores = fit.transform(z, 4);
        Mat back = fit.inverseTransform(scores);
        for (int i = 0; i < 200; i++) {
            for (int j = 0; j < 4; j++) {
                assertEquals(z.get(i, j), back.get(i, j), 1e-10 * (1 + Math.abs(z.get(i, j))));
            }
        }
        double[] sd = new double[4];
        for (int j = 0; j < 4; j++) {
            sd[j] = Moments.variance(scores.col(j), 1);
            assertEquals(fit.variances()[j], sd[j], 1e-10 * fit.variances()[0]);
            assertEquals(0.0, Moments.mean(scores.col(j)), 1e-10);
        }
        assertEquals(1, fit.componentsFor(0.5));
        assertEquals(4, fit.componentsFor(1.0));
        assertThrows(IllegalArgumentException.class, () -> fit.transform(z, 5));
    }

    @Test
    void constantColumnCannotBeStandardised() {
        Mat z = Mat.rowMajor(new double[] {1, 5, 2, 5, 3, 5}, 3, 2);
        assertThrows(MathException.class, () -> Pca.fit(z, true));
        assertEquals(2, Pca.fit(z, false).variances().length);
    }

    @Test
    void madTrimWinsorMatchScipy() {
        Map<String, Object> r = Tables.s6("robust").get(0);
        Vec x = Vec.of(Tables.arr(r.get("x")));
        assertEquals(Tables.num(r.get("mad")), Robust.mad(x, false), 1e-13);
        assertEquals(Tables.num(r.get("madn")), Robust.mad(x, true), 1e-13);
        assertEquals(Tables.num(r.get("trim")), Robust.trimmedMean(x, 0.1), 1e-12);
        assertArrayEquals(Tables.arr(r.get("win")), Robust.winsorise(x, Tables.num(r.get("wp"))));
        assertTrue(Double.isNaN(Robust.mad(Vec.of(), false)));
        assertThrows(IllegalArgumentException.class, () -> Robust.trimmedMean(x, 0.5));
        assertThrows(IllegalArgumentException.class, () -> Robust.mad(Vec.of(1, Double.NaN), false));
    }

    @Test
    void huberLocationMatchesTheMinimiserOfTheHuberLoss() {
        Map<String, Object> r = Tables.s6("huberloc").get(0);
        Vec x = Vec.of(Tables.arr(r.get("x")));
        double mu = Robust.huberLocation(x, Tables.num(r.get("c")));
        assertEquals(Tables.num(r.get("mu")), mu, 1e-8);
        assertEquals(1.0, Robust.huberLocation(Vec.of(1, 1, 1, 1), 1.345), 0);
        assertTrue(Math.abs(mu - 5) < Math.abs(Moments.mean(x) - 5), "nearer the bulk than the mean");
    }

    @Test
    void theilSenMatchesScipyAndSurvivesContamination() {
        Map<String, Object> r = Tables.s6("theilsen").get(0);
        Line l = Robust.theilSen(Vec.of(Tables.arr(r.get("x"))), Vec.of(Tables.arr(r.get("y"))));
        assertEquals(Tables.num(r.get("slope")), l.slope(), 1e-12);
        assertEquals(Tables.num(r.get("intercept")), l.intercept(), 1e-11);
        assertThrows(MathException.class, () -> Robust.theilSen(Vec.of(2, 2, 2), Vec.of(1, 2, 3)));
    }

    @Test
    void slopeSelectionIsExactWhateverTheMemoryBudget() {
        SplittableRandom rnd = new SplittableRandom(4);
        int n = 120;
        double[] x = new double[n];
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = Math.floor(rnd.nextDouble() * 40);
            y[i] = (i % 3 == 0 ? 7.0 : x[i] * 0.5) + Math.floor(rnd.nextDouble() * 5); // many equal slopes and ties
        }
        java.util.List<Double> all = new java.util.ArrayList<>();
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (x[i] != x[j]) {
                    all.add((y[j] - y[i]) / (x[j] - x[i]));
                }
            }
        }
        double[] sorted = all.stream().mapToDouble(Double::doubleValue).sorted().toArray();
        for (int keep : new int[] {16, 300, 1 << 20}) {
            PairwiseSlopes ps = new PairwiseSlopes(x, y, keep);
            assertEquals(sorted.length, ps.count());
            for (int k : new int[] {0, 1, sorted.length / 3, sorted.length / 2, sorted.length - 2, sorted.length - 1}) {
                assertEquals(sorted[k], ps.kth(k), 0.0, "keep " + keep + " rank " + k);
            }
        }
    }

    @Test
    void tCovarianceMatchesTheIndependentIteration() {
        Map<String, Object> r = Tables.s6("tcov").get(0);
        Mat m = Mat.rowMajor(Tables.arr(r.get("x")), 300, 3);
        RobustCovariance rc = Robust.tCovariance(m, Tables.num(r.get("nu")));
        Tables.close(Tables.arr(r.get("mean")), rc.mean(), 1e-9, "mean");
        Tables.close(Tables.arr(r.get("cov")), rc.covariance().toRowMajorArray(), 1e-8, "cov");
        for (int i = 0; i < 6; i++) {
            assertTrue(rc.weights()[i] < 0.02, "the shifted rows are downweighted: " + rc.weights()[i]);
        }
        Mat plain = Covariance.covarianceMatrix(m, 1);
        assertTrue(rc.covariance().get(0, 0) < plain.get(0, 0) / 3, "the outliers inflate the sample covariance, not the robust one");
    }

    @Test
    void tCovarianceWithHugeNuIsTheSampleCovariance() {
        Map<String, Object> r = Tables.s6("tcov").get(0);
        Mat m = Mat.rowMajor(Tables.arr(r.get("x")), 300, 3);
        RobustCovariance rc = Robust.tCovariance(m, 1e9);
        Mat s = Covariance.covarianceMatrix(m, 0);
        Tables.close(s.toRowMajorArray(), rc.covariance().toRowMajorArray(), 1e-6, "sample covariance");
        assertThrows(MathException.class, () -> Robust.tCovariance(Mat.rowMajor(new double[] {1, 2, 3, 4}, 2, 2), 4));
    }
}
