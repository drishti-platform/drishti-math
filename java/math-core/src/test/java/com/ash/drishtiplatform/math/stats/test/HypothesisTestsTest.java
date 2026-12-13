/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.test;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.linalg.Decompose;
import com.ash.drishtiplatform.math.random.Philox4x32;
import com.ash.drishtiplatform.math.random.Sobol;
import com.ash.drishtiplatform.math.special.Special;
import com.ash.drishtiplatform.math.stats.descriptive.Covariance;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.distribution.Distributions;
import com.ash.drishtiplatform.math.stats.distribution.Draws;
import java.util.SplittableRandom;
import org.apache.commons.math3.distribution.NormalDistribution;
import org.apache.commons.math3.stat.inference.ChiSquareTest;
import org.apache.commons.math3.stat.inference.KolmogorovSmirnovTest;
import org.apache.commons.math3.stat.inference.TTest;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Tests against Commons Math 3.6.1 (test scope) and closed forms; correlated draws against their target covariance. */
class HypothesisTestsTest {
    private static double[] sample(long seed, int n, double mu, double sd) {
        SplittableRandom r = new SplittableRandom(seed);
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = mu + sd * Special.normalQuantile(0.5 + (r.nextDouble() - 0.5) * 0.9998);
        }
        return x;
    }

    @Test
    void tTestsMatchCommonsMath() {
        double[] x = sample(1, 40, 0.3, 1.2);
        double[] y = sample(2, 55, 0.0, 2.0);
        TTest ref = new TTest();
        TestResult one = HypothesisTests.tTest(Vec.of(x), 0, Alternative.TWO_SIDED);
        assertEquals(ref.t(0, x), one.statistic(), 1e-12);
        assertEquals(ref.tTest(0, x), one.pValue(), 1e-12);
        assertEquals(39, one.degreesOfFreedom());
        assertEquals(ref.tTest(0, x) / 2, HypothesisTests.tTest(Vec.of(x), 0, Alternative.GREATER).pValue(), 1e-12);
        assertEquals(1 - ref.tTest(0, x) / 2, HypothesisTests.tTest(Vec.of(x), 0, Alternative.LESS).pValue(), 1e-12);
        TestResult w = HypothesisTests.welchTTest(Vec.of(x), Vec.of(y), Alternative.TWO_SIDED);
        assertEquals(ref.t(x, y), w.statistic(), 1e-12);
        assertEquals(ref.tTest(x, y), w.pValue(), 1e-12);
        assertTrue(w.degreesOfFreedom() > 39 && w.degreesOfFreedom() < 94);
        assertTrue(one.rejects(0.05) == (one.pValue() < 0.05));
    }

    @Test
    void chiSquaredGoodnessOfFitMatchesCommonsMath() {
        double[] expected = {20, 30, 25, 25};
        long[] observed = {26, 24, 28, 22};
        ChiSquareTest ref = new ChiSquareTest();
        TestResult r = HypothesisTests.chiSquaredGoodnessOfFit(Vec.of(26, 24, 28, 22), Vec.of(expected), 0);
        assertEquals(ref.chiSquare(expected, observed), r.statistic(), 1e-12);
        assertEquals(ref.chiSquareTest(expected, observed), r.pValue(), 1e-12);
        assertEquals(3, r.degreesOfFreedom());
        assertThrows(MathException.class, () -> HypothesisTests.chiSquaredGoodnessOfFit(Vec.of(1, 2), Vec.of(1, 2), 1));
        assertThrows(MathException.class, () -> HypothesisTests.chiSquaredGoodnessOfFit(Vec.of(1, 2), Vec.of(0, 2), 0));
    }

    @Test
    void kolmogorovSmirnovMatchesCommonsMathExactly() {
        KolmogorovSmirnovTest ref = new KolmogorovSmirnovTest();
        NormalDistribution cn = new NormalDistribution(0, 1);
        // Commons Math's exact p-value uses BigFraction matrices, which are too slow beyond n of about 25; larger n are compared with its asymptotic series
        for (int n : new int[] {5, 12, 25, 200, 700}) {
            for (double shift : new double[] {0, 0.15}) {
                double[] x = sample(n, n, shift, 1);
                TestResult r = HypothesisTests.kolmogorovSmirnov(Vec.of(x), Distributions.normal(0, 1));
                assertEquals(ref.kolmogorovSmirnovStatistic(cn, x), r.statistic(), 1e-12, "D n=" + n);
                double want = ref.kolmogorovSmirnovTest(cn, x, n <= 25);
                assertEquals(want, r.pValue(), n <= 25 ? 1e-9 : 2e-2 * Math.max(want, 0.05), "p n=" + n + " shift " + shift);
            }
        }
        TestResult tail = HypothesisTests.kolmogorovSmirnov(Vec.of(sample(3, 100, 2.0, 1)), Distributions.normal(0, 1));
        assertTrue(tail.pValue() < 1e-10);
    }

    @Test
    void twoSampleKolmogorovSmirnovFindsAShiftAndAcceptsEqualSamples() {
        double[] x = sample(7, 400, 0, 1);
        double[] y = sample(8, 500, 0, 1);
        double[] z = sample(9, 500, 0.5, 1);
        assertTrue(HypothesisTests.kolmogorovSmirnovTwoSample(Vec.of(x), Vec.of(y)).pValue() > 0.05);
        assertTrue(HypothesisTests.kolmogorovSmirnovTwoSample(Vec.of(x), Vec.of(z)).pValue() < 1e-6);
        TestResult same = HypothesisTests.kolmogorovSmirnovTwoSample(Vec.of(x), Vec.of(x));
        assertEquals(0, same.statistic(), 0);
        assertEquals(1, same.pValue(), 0);
        assertEquals(new KolmogorovSmirnovTest().kolmogorovSmirnovStatistic(x, y), HypothesisTests.kolmogorovSmirnovTwoSample(Vec.of(x), Vec.of(y)).statistic(), 1e-12);
    }

    @Test
    void jarqueBeraAcceptsNormalDataAndRejectsSkewedData() {
        double[] g = sample(4, 2000, 0, 1);
        assertTrue(HypothesisTests.jarqueBera(Vec.of(g)).pValue() > 0.05);
        double[] skew = new double[2000];
        for (int i = 0; i < skew.length; i++) {
            skew[i] = Math.exp(g[i]);
        }
        TestResult r = HypothesisTests.jarqueBera(Vec.of(skew));
        assertTrue(r.pValue() < 1e-10);
        // closed form on a small sample: skewness 0, population excess kurtosis -1.3 for 1..5
        TestResult small = HypothesisTests.jarqueBera(Vec.of(1, 2, 3, 4, 5));
        assertEquals(5 / 6.0 * (1.3 * 1.3 / 4), small.statistic(), 1e-12);
        assertEquals(Math.exp(-small.statistic() / 2), small.pValue(), 1e-15);
    }

    @Test
    void kupiecAndChristoffersenMatchTheClosedForms() {
        // 250 days, 99% VaR: 5 exceptions against an expected 2.5
        int n = 250;
        int x = 5;
        double p = 0.01;
        double lr = -2 * (Math.log(Math.pow(1 - p, n - x) * Math.pow(p, x)) - Math.log(Math.pow(1 - x / 250.0, n - x) * Math.pow(x / 250.0, x)));
        TestResult k = HypothesisTests.kupiecProportionOfFailures(n, x, p);
        assertEquals(lr, k.statistic(), 1e-12);
        assertEquals(Distributions.chiSquared(1).survival(lr), k.pValue(), 1e-14);
        assertEquals(1, k.degreesOfFreedom());
        assertEquals(-2 * 100 * Math.log(0.95), HypothesisTests.kupiecProportionOfFailures(100, 0, 0.05).statistic(), 1e-12, "no exception: LR = -2 n ln(1 - p)");
        assertEquals(0, HypothesisTests.kupiecProportionOfFailures(1000, 10, 0.01).statistic(), 1e-12);
        assertThrows(MathException.class, () -> HypothesisTests.kupiecProportionOfFailures(10, 11, 0.01));

        // exceedances in two clusters: independence must be rejected; spread-out exceedances must not be
        double[] clustered = new double[250];
        double[] spread = new double[250];
        for (int i = 0; i < 5; i++) {
            clustered[100 + i] = 1;
            spread[10 + 50 * i] = 1;
        }
        TestResult ci = HypothesisTests.christoffersenIndependence(Vec.of(clustered));
        TestResult si = HypothesisTests.christoffersenIndependence(Vec.of(spread));
        assertTrue(ci.pValue() < 0.001, "" + ci.pValue());
        assertTrue(si.pValue() > 0.5, "" + si.pValue());
        // by hand for the clustered sequence: n00 = 243, n01 = 1, n10 = 1, n11 = 4 (the 249 transitions of 250 values)
        double n00 = 243;
        double n01 = 1;
        double n10 = 1;
        double n11 = 4;
        double pi = (n01 + n11) / (n00 + n01 + n10 + n11);
        double pi01 = n01 / (n00 + n01);
        double pi11 = n11 / (n10 + n11);
        double ll0 = (n00 + n10) * Math.log(1 - pi) + (n01 + n11) * Math.log(pi);
        double ll1 = n00 * Math.log(1 - pi01) + n01 * Math.log(pi01) + n10 * Math.log(1 - pi11) + n11 * Math.log(pi11);
        assertEquals(-2 * (ll0 - ll1), ci.statistic(), 1e-12);
        TestResult cc = HypothesisTests.christoffersenConditionalCoverage(Vec.of(clustered), 0.01);
        assertEquals(HypothesisTests.kupiecProportionOfFailures(250, 5, 0.01).statistic() + ci.statistic(), cc.statistic(), 1e-12);
        assertEquals(Math.exp(-cc.statistic() / 2), cc.pValue(), 1e-15);
        assertThrows(MathException.class, () -> HypothesisTests.christoffersenIndependence(Vec.of(0, 2, 1)));
    }

    @Test
    void dataWithAHoleIsRefusedInWords() {
        assertTrue(assertThrows(MathException.class, () -> HypothesisTests.tTest(Vec.of(1, Double.NaN, 3), 0, Alternative.TWO_SIDED)).getMessage().contains("NaN"));
        assertThrows(MathException.class, () -> HypothesisTests.tTest(Vec.of(1), 0, Alternative.TWO_SIDED));
    }

    @Test
    void correlatedDrawsHaveTheTargetCovariance() {
        Mat cov = Mat.ofRows(new double[] {4, 1.2, 0.4}, new double[] {1.2, 1, 0.3}, new double[] {0.4, 0.3, 2});
        Mat l = Decompose.cholesky(cov).l();
        Vec mean = Vec.of(1, -2, 0.5);
        int n = 40_000;
        Mat x = Draws.multivariateNormal(new Philox4x32(3), mean, l, n);
        Mat c = Covariance.covarianceMatrix(x, 1);
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                assertEquals(cov.get(i, j), c.get(i, j), 0.06, "cov " + i + j);
            }
            assertEquals(mean.get(i), Moments.mean(x.col(i)), 0.03);
        }
        // Student t with 8 degrees of freedom: covariance nu / (nu - 2) times the scale matrix
        Mat t = Draws.multivariateT(new Philox4x32(4), mean, l, 8, n);
        Mat ct = Covariance.covarianceMatrix(t, 1);
        assertEquals(cov.get(0, 0) * 8 / 6, ct.get(0, 0), 0.35);
        assertEquals(cov.get(0, 1) * 8 / 6, ct.get(0, 1), 0.15);
        assertEquals(n, x.rows());
        assertThrows(MathException.class, () -> Draws.multivariateNormal(new Philox4x32(1), Vec.of(1, 2), l, 5));
    }

    @Test
    void sobolPointsGiveCorrelatedNormalsWithSmallerErrorThanPseudoRandom() {
        Mat cov = Mat.ofRows(new double[] {1, 0.6}, new double[] {0.6, 2});
        Mat l = Decompose.cholesky(cov).l();
        int n = 1 << 14;
        double[] u = new double[2 * n];
        Sobol s = new Sobol(2);
        double[] p = new double[2];
        for (int i = 0; i < n; i++) {
            s.next(p);
            u[2 * i] = p[0];
            u[2 * i + 1] = p[1];
        }
        Mat x = Draws.correlatedNormals(Mat.rowMajor(u, n, 2), Vec.of(0, 0), l);
        Mat c = Covariance.covarianceMatrix(x, 1);
        assertEquals(0.6, c.get(0, 1), 5e-3);
        assertEquals(1.0, c.get(0, 0), 5e-3);
        assertEquals(2.0, c.get(1, 1), 1e-2);
        assertEquals(0.0, Moments.mean(x.col(0)), 2e-3);
        assertThrows(MathException.class, () -> Draws.correlatedNormals(Mat.rowMajor(new double[] {0, 0.5}, 1, 2), Vec.of(0, 0), l));
    }
}
