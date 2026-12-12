/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import org.apache.commons.math3.stat.regression.OLSMultipleLinearRegression;
import org.junit.jupiter.api.Test;

/** Regression against numpy and scipy tables (tools/math_tables.py s6), Apache Commons Math, an exact polynomial, and the streaming form. */
class RegressionTest {
    static List<Map<String, Object>> rows(String kind) {
        return Tables.read("s6.jsonl").stream().filter(r -> kind.equals(r.get("k"))).toList();
    }

    static boolean flag(Map<String, Object> r, String key) {
        return Tables.num(r.get(key)) == 1.0;
    }

    static void close(double[] want, double[] got, double rel, String what) {
        assertEquals(want.length, got.length, what);
        for (int i = 0; i < want.length; i++) {
            assertEquals(want[i], got[i], rel * Math.max(Math.abs(want[i]), 1e-3), what + "[" + i + "]");
        }
    }

    private static Mat x(Map<String, Object> r) {
        return Mat.rowMajor(Tables.arr(r.get("x")), (int) Tables.num(r.get("n")), (int) Tables.num(r.get("p")));
    }

    @Test
    void olsAndWlsMatchNumpyAndScipy() {
        int seen = 0;
        for (Map<String, Object> r : rows("ols")) {
            boolean icpt = flag(r, "icpt");
            RegressionFit f = Regression.ols(x(r), Vec.of(Tables.arr(r.get("y"))), icpt);
            check(r, f);
            seen++;
        }
        for (Map<String, Object> r : rows("wls")) {
            RegressionFit f = Regression.wls(x(r), Vec.of(Tables.arr(r.get("y"))), Vec.of(Tables.arr(r.get("w"))), true);
            check(r, f);
            seen++;
        }
        assertEquals(3, seen);
    }

    private static void check(Map<String, Object> r, RegressionFit f) {
        close(Tables.arr(r.get("beta")), f.coefficients(), 1e-11, "beta");
        close(Tables.arr(r.get("se")), f.standardErrors(), 1e-11, "se");
        close(Tables.arr(r.get("t")), f.tStatistics(), 1e-10, "t");
        double[] pv = Tables.arr(r.get("pv"));
        for (int i = 0; i < pv.length; i++) {
            assertEquals(pv[i], f.pValues()[i], 1e-10 * Math.max(pv[i], 1e-12) + 1e-14, "p" + i);
        }
        assertEquals(Tables.num(r.get("r2")), f.rSquared(), 1e-12);
        assertEquals(Tables.num(r.get("adj")), f.adjustedRSquared(), 1e-12);
        assertEquals(Tables.num(r.get("s2")), f.residualVariance(), 1e-11 * Tables.num(r.get("s2")));
    }

    @Test
    void ridgeMatchesTheClosedForm() {
        for (Map<String, Object> r : rows("ridge")) {
            boolean icpt = flag(r, "icpt");
            RegressionFit f = Regression.ridge(x(r), Vec.of(Tables.arr(r.get("y"))), Tables.num(r.get("lam")), icpt);
            close(Tables.arr(r.get("beta")), f.coefficients(), 1e-11, "ridge beta");
            assertTrue(Double.isNaN(f.standardErrors()[0]));
        }
    }

    @Test
    void ridgeWithZeroPenaltyIsOlsAndShrinksWithLambda() {
        Map<String, Object> r = rows("ols").get(0);
        Mat x = x(r);
        Vec y = Vec.of(Tables.arr(r.get("y")));
        close(Regression.ols(x, y, true).coefficients(), Regression.ridge(x, y, 0.0, true).coefficients(), 1e-10, "lambda 0");
        double last = Double.MAX_VALUE;
        for (double lam : new double[] {0.1, 1, 10, 100, 1000}) {
            double[] b = Regression.ridge(x, y, lam, true).coefficients();
            double norm = b[1] * b[1] + b[2] * b[2] + b[3] * b[3];
            assertTrue(norm < last, "the slopes shrink as lambda grows");
            last = norm;
        }
    }

    @Test
    void olsMatchesApacheCommonsMath() {
        SplittableRandom rnd = new SplittableRandom(3);
        int n = 500;
        int p = 4;
        double[] xs = new double[n * p];
        double[] ys = new double[n];
        double[][] xr = new double[n][p];
        for (int i = 0; i < n; i++) {
            ys[i] = 3;
            for (int j = 0; j < p; j++) {
                xr[i][j] = rnd.nextDouble() * 10 - 5 + 100 * (j == 3 ? 1 : 0);
                xs[i * p + j] = xr[i][j];
                ys[i] += (j + 1) * xr[i][j] * 0.1;
            }
            ys[i] += rnd.nextDouble() - 0.5;
        }
        OLSMultipleLinearRegression cm = new OLSMultipleLinearRegression();
        cm.newSampleData(ys, xr);
        RegressionFit f = Regression.ols(Mat.rowMajor(xs, n, p), Vec.of(ys), true);
        close(cm.estimateRegressionParameters(), f.coefficients(), 1e-9, "beta");
        close(cm.estimateRegressionParametersStandardErrors(), f.standardErrors(), 1e-9, "se");
        assertEquals(cm.calculateRSquared(), f.rSquared(), 1e-12);
        assertEquals(cm.estimateErrorVariance(), f.residualVariance(), 1e-11);
    }

    @Test
    void exactPolynomialWampler1() {
        // NIST StRD Wampler 1: y = 1 + x + x^2 + x^3 + x^4 + x^5 for x = 0..20, every coefficient exactly 1
        int n = 21;
        double[] xs = new double[n * 5];
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            double v = 1;
            for (int j = 0; j < 5; j++) {
                v *= i;
                xs[i * 5 + j] = v;
            }
            y[i] = 1 + xs[i * 5] + xs[i * 5 + 1] + xs[i * 5 + 2] + xs[i * 5 + 3] + xs[i * 5 + 4];
        }
        RegressionFit f = Regression.ols(Mat.rowMajor(xs, n, 5), Vec.of(y), true);
        for (double b : f.coefficients()) {
            assertEquals(1.0, b, 1e-7);
        }
        assertEquals(1.0, f.rSquared(), 1e-14);
    }

    @Test
    void equalWeightsGiveOlsBitForBit() {
        Map<String, Object> r = rows("ols").get(0);
        Vec y = Vec.of(Tables.arr(r.get("y")));
        double[] ones = new double[y.length()];
        java.util.Arrays.fill(ones, 1.0);
        assertArrayEquals(Regression.ols(x(r), y, true).coefficients(), Regression.wls(x(r), y, Vec.of(ones), true).coefficients());
    }

    @Test
    void huberMatchesTheIndependentIterationAndResistsOutliers() {
        Map<String, Object> r = rows("huber").get(0);
        Mat x = x(r);
        Vec y = Vec.of(Tables.arr(r.get("y")));
        RegressionFit h = Regression.huber(x, y, Tables.num(r.get("c")), true);
        close(Tables.arr(r.get("beta")), h.coefficients(), 1e-8, "huber");
        RegressionFit o = Regression.ols(x, y, true);
        // the generating coefficients are 1.5, 2, -1, 0.5: Huber is nearer than OLS on the contaminated data
        double[] truth = {1.5, 2.0, -1.0, 0.5};
        double eh = 0;
        double eo = 0;
        for (int j = 0; j < 4; j++) {
            eh += Math.abs(h.coefficients()[j] - truth[j]);
            eo += Math.abs(o.coefficients()[j] - truth[j]);
        }
        assertTrue(eh < eo / 2, "huber " + eh + " ols " + eo);
        assertTrue(h.standardErrors()[1] > 0 && h.pValues()[1] < 1e-6);
    }

    @Test
    void streamingNormalEquationsAgreeWithOlsAndDoNotDependOnChunks() {
        for (Map<String, Object> r : rows("ols")) {
            boolean icpt = flag(r, "icpt");
            int n = (int) Tables.num(r.get("n"));
            int p = (int) Tables.num(r.get("p"));
            double[] xs = Tables.arr(r.get("x"));
            double[] ys = Tables.arr(r.get("y"));
            double[] flat = new double[n * (p + 1)];
            for (int i = 0; i < n; i++) {
                System.arraycopy(xs, i * p, flat, i * (p + 1), p);
                flat[i * (p + 1) + p] = ys[i];
            }
            RegressionFit want = Regression.ols(Mat.rowMajor(xs, n, p), Vec.of(ys), icpt);
            RegressionAccumulator one = new RegressionAccumulator(p, icpt);
            one.add(Vec.of(flat));
            RegressionFit a = one.result();
            close(want.coefficients(), a.coefficients(), 1e-9, "coef");
            close(want.standardErrors(), a.standardErrors(), 1e-8, "se");
            assertEquals(want.rSquared(), a.rSquared(), 1e-9);
            RegressionAccumulator pieces = new RegressionAccumulator(p, icpt);
            for (int from = 0; from < flat.length; from += 37) { // chunks that cut rows
                pieces.add(Vec.of(flat, from, Math.min(37, flat.length - from), 1));
            }
            assertArrayEquals(a.coefficients(), pieces.result().coefficients(), "chunk lengths change no bit");
            Span span = Span.ofArrays(java.util.Arrays.copyOfRange(flat, 0, (p + 1) * 20), java.util.Arrays.copyOfRange(flat, (p + 1) * 20, flat.length));
            assertArrayEquals(a.coefficients(), Regression.olsOfSpan(span, p, icpt).coefficients(), "span chunk borders change no bit");
            RegressionAccumulator left = new RegressionAccumulator(p, icpt);
            RegressionAccumulator right = new RegressionAccumulator(p, icpt);
            left.add(Vec.of(flat, 0, (p + 1) * 25, 1));
            right.add(Vec.of(flat, (p + 1) * 25, flat.length - (p + 1) * 25, 1));
            left.merge(right);
            close(a.coefficients(), left.result().coefficients(), 1e-11, "merge");
        }
    }

    @Test
    void streamingKeepsAHugeInterceptOffsetAccurate() {
        SplittableRandom rnd = new SplittableRandom(8);
        int n = 20000;
        double[] flat = new double[n * 2];
        for (int i = 0; i < n; i++) {
            double x = 1e6 + rnd.nextDouble();
            flat[2 * i] = x;
            flat[2 * i + 1] = 5 + 2 * x + (rnd.nextDouble() - 0.5) * 0.01;
        }
        RegressionAccumulator acc = new RegressionAccumulator(1, true);
        acc.add(Vec.of(flat));
        double[] xs = new double[n];
        double[] ys = new double[n];
        for (int i = 0; i < n; i++) {
            xs[i] = flat[2 * i];
            ys[i] = flat[2 * i + 1];
        }
        RegressionFit qr = Regression.ols(Mat.rowMajor(xs, n, 1), Vec.of(ys), true);
        assertEquals(qr.coefficients()[1], acc.result().coefficients()[1], 1e-8); // the sampling error of the slope is 7e-5, both agree far beyond it
        assertEquals(qr.coefficients()[0], acc.result().coefficients()[0], 1e-1);
        assertEquals(qr.standardErrors()[1], acc.result().standardErrors()[1], 1e-9);
    }

    @Test
    void refusalsAreInWords() {
        Mat x = Mat.rowMajor(new double[] {1, 2, 2, 4, 3, 6, 4, 8, 5, 10}, 5, 2);
        MathException e = assertThrows(MathException.class, () -> Regression.ols(x, Vec.of(1, 2, 3, 4, 5), true));
        assertTrue(e.getMessage().contains("rank deficient"), e.getMessage());
        assertThrows(MathException.class, () -> Regression.ols(Mat.rowMajor(new double[] {1, 2}, 2, 1), Vec.of(1, 2), true));
        assertThrows(IllegalArgumentException.class, () -> Regression.ols(x, Vec.of(1, 2, 3), true));
        assertThrows(IllegalArgumentException.class, () -> Regression.ridge(x, Vec.of(1, 2, 3, 4, 5), -1, true));
        assertThrows(MathException.class, () -> new RegressionAccumulator(2, true).result());
    }

    @Test
    void predictAndResiduals() {
        Mat x = Mat.rowMajor(new double[] {0, 1, 2, 3}, 4, 1);
        Vec y = Vec.of(1, 3, 5, 7);
        RegressionFit f = Regression.ols(x, y, true);
        assertEquals(9.0, f.predict(Vec.of(4)), 1e-12);
        for (double r : Regression.residuals(x, y, f)) {
            assertEquals(0.0, r, 1e-12);
        }
    }
}
