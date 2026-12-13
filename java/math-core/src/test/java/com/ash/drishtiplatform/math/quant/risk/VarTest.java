/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quant.risk;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.testsupport.Tables;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class VarTest {
    private static final List<Map<String, Object>> ROWS = Tables.read("s7.jsonl");

    private static void near(double expected, double actual, double rel, String what) {
        assertEquals(expected, actual, rel * Math.max(1, Math.abs(expected)), what + ": " + expected + " vs " + actual);
    }

    private static List<Map<String, Object>> rows(String k) {
        return ROWS.stream().filter(r -> r.get("k").equals(k)).toList();
    }

    @Test
    void historicalAgainstNumpyOnSeededData() {
        int checked = 0;
        for (Map<String, Object> r : rows("var")) {
            Vec pnl = Vec.of(Tables.arr(r.get("pnl")));
            double c = Tables.num(r.get("c"));
            String w = r.get("n") + "@" + c;
            near(Tables.num(r.get("kth")), Var.valueAtRisk(pnl, c, VarRule.KTH_WORST), 1e-12, "kth " + w);
            near(Tables.num(r.get("interp")), Var.valueAtRisk(pnl, c, VarRule.INTERPOLATED), 1e-12, "interpolated " + w);
            near(Tables.num(r.get("esk")), Var.expectedShortfall(pnl, c, TailRule.WORST_K), 1e-12, "es worst-k " + w);
            near(Tables.num(r.get("esf")), Var.expectedShortfall(pnl, c, TailRule.FRACTIONAL), 1e-12, "es fractional " + w);
            checked++;
        }
        assertEquals(16, checked);
    }

    @Test
    void byHandOnTwentyScenarios() {
        double[] x = new double[20];
        for (int i = 0; i < 20; i++) {
            x[i] = (i * 7 % 20) - 10.0; // a permutation of -10..9
        }
        Vec pnl = Vec.of(x);
        // 90%: t = 2, so the 2nd worst loss is 9 and the mean of the two worst is 9.5
        assertEquals(9.0, Var.valueAtRisk(pnl, 0.9, VarRule.KTH_WORST));
        assertEquals(9.0, Var.valueAtRisk(pnl, 0.9, VarRule.INTERPOLATED));
        assertEquals(9.5, Var.expectedShortfall(pnl, 0.9, TailRule.WORST_K));
        assertEquals(9.5, Var.expectedShortfall(pnl, 0.9, TailRule.FRACTIONAL));
        // 87.5%: t = 2.5: kth-worst is the 3rd (8), interpolated is halfway between the 2nd and 3rd (8.5)
        assertEquals(8.0, Var.valueAtRisk(pnl, 0.875, VarRule.KTH_WORST));
        assertEquals(8.5, Var.valueAtRisk(pnl, 0.875, VarRule.INTERPOLATED));
        assertEquals((10 + 9 + 8) / 3.0, Var.expectedShortfall(pnl, 0.875, TailRule.WORST_K), 1e-15);
        assertEquals((10 + 9 + 0.5 * 8) / 2.5, Var.expectedShortfall(pnl, 0.875, TailRule.FRACTIONAL), 1e-15);
        // a tail smaller than one scenario is the worst scenario
        assertEquals(10.0, Var.valueAtRisk(pnl, 0.99, VarRule.INTERPOLATED));
        assertEquals(10.0, Var.expectedShortfall(pnl, 0.99, TailRule.FRACTIONAL));
    }

    @Test
    void nearTieIsNotRoundedUp() {
        double[] x = new double[500];
        for (int i = 0; i < 500; i++) {
            x[i] = -i; // losses 0..499
        }
        // 500 * (1 - 0.99) is 5.000000000000004 in floating point: the 5th worst loss (495), not the 6th
        assertEquals(495.0, Var.valueAtRisk(Vec.of(x), 0.99, VarRule.KTH_WORST));
        assertEquals(495.0, Var.valueAtRisk(Vec.of(x), 0.99, VarRule.INTERPOLATED));
    }

    @Test
    void esIsNeverBelowVarAndAGainIsNegative() {
        Vec gains = Vec.of(1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
        assertEquals(-1.0, Var.valueAtRisk(gains, 0.9, VarRule.KTH_WORST));
        assertTrue(Var.expectedShortfall(gains, 0.9, TailRule.FRACTIONAL) >= Var.valueAtRisk(gains, 0.9, VarRule.KTH_WORST));
    }

    @Test
    void weightedEqualsUnweightedForEqualWeights() {
        for (Map<String, Object> r : rows("var")) {
            Vec pnl = Vec.of(Tables.arr(r.get("pnl")));
            double c = Tables.num(r.get("c"));
            double[] eq = new double[pnl.length()];
            java.util.Arrays.fill(eq, 1.0 / eq.length);
            near(Var.valueAtRisk(pnl, c, VarRule.KTH_WORST), Var.weightedValueAtRisk(pnl, Vec.of(eq), c), 1e-15, "var " + r.get("n") + "@" + c);
            near(Var.expectedShortfall(pnl, c, TailRule.FRACTIONAL), Var.weightedExpectedShortfall(pnl, Vec.of(eq), c), 1e-12, "es " + r.get("n") + "@" + c);
        }
    }

    @Test
    void weightedAgainstNumpy() {
        int checked = 0;
        for (Map<String, Object> r : rows("wvar")) {
            Vec pnl = Vec.of(Tables.arr(r.get("pnl")));
            Vec w = Vec.of(Tables.arr(r.get("w")));
            double c = Tables.num(r.get("c"));
            near(Tables.num(r.get("var")), Var.weightedValueAtRisk(pnl, w, c), 1e-13, r.get("name") + " var@" + c);
            near(Tables.num(r.get("es")), Var.weightedExpectedShortfall(pnl, w, c), 1e-12, r.get("name") + " es@" + c);
            checked++;
        }
        assertEquals(6, checked);
    }

    @Test
    void ageWeights() {
        Map<String, Object> r = rows("age").get(0);
        double[] w = Var.ageWeights(10, 0.9);
        double[] ref = Tables.arr(r.get("w"));
        double s = 0;
        for (int i = 0; i < 10; i++) {
            near(ref[i], w[i], 1e-14, "weight " + i);
            s += w[i];
        }
        assertEquals(1.0, s, 1e-14);
        assertTrue(w[9] > w[0], "the newest scenario weighs most");
        assertArrayEquals(new double[] {0.25, 0.25, 0.25, 0.25}, Var.ageWeights(4, 1.0));
        assertThrows(MathException.class, () -> Var.ageWeights(4, 0));
    }

    @Test
    void volatilityScaling() {
        double[] out = Var.volatilityScaled(Vec.of(-2, 3, 4), Vec.of(1, 3, 2), 1.5);
        assertArrayEquals(new double[] {-3, 1.5, 3}, out, 1e-15);
        assertThrows(MathException.class, () -> Var.volatilityScaled(Vec.of(1), Vec.of(0), 1));
        assertThrows(MathException.class, () -> Var.volatilityScaled(Vec.of(1, 2), Vec.of(1), 1));
    }

    @Test
    void componentsAgainstNumpyAndTheyAddUp() {
        int checked = 0;
        for (Map<String, Object> r : rows("comp")) {
            int n = (int) Tables.num(r.get("n"));
            int m = (int) Tables.num(r.get("m"));
            double c = Tables.num(r.get("c"));
            Mat p = Mat.rowMajor(Tables.arr(r.get("p")), n, m);
            double[] total = new double[n];
            for (int s = 0; s < n; s++) {
                for (int j = 0; j < m; j++) {
                    total[s] += p.get(s, j);
                }
            }
            Vec tv = Vec.of(total);
            double[] kth = Var.componentVar(p, c, VarRule.KTH_WORST);
            double[] interp = Var.componentVar(p, c, VarRule.INTERPOLATED);
            double[] esk = Var.componentExpectedShortfall(p, c, TailRule.WORST_K);
            double[] esf = Var.componentExpectedShortfall(p, c, TailRule.FRACTIONAL);
            double[] rk = Tables.arr(r.get("kth"));
            double[] ri = Tables.arr(r.get("interp"));
            double[] rek = Tables.arr(r.get("esk"));
            double[] ref = Tables.arr(r.get("esf"));
            for (int j = 0; j < m; j++) {
                near(rk[j], kth[j], 1e-12, "kth " + j);
                near(ri[j], interp[j], 1e-12, "interp " + j);
                near(rek[j], esk[j], 1e-12, "esk " + j);
                near(ref[j], esf[j], 1e-12, "esf " + j);
            }
            near(Var.valueAtRisk(tv, c, VarRule.KTH_WORST), sum(kth), 1e-12, "sum of kth components");
            near(Var.valueAtRisk(tv, c, VarRule.INTERPOLATED), sum(interp), 1e-12, "sum of interpolated components");
            near(Var.expectedShortfall(tv, c, TailRule.WORST_K), sum(esk), 1e-12, "sum of worst-k components");
            near(Var.expectedShortfall(tv, c, TailRule.FRACTIONAL), sum(esf), 1e-12, "sum of fractional components");
            checked++;
        }
        assertEquals(3, checked);
    }

    private static double sum(double[] a) {
        double s = 0;
        for (double v : a) {
            s += v;
        }
        return s;
    }

    @Test
    void incrementalIsTheDifferenceOfTwoMeasures() {
        Vec base = Vec.of(-5, -3, -1, 0, 2, 4, 6, 8, 10, 12);
        Vec added = Vec.of(1, -4, 2, -1, 0, 3, -2, 1, 0, -1);
        double inc = Var.incrementalVar(base, added, 0.8, VarRule.KTH_WORST);
        // base: the 2nd worst loss is 3; base + added = -4, -7, 1, -1, 2, 7, 4, 9, 10, 11: the 2nd worst loss is 4
        assertEquals(1.0, inc);
        assertThrows(MathException.class, () -> Var.incrementalVar(base, Vec.of(1, 2), 0.9, VarRule.KTH_WORST));
    }

    @Test
    void refusalsAreInWords() {
        Vec ok = Vec.of(1, 2, 3);
        assertThrows(MathException.class, () -> Var.valueAtRisk(ok, 1.0, VarRule.KTH_WORST));
        assertThrows(MathException.class, () -> Var.valueAtRisk(ok, 0, VarRule.KTH_WORST));
        MathException e = assertThrows(MathException.class, () -> Var.valueAtRisk(Vec.of(1, Double.NaN), 0.9, VarRule.KTH_WORST));
        assertTrue(e.getMessage().contains("NaN"), e.getMessage());
        assertThrows(MathException.class, () -> Var.valueAtRisk(Vec.of(), 0.9, VarRule.KTH_WORST));
        assertThrows(MathException.class, () -> Var.weightedValueAtRisk(ok, Vec.of(1, -1, 1), 0.9));
        assertThrows(MathException.class, () -> Var.weightedValueAtRisk(ok, Vec.of(0, 0, 0), 0.9));
        assertThrows(MathException.class, () -> Var.weightedValueAtRisk(ok, Vec.of(1, 1), 0.9));
        assertThrows(MathException.class, () -> Var.componentVar(Mat.rowMajor(new double[0], 0, 0), 0.9, VarRule.KTH_WORST));
    }

    @Test
    void viewKindsAgree() {
        double[] x = Tables.arr(rows("var").get(0).get("pnl"));
        double[] padded = new double[2 * x.length];
        for (int i = 0; i < x.length; i++) {
            padded[2 * i] = x[i];
        }
        assertEquals(Var.valueAtRisk(Vec.of(x), 0.99, VarRule.INTERPOLATED), Var.valueAtRisk(Vec.of(padded, 0, x.length, 2), 0.99, VarRule.INTERPOLATED));
        assertEquals(Var.expectedShortfall(Vec.of(x), 0.99, TailRule.FRACTIONAL), Var.expectedShortfall(Vec.of(padded, 0, x.length, 2), 0.99, TailRule.FRACTIONAL));
    }
}
