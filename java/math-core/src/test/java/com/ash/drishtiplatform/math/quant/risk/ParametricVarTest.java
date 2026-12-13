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
import org.apache.commons.math3.distribution.NormalDistribution;
import org.apache.commons.math3.distribution.TDistribution;
import org.junit.jupiter.api.Test;

class ParametricVarTest {
    private static final List<Map<String, Object>> ROWS = Tables.read("s7.jsonl");

    private static void near(double expected, double actual, double rel, String what) {
        assertEquals(expected, actual, rel * Math.max(1, Math.abs(expected)), what + ": " + expected + " vs " + actual);
    }

    @Test
    void normalAgainstScipyAndCommonsMath() {
        int checked = 0;
        for (Map<String, Object> r : ROWS) {
            if (!r.get("k").equals("nvar")) {
                continue;
            }
            double c = Tables.num(r.get("c"));
            double mu = Tables.num(r.get("mu"));
            double sg = Tables.num(r.get("sg"));
            near(Tables.num(r.get("var")), ParametricVar.normalVar(mu, sg, c), 1e-13, "var@" + c);
            near(Tables.num(r.get("es")), ParametricVar.normalExpectedShortfall(mu, sg, c), 1e-13, "es@" + c);
            near(-mu + sg * new NormalDistribution().inverseCumulativeProbability(c), ParametricVar.normalVar(mu, sg, c), 1e-9, "commons-math@" + c);
            checked++;
        }
        assertEquals(4, checked);
    }

    @Test
    void studentTAgainstScipyAndCommonsMath() {
        int checked = 0;
        for (Map<String, Object> r : ROWS) {
            if (!r.get("k").equals("tvar")) {
                continue;
            }
            double c = Tables.num(r.get("c"));
            double nu = Tables.num(r.get("nu"));
            double mu = Tables.num(r.get("mu"));
            double sg = Tables.num(r.get("sg"));
            near(Tables.num(r.get("var")), ParametricVar.studentTVar(mu, sg, nu, c), 1e-11, "var " + nu + "@" + c);
            near(Tables.num(r.get("es")), ParametricVar.studentTExpectedShortfall(mu, sg, nu, c), 1e-9, "es " + nu + "@" + c);
            double commons = -mu + sg * Math.sqrt((nu - 2) / nu) * new TDistribution(nu).inverseCumulativeProbability(c);
            near(commons, ParametricVar.studentTVar(mu, sg, nu, c), 1e-8, "commons-math " + nu + "@" + c);
            checked++;
        }
        assertEquals(16, checked);
    }

    @Test
    void studentTTendsToNormalAndHasHeavierTails() {
        double normal = ParametricVar.normalVar(0, 1, 0.999);
        assertEquals(normal, ParametricVar.studentTVar(0, 1, 1e7, 0.999), 1e-5);
        assertTrue(ParametricVar.studentTExpectedShortfall(0, 1, 5, 0.99) > ParametricVar.normalExpectedShortfall(0, 1, 0.99));
        assertThrows(MathException.class, () -> ParametricVar.studentTVar(0, 1, 2, 0.99));
    }

    @Test
    void cornishFisherAgainstTheFormula() {
        int checked = 0;
        for (Map<String, Object> r : ROWS) {
            if (!r.get("k").equals("cf")) {
                continue;
            }
            double c = Tables.num(r.get("c"));
            double s = Tables.num(r.get("S"));
            double k = Tables.num(r.get("K"));
            if (Tables.num(r.get("ok")) == 1) {
                near(Tables.num(r.get("var")), ParametricVar.cornishFisherVar(0, 1, s, k, c), 1e-13, "cf " + s + "," + k + "@" + c);
            } else {
                assertThrows(MathException.class, () -> ParametricVar.cornishFisherVar(0, 1, s, k, c));
            }
            checked++;
        }
        assertEquals(16, checked);
        assertEquals(ParametricVar.normalVar(5, 2, 0.99), ParametricVar.cornishFisherVar(5, 2, 0, 0, 0.99), 1e-15);
    }

    @Test
    void portfolioAndComponents() {
        Mat cov = Mat.ofRows(new double[] {4, 1, 0.5}, new double[] {1, 9, -2}, new double[] {0.5, -2, 16});
        Vec w = Vec.of(10, -5, 3);
        double var = ParametricVar.normalPortfolioVar(w, cov, 0.99);
        double[] comp = ParametricVar.componentNormalVar(w, cov, 0.99);
        double s = comp[0] + comp[1] + comp[2];
        assertEquals(var, s, 1e-12 * var);
        // by hand: w' cov w = 400 + 225 + 144 + 2 (10)(-5)(1) + 2 (10)(3)(0.5) + 2 (-5)(3)(-2) = 769 - 100 + 30 + 60 = 759
        assertEquals(new NormalDistribution().inverseCumulativeProbability(0.99) * Math.sqrt(759), var, 1e-8);
    }

    @Test
    void refusals() {
        assertThrows(MathException.class, () -> ParametricVar.normalVar(0, -1, 0.99));
        assertThrows(MathException.class, () -> ParametricVar.normalVar(Double.NaN, 1, 0.99));
        assertThrows(MathException.class, () -> ParametricVar.normalVar(0, 1, 1));
    }
}
