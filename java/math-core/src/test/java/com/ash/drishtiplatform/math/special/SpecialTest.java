/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.special;

import com.ash.drishtiplatform.math.testsupport.Tables;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.TreeMap;
import org.apache.commons.math3.special.Erf;
import org.apache.commons.math3.special.Gamma;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Special functions against the tables of tools/math_tables.py (mpmath, 40 digits) and, independently, against Commons Math 3.6.1. */
class SpecialTest {
    /** Allowed relative error per function; the error is measured as |got - want| / max(|want|, floor) where the floor is the absolute scale named per function. */
    private static final Map<String, double[]> TOL = Map.ofEntries(
            Map.entry("lnGamma", new double[] {1e-13, 5e-15}), Map.entry("gamma", new double[] {1e-12, 0}),
            Map.entry("digamma", new double[] {1e-14, 1e-15}), Map.entry("lnBeta", new double[] {1e-13, 1e-13}),
            Map.entry("erf", new double[] {2e-15, 0}), Map.entry("erfc", new double[] {1e-14, 0}),
            Map.entry("erfInv", new double[] {2e-15, 0}), Map.entry("erfcInv", new double[] {2e-15, 0}),
            Map.entry("normalQuantile", new double[] {2e-15, 0}), Map.entry("normalCdf", new double[] {3e-15, 0}),
            Map.entry("gammaP", new double[] {1e-13, 0}), Map.entry("gammaQ", new double[] {1e-13, 0}), Map.entry("beta", new double[] {1e-12, 0}));

    private static double eval(String f, double[] a) {
        return switch (f) {
            case "lnGamma" -> Special.lnGamma(a[0]);
            case "gamma" -> Special.gamma(a[0]);
            case "digamma" -> Special.digamma(a[0]);
            case "lnBeta" -> Special.lnBeta(a[0], a[1]);
            case "erf" -> Special.erf(a[0]);
            case "erfc" -> Special.erfc(a[0]);
            case "erfInv" -> Special.erfInv(a[0]);
            case "erfcInv" -> Special.erfcInv(a[0]);
            case "normalQuantile" -> Special.normalQuantile(a[0]);
            case "normalCdf" -> Special.normalCdf(a[0]);
            case "gammaP" -> Special.regularizedGammaP(a[0], a[1]);
            case "gammaQ" -> Special.regularizedGammaQ(a[0], a[1]);
            case "beta" -> Special.regularizedBeta(a[0], a[1], a[2]);
            default -> throw new IllegalArgumentException(f);
        };
    }

    @Test
    void everyTableValueIsWithinTheStatedTolerance() {
        List<Map<String, Object>> rows = Tables.read("special.jsonl");
        assertTrue(rows.size() > 400);
        Map<String, Double> worst = new TreeMap<>();
        StringBuilder bad = new StringBuilder();
        for (Map<String, Object> r : rows) {
            String f = (String) r.get("f");
            double[] a = Tables.arr(r.get("a"));
            double want = Tables.num(r.get("v"));
            if (Math.abs(want) < 1e-300 && want != 0) {
                continue; // denormal results carry fewer than 53 digits
            }
            double got = eval(f, a);
            double[] tol = TOL.get(f);
            double err = Math.abs(got - want) <= tol[1] ? 0 : Math.abs(got - want) / Math.abs(want);
            if (want == 0 && got == 0) {
                err = 0;
            }
            worst.merge(f, err, Math::max);
            if (!(err <= tol[0])) {
                bad.append(f).append(java.util.Arrays.toString(a)).append(" got ").append(got).append(" want ").append(want).append(" rel ").append(err).append('\n');
            }
        }
        System.out.println("worst relative errors: " + worst);
        assertEquals("", bad.toString());
    }

    @Test
    void agreesWithCommonsMathOnRandomArguments() {
        SplittableRandom r = new SplittableRandom(11);
        for (int i = 0; i < 400; i++) {
            double x = 0.01 + r.nextDouble() * 60;
            assertEquals(Gamma.logGamma(x), Special.lnGamma(x), 1e-12 * Math.max(1, Math.abs(Gamma.logGamma(x))), "lnGamma " + x);
            assertEquals(Gamma.digamma(x), Special.digamma(x), 1e-8, "digamma " + x); // Commons Math 3.6.1 digamma is only good to about 3e-9; mpmath is the reference
            double a = 0.1 + r.nextDouble() * 80;
            double y = r.nextDouble() * 2 * a;
            assertEquals(Gamma.regularizedGammaP(a, y), Special.regularizedGammaP(a, y), 1e-11, "P " + a + " " + y);
            double z = (r.nextDouble() - 0.5) * 8;
            assertEquals(Erf.erf(z), Special.erf(z), 1e-12, "erf " + z);
        }
    }

    @Test
    void inversesRoundTrip() {
        SplittableRandom r = new SplittableRandom(5);
        for (int i = 0; i < 300; i++) {
            double p = Math.pow(10, -r.nextDouble() * 12);
            assertEquals(p, Special.normalCdf(Special.normalQuantile(p)), 1e-14 * p, "normal " + p);
            double y = (r.nextDouble() * 2 - 1) * (r.nextBoolean() ? 1 : 1e-6);
            assertEquals(y, Special.erf(Special.erfInv(y)), 3e-16 + 1e-14 * Math.abs(y), "erfInv " + y);
            double a = Math.pow(10, r.nextDouble() * 4 - 1);
            double q = r.nextDouble();
            double x = Special.inverseRegularizedGammaP(a, q);
            double back = q > 0.5 ? 1 - Special.regularizedGammaQ(a, x) : Special.regularizedGammaP(a, x);
            assertEquals(q, back, 1e-12 * Math.min(q, 1 - q) + 1e-15, "gamma inverse " + a + " " + q);
            double b = Math.pow(10, r.nextDouble() * 3 - 0.5);
            double xb = Special.inverseRegularizedBeta(q, a, b);
            double backB = q > 0.5 ? 1 - Special.regularizedBetaUpper(xb, a, b) : Special.regularizedBeta(xb, a, b);
            assertEquals(q, backB, 1e-11 * Math.min(q, 1 - q) + 1e-14, "beta inverse " + a + " " + b + " " + q);
        }
    }

    @Test
    void identitiesAndEdges() {
        assertEquals(1.0, Special.gamma(1), 0);
        assertEquals(24.0, Special.gamma(5), 0);
        assertEquals(Math.sqrt(Math.PI), Special.gamma(0.5), 1e-15);
        assertEquals(-2 * Math.sqrt(Math.PI), Special.gamma(-0.5), 1e-14);
        assertTrue(Double.isNaN(Special.gamma(-3)));
        assertEquals(Double.POSITIVE_INFINITY, Special.lnGamma(0));
        assertEquals(Math.log(Math.sqrt(Math.PI)), Special.lnGamma(0.5), 1e-15);
        assertEquals(-0.5772156649015329, Special.digamma(1), 1e-15);
        assertEquals(0.5, Special.normalCdf(0), 0);
        assertEquals(0, Special.normalQuantile(0.5), 0);
        assertEquals(Double.NEGATIVE_INFINITY, Special.normalQuantile(0));
        assertTrue(Double.isNaN(Special.normalQuantile(1.5)));
        assertEquals(0, Special.erf(0), 0);
        assertEquals(1, Special.erf(10), 0);
        assertEquals(2, Special.erfc(-10), 0);
        assertEquals(0, Special.regularizedGammaP(2, 0), 0);
        assertEquals(1, Special.regularizedBeta(1, 2, 3), 0);
        assertTrue(Double.isNaN(Special.regularizedBeta(0.5, -1, 2)));
        assertEquals(0.5, Special.regularizedBeta(0.5, 3, 3), 1e-15, "symmetric beta");
        assertEquals(1 - Math.exp(-2), Special.regularizedGammaP(1, 2), 1e-15, "a = 1 is the exponential distribution");
    }
}
