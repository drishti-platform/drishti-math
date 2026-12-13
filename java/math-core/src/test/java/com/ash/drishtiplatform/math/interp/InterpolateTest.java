/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.interp;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.testsupport.Tables;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** Curves and surfaces against scipy tables (tools/math_tables.py s8), exact polynomials, shape properties and the extrapolation rules. */
class InterpolateTest {
    private static List<Map<String, Object>> rows(String k) {
        return Tables.read("s8.jsonl").stream().filter(r -> k.equals(r.get("k"))).toList();
    }

    private static void near(double want, double got, double rel, String what) {
        assertEquals(want, got, rel * Math.max(1.0, Math.abs(want)), what);
    }

    @Test
    void everyKindMatchesScipyInValueSlopeAndIntegral() {
        int checked = 0;
        for (Map<String, Object> r : rows("curve")) {
            InterpolationKind kind = InterpolationKind.valueOf((String) r.get("kind"));
            Curve c = Interpolate.curve(Vec.of(Tables.arr(r.get("x"))), Vec.of(Tables.arr(r.get("y"))), kind, Extrapolation.FLAT);
            double[] q = Tables.arr(r.get("q"));
            double[] v = Tables.arr(r.get("v"));
            double[] s = Tables.arr(r.get("slope"));
            for (int i = 0; i < q.length; i++) {
                near(v[i], c.value(q[i]), 1e-12, kind + " value at " + q[i]);
                near(s[i], c.slope(q[i]), 1e-11, kind + " slope at " + q[i]);
            }
            near(Tables.num(r.get("integral")), c.integral(Tables.num(r.get("lo")), Tables.num(r.get("hi"))), 1e-11, kind + " integral");
            checked++;
        }
        assertEquals(20, checked);
    }

    @Test
    void nodesAreReproducedAndTheArgumentOrderOfTheIntegralFlipsTheSign() {
        double[] x = {1, 2.5, 4, 7};
        double[] y = {2, 3, 1.5, 4};
        for (InterpolationKind k : InterpolationKind.values()) {
            Curve c = Interpolate.curve(Vec.of(x), Vec.of(y), k, Extrapolation.FLAT);
            for (int i = 0; i < x.length; i++) {
                near(y[i], c.value(x[i]), 1e-14, k + " node " + i);
            }
            assertEquals(-c.integral(1.2, 6.5), c.integral(6.5, 1.2), 1e-14);
            assertEquals(c.integral(1.2, 3), c.integral(1.2, 2.5) + c.integral(2.5, 3), 1e-13);
        }
    }

    @Test
    void notAKnotSplineReproducesACubicAndNaturalDoesNot() {
        double[] x = {0, 0.7, 1.5, 2.2, 3.4, 4.0};
        double[] y = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            y[i] = 1 - 2 * x[i] + 0.5 * x[i] * x[i] + 0.25 * x[i] * x[i] * x[i];
        }
        Curve nak = Interpolate.curve(Vec.of(x), Vec.of(y), InterpolationKind.NOT_A_KNOT_CUBIC, Extrapolation.ERROR);
        Curve nat = Interpolate.curve(Vec.of(x), Vec.of(y), InterpolationKind.NATURAL_CUBIC, Extrapolation.ERROR);
        double t = 3.1;
        double want = 1 - 2 * t + 0.5 * t * t + 0.25 * t * t * t;
        assertEquals(want, nak.value(t), 1e-12);
        assertEquals(-2 + t + 0.75 * t * t, nak.slope(t), 1e-11);
        assertTrue(Math.abs(nat.value(0.05) - (1 - 0.1 + 0.00125 + 0.25 * 0.000125)) > 1e-4, "the natural end condition bends the end");
        // three nodes not-a-knot: the parabola through them
        Curve p = Interpolate.curve(Vec.of(0, 1, 3), Vec.of(1, 2, 10), InterpolationKind.NOT_A_KNOT_CUBIC, Extrapolation.ERROR);
        assertEquals(5.0, p.value(2), 1e-13); // p(x) = 1 + x + x (x - 1)
        assertEquals(1.25, p.value(0.5), 1e-13);
        assertEquals(1.0, p.slope(0.5), 1e-13); // p'(x) = 2x, at 0.5
    }

    @Test
    void monotoneCubicNeverOvershootsAndKeepsFlatRuns() {
        double[] x = {0, 1, 2, 3, 4, 5, 6};
        double[] y = {0, 0, 0.1, 5, 5.1, 5.1, 9};
        Curve c = Interpolate.curve(Vec.of(x), Vec.of(y), InterpolationKind.MONOTONE_CUBIC, Extrapolation.FLAT);
        double prev = -1;
        for (int i = 0; i <= 600; i++) {
            double t = i * 0.01;
            double v = c.value(t);
            assertTrue(v >= prev - 1e-12, "monotone at " + t);
            assertTrue(v >= 0 && v <= 9 + 1e-12);
            prev = v;
        }
        assertEquals(0, c.value(0.5), 1e-15, "flat run stays flat");
        assertEquals(5.1, c.value(4.5), 1e-15);
        Curve spline = Interpolate.curve(Vec.of(x), Vec.of(y), InterpolationKind.NOT_A_KNOT_CUBIC, Extrapolation.FLAT);
        boolean overshoots = false;
        for (int i = 0; i <= 600; i++) {
            overshoots |= spline.value(i * 0.01) < -1e-3;
        }
        assertTrue(overshoots, "the plain spline does overshoot the same data (the reason for PCHIP)");
    }

    @Test
    void extrapolationRules() {
        double[] x = {1, 2, 4};
        double[] y = {2, 3, 7};
        Curve flat = Interpolate.curve(Vec.of(x), Vec.of(y), InterpolationKind.LINEAR, Extrapolation.FLAT);
        assertEquals(2, flat.value(-5), 0);
        assertEquals(7, flat.value(40), 0);
        assertEquals(0, flat.slope(40), 0);
        Curve lin = Interpolate.curve(Vec.of(x), Vec.of(y), InterpolationKind.LINEAR, Extrapolation.LINEAR);
        assertEquals(2 - 1 * 3, lin.value(-2), 1e-14);
        assertEquals(7 + 2 * 3, lin.value(7), 1e-14);
        assertEquals(2, lin.slope(7), 0);
        Curve err = Interpolate.curve(Vec.of(x), Vec.of(y), InterpolationKind.LINEAR, Extrapolation.ERROR);
        assertThrows(MathException.class, () -> err.value(0.99));
        assertThrows(MathException.class, () -> err.integral(1, 4.5));
        // log-linear: the exponential continues
        Curve lg = Interpolate.curve(Vec.of(1, 2), Vec.of(1, Math.E), InterpolationKind.LOG_LINEAR, Extrapolation.LINEAR);
        assertEquals(Math.exp(3), lg.value(4), 1e-12);
        assertEquals(Math.exp(3), lg.slope(4), 1e-12);
        // the integral over the extrapolated parts adds up, for every kind and both rules
        for (InterpolationKind k : InterpolationKind.values()) {
            for (Extrapolation e : new Extrapolation[] {Extrapolation.FLAT, Extrapolation.LINEAR}) {
                Curve c = Interpolate.curve(Vec.of(x), Vec.of(y), k, e);
                assertEquals(c.integral(-1, 6), c.integral(-1, 1.5) + c.integral(1.5, 3.2) + c.integral(3.2, 6), 1e-12, k + " " + e);
                double h = 1e-6;
                assertEquals((c.integral(-1, 6 + h) - c.integral(-1, 6 - h)) / (2 * h), c.value(6), 1e-6, k + " " + e + " derivative of the integral");
            }
        }
    }

    @Test
    void invalidNodesAreRefusedInWords() {
        assertThrows(MathException.class, () -> Interpolate.curve(Vec.of(1), Vec.of(1), InterpolationKind.LINEAR, Extrapolation.FLAT));
        assertThrows(MathException.class, () -> Interpolate.curve(Vec.of(1, 1), Vec.of(1, 2), InterpolationKind.LINEAR, Extrapolation.FLAT));
        assertThrows(MathException.class, () -> Interpolate.curve(Vec.of(1, 2), Vec.of(1, 2, 3), InterpolationKind.LINEAR, Extrapolation.FLAT));
        assertThrows(MathException.class, () -> Interpolate.curve(Vec.of(1, 2), Vec.of(1, -2), InterpolationKind.LOG_LINEAR, Extrapolation.FLAT));
        assertThrows(IllegalArgumentException.class, () -> Interpolate.curve(Vec.of(1, 2), Vec.of(1, Double.NaN), InterpolationKind.LINEAR, Extrapolation.FLAT));
        assertThrows(IllegalArgumentException.class, () -> Interpolate.curve(Vec.of(1, 2), Vec.of(1, 2), InterpolationKind.LINEAR, Extrapolation.FLAT).value(Double.NaN));
    }

    @Test
    void surfacesMatchScipy() {
        int checked = 0;
        for (Map<String, Object> r : rows("surf")) {
            InterpolationKind kind = InterpolationKind.valueOf((String) r.get("kind"));
            double[] x = Tables.arr(r.get("x"));
            double[] y = Tables.arr(r.get("y"));
            Surface s = Interpolate.surface(Vec.of(x), Vec.of(y), Mat.rowMajor(Tables.arr(r.get("z")), x.length, y.length), kind, Extrapolation.ERROR);
            double[] px = Tables.arr(r.get("px"));
            double[] py = Tables.arr(r.get("py"));
            double[] v = Tables.arr(r.get("v"));
            double[] dx = Tables.arr(r.get("dx"));
            double[] dy = Tables.arr(r.get("dy"));
            for (int i = 0; i < px.length; i++) {
                near(v[i], s.value(px[i], py[i]), 1e-12, kind + " value " + i);
                if (dx.length > 0) {
                    near(dx[i], s.slopeX(px[i], py[i]), 1e-10, kind + " dx " + i);
                    near(dy[i], s.slopeY(px[i], py[i]), 1e-10, kind + " dy " + i);
                }
            }
            checked++;
        }
        assertEquals(9, checked);
    }

    @Test
    void bilinearAndBicubicAreExactOnTheirPolynomials() {
        double[] x = {0, 0.8, 2.0, 3.1, 4.5};
        double[] y = {-1, 0, 1.3, 2.2};
        double[] zl = new double[x.length * y.length];
        double[] zc = new double[x.length * y.length];
        for (int i = 0; i < x.length; i++) {
            for (int j = 0; j < y.length; j++) {
                zl[i * y.length + j] = 1 + 2 * x[i] + 3 * y[j] + 4 * x[i] * y[j];
                zc[i * y.length + j] = 1 + x[i] * x[i] * x[i] - 2 * x[i] * y[j] * y[j] + 0.5 * x[i] * x[i] * y[j] * y[j] * y[j];
            }
        }
        Surface bl = Interpolate.surface(Vec.of(x), Vec.of(y), Mat.rowMajor(zl, x.length, y.length), InterpolationKind.LINEAR, Extrapolation.ERROR);
        Surface bc = Interpolate.surface(Vec.of(x), Vec.of(y), Mat.rowMajor(zc, x.length, y.length), InterpolationKind.NOT_A_KNOT_CUBIC, Extrapolation.ERROR);
        double px = 2.7;
        double py = 0.9;
        assertEquals(1 + 2 * px + 3 * py + 4 * px * py, bl.value(px, py), 1e-13);
        assertEquals(2 + 4 * py, bl.slopeX(px, py), 1e-12);
        assertEquals(3 + 4 * px, bl.slopeY(px, py), 1e-12);
        assertEquals(1 + px * px * px - 2 * px * py * py + 0.5 * px * px * py * py * py, bc.value(px, py), 1e-11);
        assertEquals(3 * px * px - 2 * py * py + px * py * py * py, bc.slopeX(px, py), 1e-10);
        assertEquals(-4 * px * py + 1.5 * px * px * py * py, bc.slopeY(px, py), 1e-10);
        assertArrayEquals(new double[] {bl.value(px, py)}, bl.values(Mat.rowMajor(new double[] {px, py}, 1, 2)), 0);
        assertThrows(MathException.class, () -> bl.value(5, 0));
        assertThrows(IllegalArgumentException.class, () -> Interpolate.surface(Vec.of(x), Vec.of(y), Mat.rowMajor(zl, x.length, y.length), InterpolationKind.MONOTONE_CUBIC, Extrapolation.FLAT));
        assertThrows(MathException.class, () -> Interpolate.surface(Vec.of(x), Vec.of(y), Mat.rowMajor(zl, y.length, x.length), InterpolationKind.LINEAR, Extrapolation.FLAT));
    }
}
