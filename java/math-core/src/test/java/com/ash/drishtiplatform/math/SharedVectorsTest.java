/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.optim.Scalar;
import com.ash.drishtiplatform.math.quadrature.IntegralResult;
import com.ash.drishtiplatform.math.quadrature.IntegrateOptions;
import com.ash.drishtiplatform.math.quadrature.Quadrature;
import com.ash.drishtiplatform.math.stats.descriptive.Histogram;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.series.Drawdown;
import com.ash.drishtiplatform.math.stats.series.ResampleMethod;
import com.ash.drishtiplatform.math.stats.series.Series;
import com.ash.drishtiplatform.math.testsupport.Vectors;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/**
 * The shared vectors of returns, cumulative figures, drawdown, resampling, histograms and integrals: exact references the browser maths is
 * tested against too, run here through the public functions.
 */
class SharedVectorsTest {
    @TestFactory
    Stream<DynamicTest> additions() {
        return tests("additions.json", 27);
    }

    @TestFactory
    Stream<DynamicTest> integrals() {
        return tests("integrate.json", 16);
    }

    @SuppressWarnings("unchecked")
    private static Stream<DynamicTest> tests(String file, int count) {
        Map<String, Object> doc = Vectors.read(file);
        Map<String, Object> tolerance = (Map<String, Object>) doc.get("tolerance");
        List<Map<String, Object>> cases = (List<Map<String, Object>>) doc.get("cases");
        assertEquals(count, cases.size(), file);
        return cases.stream().map(c -> DynamicTest.dynamicTest((String) c.get("name"), () -> {
            List<Object> args = (List<Object>) c.get("args");
            if (Boolean.TRUE.equals(c.get("throws"))) {
                assertThrows(RuntimeException.class, () -> call((String) c.get("fn"), args));
                return;
            }
            Map<String, Object> tol = (Map<String, Object>) c.getOrDefault("tol", tolerance);
            same(c.get("expect"), call((String) c.get("fn"), args), (Double) tol.get("rel"), (Double) tol.get("abs"), "value");
        }));
    }

    @SuppressWarnings("unchecked")
    private static Object call(String fn, List<Object> a) {
        return switch (fn) {
            case "relativeChanges" -> Series.relativeChanges(vec(a.get(0)));
            case "logChanges" -> Series.logChanges(vec(a.get(0)));
            case "cumulativeSum" -> Series.cumulativeSum(vec(a.get(0)));
            case "cumulativeReturns" -> Series.cumulativeReturns(vec(a.get(0)));
            case "drawdown" -> {
                Drawdown d = Series.drawdown(vec(a.get(0)), (Boolean) a.get(1));
                yield Map.of("drawdown", d.drawdown(), "maxDrawdown", d.maxDrawdown(), "peak", (double) d.peak(), "trough", (double) d.trough());
            }
            case "resample" -> Series.resample(vec(a.get(0)), vec(a.get(1)), vec(a.get(2)), ResampleMethod.valueOf((String) a.get(3)));
            case "histogram" -> {
                Histogram h = Moments.histogram(vec(a.get(0)), (int) number(a.get(1)), number(a.get(2)), number(a.get(3)));
                yield Map.of("edges", h.edges(), "counts", h.counts(), "outside", (double) h.outside());
            }
            case "simpson" -> Quadrature.simpson(objective(a.get(0)), number(a.get(1)), number(a.get(2)), (int) number(a.get(3)));
            case "integrate" -> {
                IntegrateOptions o = null;
                if (a.size() > 3) {
                    Map<String, Object> m = (Map<String, Object>) a.get(3);
                    o = new IntegrateOptions(number(m.get("tolerance")), number(m.get("relTolerance")), (int) number(m.get("maxIntervals")));
                }
                IntegralResult r = Quadrature.integrate(objective(a.get(0)), number(a.get(1)), number(a.get(2)), o);
                yield Map.of("value", r.value(), "converged", r.converged());
            }
            default -> throw new AssertionError("a vector for an unknown function: " + fn);
        };
    }

    /** The named integrands of the vectors. */
    private static Scalar objective(Object o) {
        String name = (String) ((Map<?, ?>) o).get("objective");
        return switch (name) {
            case "gauss" -> x -> Math.exp(-x * x);
            case "cubic" -> x -> x * x * x;
            case "invsqrt" -> x -> 1 / Math.sqrt(x);
            case "sine" -> Math::sin;
            case "exp" -> Math::exp;
            case "decay" -> x -> Math.exp(-x);
            case "lorentz" -> x -> 1 / (1 + x * x);
            default -> throw new AssertionError("an unknown integrand: " + name);
        };
    }

    private static double number(Object o) {
        return o instanceof String s ? Double.parseDouble(s) : (Double) o;
    }

    private static Vec vec(Object o) {
        return Vec.of(((List<?>) o).stream().mapToDouble(SharedVectorsTest::number).toArray());
    }

    private static void same(Object want, Object got, double rel, double abs, String what) {
        if (want instanceof Map<?, ?> m) {
            m.forEach((k, v) -> same(v, ((Map<?, ?>) got).get(k), rel, abs, what + "." + k));
        } else if (want instanceof List<?> l) {
            double[] g = (double[]) got;
            assertEquals(l.size(), g.length, what);
            for (int i = 0; i < g.length; i++) {
                same(l.get(i), g[i], rel, abs, what + "[" + i + "]");
            }
        } else if (want instanceof Boolean) {
            assertEquals(want, got, what);
        } else {
            double w = number(want);
            double g = (Double) got;
            if (Double.isFinite(w)) {
                assertEquals(w, g, Math.max(abs, rel * Math.abs(w)), what);
            } else {
                assertEquals(Double.toString(w), Double.toString(g), what);
            }
        }
    }
}
