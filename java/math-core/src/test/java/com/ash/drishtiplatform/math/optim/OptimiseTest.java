/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.testsupport.Tables;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** Root finding, minimisation, least squares and programs: closed forms, classic test functions and scipy tables (tools/math_tables.py s8). */
class OptimiseTest {
    private static List<Map<String, Object>> rows(String k) {
        return Tables.read("s8.jsonl").stream().filter(r -> k.equals(r.get("k"))).toList();
    }

    private static double rosenbrock(double[] x) {
        double s = 0;
        for (int i = 0; i + 1 < x.length; i++) {
            s += 100 * Math.pow(x[i + 1] - x[i] * x[i], 2) + Math.pow(1 - x[i], 2);
        }
        return s;
    }

    private static void rosenbrockGradient(double[] x, double[] g) {
        java.util.Arrays.fill(g, 0);
        for (int i = 0; i + 1 < x.length; i++) {
            g[i] += -400 * x[i] * (x[i + 1] - x[i] * x[i]) - 2 * (1 - x[i]);
            g[i + 1] += 200 * (x[i + 1] - x[i] * x[i]);
        }
    }

    @Test
    void brentFindsRootsToTheTolerance() {
        RootResult r = Optimise.findRoot(x -> Math.cos(x) - x, 0, 1, 1e-14);
        assertTrue(r.converged());
        assertEquals(0.7390851332151607, r.root(), 1e-13);
        assertEquals(2.0945514815423265, Optimise.findRoot(x -> x * x * x - 2 * x - 5, 2, 3, 1e-14).root(), 1e-13);
        assertEquals(2.0945514815423265, Optimise.findRoot(x -> x * x * x - 2 * x - 5, 3, 2, 1e-14).root(), 1e-13, "reversed bracket");
        assertEquals(3.0, Optimise.findRoot(x -> x - 3, 3, 9, 1e-12).root(), 0, "root at the end");
        assertEquals(1.0, Optimise.findRoot(x -> Math.exp(x) - Math.E, -50, 50, 1e-13).root(), 1e-12, "a wide bracket");
        RootResult triple = Optimise.findRoot(x -> Math.pow(x - 1, 3), 0, 3, 1e-10);
        assertTrue(triple.converged() && Math.abs(triple.root() - 1) < 1e-3, "a triple root is only as sharp as the function values allow");
        assertThrows(MathException.class, () -> Optimise.findRoot(x -> x * x + 1, -1, 1, 1e-9));
        assertThrows(IllegalArgumentException.class, () -> Optimise.findRoot(x -> x, -1, 1, 0));
    }

    @Test
    void brentMinimiseFindsAMinimum() {
        MinResult m = Optimise.minimiseScalar(x -> (x - 2) * (x - 2) + 1, -10, 10, 1e-10);
        assertTrue(m.converged());
        assertEquals(2.0, m.x()[0], 1e-7);
        assertEquals(1.0, m.value(), 1e-14);
        assertEquals(1.5 * Math.PI, Optimise.minimiseScalar(Math::sin, 3, 6, 1e-12).x()[0], 1e-7);
        assertEquals(0.0, Optimise.minimiseScalar(Math::abs, -1, 3, 1e-10).x()[0], 1e-6, "a kink");
        assertTrue(Optimise.minimiseScalar(x -> (x - 2) * (x - 2), -10, 10, 1e-10).evaluations() < 60);
    }

    @Test
    void nelderMeadSolvesClassicProblems() {
        MinResult r = Optimise.nelderMead(OptimiseTest::rosenbrock, new double[] {-1.2, 1.0}, NelderMeadOptions.defaults());
        assertEquals(1.0, r.x()[0], 1e-4);
        assertEquals(1.0, r.x()[1], 2e-4);
        assertTrue(r.value() < 1e-8);
        MinResult s = Optimise.nelderMead(x -> {
            double t = 0;
            for (int i = 0; i < x.length; i++) {
                t += (i + 1) * (x[i] - i) * (x[i] - i);
            }
            return t;
        }, new double[5], NelderMeadOptions.defaults());
        for (int i = 0; i < 5; i++) {
            assertEquals(i, s.x()[i], 1e-4);
        }
        assertTrue(s.evaluations() > 0);
    }

    @Test
    void lbfgsSolvesRosenbrockWithAndWithoutAGradient() {
        for (int n : new int[] {2, 10, 40}) {
            double[] start = new double[n];
            for (int i = 0; i < n; i++) {
                start[i] = i % 2 == 0 ? -1.2 : 1.0;
            }
            MinResult r = Optimise.lbfgs(OptimiseTest::rosenbrock, OptimiseTest::rosenbrockGradient, start, LbfgsOptions.defaults());
            assertTrue(r.converged(), "n = " + n);
            for (double v : r.x()) {
                assertEquals(1.0, v, 1e-5);
            }
        }
        MinResult r = Optimise.lbfgs(OptimiseTest::rosenbrock, null, new double[] {-1.2, 1}, new LbfgsOptions(8, 1e-6, 500));
        assertEquals(1.0, r.x()[0], 1e-4);
        assertEquals(1.0, r.x()[1], 1e-4);
        // an ill-conditioned quadratic: condition number 1e6
        MinResult q = Optimise.lbfgs(x -> 0.5 * (1e6 * x[0] * x[0] + x[1] * x[1]), (x, g) -> {
            g[0] = 1e6 * x[0];
            g[1] = x[1];
        }, new double[] {1, 1}, LbfgsOptions.defaults());
        assertEquals(0, q.x()[0], 1e-8);
        assertEquals(0, q.x()[1], 1e-6);
        double[] g = Optimise.numericalGradient(OptimiseTest::rosenbrock, new double[] {-1.2, 1.0});
        double[] exact = new double[2];
        rosenbrockGradient(new double[] {-1.2, 1.0}, exact);
        assertArrayEquals(exact, g, 1e-6);
    }

    @Test
    void levenbergMarquardtMatchesScipyAndRecoversExactModels() {
        for (Map<String, Object> r : rows("lsq")) {
            double[] t = Tables.arr(r.get("t"));
            double[] y = Tables.arr(r.get("y"));
            boolean exp = "exp".equals(r.get("model"));
            Residuals res = (p, out) -> {
                for (int i = 0; i < t.length; i++) {
                    double f = exp ? p[0] * Math.exp(-p[1] * t[i]) + p[2] : p[0] * t[i] / (p[1] + t[i]);
                    out[i] = f - y[i];
                }
            };
            MinResult m = Optimise.levenbergMarquardt(res, t.length, Tables.arr(r.get("start")), LmOptions.defaults());
            assertTrue(m.converged());
            double[] want = Tables.arr(r.get("p"));
            for (int i = 0; i < want.length; i++) {
                assertEquals(want[i], m.x()[i], 1e-6 * Math.max(1, Math.abs(want[i])), r.get("model") + " parameter " + i);
            }
            assertEquals(Tables.num(r.get("cost")), m.value(), 1e-9);
        }
        double[] t = {0, 1, 2, 3, 4, 5};
        MinResult exact = Optimise.levenbergMarquardt((p, out) -> {
            for (int i = 0; i < t.length; i++) {
                out[i] = p[0] * Math.exp(p[1] * t[i]) - 2 * Math.exp(-0.3 * t[i]);
            }
        }, t.length, new double[] {1, 0}, LmOptions.defaults());
        assertEquals(2.0, exact.x()[0], 1e-7);
        assertEquals(-0.3, exact.x()[1], 1e-7);
        assertThrows(IllegalArgumentException.class, () -> Optimise.levenbergMarquardt((p, out) -> out[0] = p[0], 1, new double[] {1, 2}, LmOptions.defaults()));
    }

    @Test
    void linearProgramsMatchHighsAndTheClassicExample() {
        for (Map<String, Object> r : rows("lp")) {
            int n = (int) Tables.num(r.get("n"));
            int mu = (int) Tables.num(r.get("mu"));
            int me = (int) Tables.num(r.get("me"));
            double[] b = Tables.arr(r.get("b"));
            double[] a = Tables.arr(r.get("a"));
            Mat ae = me == 0 ? null : Mat.rowMajor(Tables.arr(r.get("ae")), me, n);
            Vec be = me == 0 ? null : Vec.of(Tables.arr(r.get("be")));
            ConstrainedResult res = Optimise.linearProgram(Vec.of(Tables.arr(r.get("c"))), Mat.rowMajor(a, mu, n), Vec.of(b), ae, be);
            assertEquals(Status.OPTIMAL, res.status());
            assertEquals(Tables.num(r.get("value")), res.value(), 1e-8 * Math.max(1, Math.abs(Tables.num(r.get("value")))));
            for (int i = 0; i < mu; i++) {
                double s = 0;
                for (int j = 0; j < n; j++) {
                    s += a[i * n + j] * res.x()[j];
                }
                assertTrue(s <= b[i] + 1e-8, "row " + i);
            }
            for (double v : res.x()) {
                assertTrue(v >= -1e-12);
            }
        }
        // minimise -3x - 2y subject to x + y <= 4, x + 3y <= 6, x <= 3: the vertex (3, 1)
        ConstrainedResult c = Optimise.linearProgram(Vec.of(-3, -2), Mat.ofRows(new double[] {1, 1}, new double[] {1, 3}, new double[] {1, 0}), Vec.of(4, 6, 3), null, null);
        assertEquals(Status.OPTIMAL, c.status());
        assertArrayEquals(new double[] {3, 1}, c.x(), 1e-12);
        assertEquals(-11, c.value(), 1e-12);
    }

    @Test
    void linearProgramStatusesAndEqualityRows() {
        // x + y <= 1 and x + y >= 3 (as -x - y <= -3): infeasible
        assertEquals(Status.INFEASIBLE, Optimise.linearProgram(Vec.of(1, 1), Mat.ofRows(new double[] {1, 1}, new double[] {-1, -1}), Vec.of(1, -3), null, null).status());
        // minimise -x with only y <= 1: unbounded
        assertEquals(Status.UNBOUNDED, Optimise.linearProgram(Vec.of(-1, 0), Mat.ofRows(new double[] {0, 1}), Vec.of(1), null, null).status());
        // equality with a negative right side and a redundant duplicate row: minimise x + 2y with -x - y = -4 (twice)
        ConstrainedResult e = Optimise.linearProgram(Vec.of(1, 2), null, null, Mat.ofRows(new double[] {-1, -1}, new double[] {-2, -2}), Vec.of(-4, -8));
        assertEquals(Status.OPTIMAL, e.status());
        assertArrayEquals(new double[] {4, 0}, e.x(), 1e-12);
        assertThrows(MathException.class, () -> Optimise.linearProgram(Vec.of(1, 1), Mat.ofRows(new double[] {1, 1, 1}), Vec.of(1), null, null));
        assertThrows(IllegalArgumentException.class, () -> Optimise.linearProgram(Vec.of(1, 1), Mat.ofRows(new double[] {1, 1}), null, null, null));
    }

    @Test
    void quadraticProgramsMatchSlsqpAndByHandCases() {
        for (Map<String, Object> r : rows("qp")) {
            int n = (int) Tables.num(r.get("n"));
            double[] mu = Tables.arr(r.get("mu"));
            double[] negMu = new double[n];
            double[] ones = new double[n];
            double[] bound = new double[n * n];
            for (int i = 0; i < n; i++) {
                negMu[i] = -mu[i];
                ones[i] = 1;
                bound[i * n + i] = -1;
            }
            double[] gRows = new double[(n + 1) * n];
            System.arraycopy(negMu, 0, gRows, 0, n);
            System.arraycopy(bound, 0, gRows, n, n * n);
            double[] hv = new double[n + 1];
            hv[0] = -Tables.num(r.get("target"));
            ConstrainedResult res = Optimise.quadraticProgram(Mat.rowMajor(Tables.arr(r.get("h")), n, n), Vec.of(new double[n]), Mat.rowMajor(ones, 1, n), Vec.of(1),
                    Mat.rowMajor(gRows, n + 1, n), Vec.of(hv));
            assertEquals(Status.OPTIMAL, res.status());
            assertEquals(Tables.num(r.get("value")), res.value(), 1e-9, "n = " + n);
            double[] w = Tables.arr(r.get("w"));
            for (int i = 0; i < n; i++) {
                assertEquals(w[i], res.x()[i], 1e-5, "weight " + i);
            }
        }
        // minimise x^2 + y^2 on x + y = 1
        ConstrainedResult e = Optimise.quadraticProgram(Mat.ofRows(new double[] {2, 0}, new double[] {0, 2}), Vec.of(0, 0), Mat.ofRows(new double[] {1, 1}), Vec.of(1), null, null);
        assertArrayEquals(new double[] {0.5, 0.5}, e.x(), 1e-12);
        assertEquals(0.5, e.value(), 1e-12);
        // Nocedal and Wright 16.4: minimise (x - 1)^2 + (y - 2.5)^2 under five inequalities; the minimum is (1.4, 1.7)
        ConstrainedResult nw = Optimise.quadraticProgram(Mat.ofRows(new double[] {2, 0}, new double[] {0, 2}), Vec.of(-2, -5), null, null,
                Mat.ofRows(new double[] {-1, 2}, new double[] {1, 2}, new double[] {1, -2}, new double[] {-1, 0}, new double[] {0, -1}), Vec.of(2, 6, 2, 0, 0));
        assertArrayEquals(new double[] {1.4, 1.7}, nw.x(), 1e-10);
        assertEquals(-6.45, nw.value(), 1e-10);
        // unconstrained
        assertArrayEquals(new double[] {1, 2.5}, Optimise.quadraticProgram(Mat.ofRows(new double[] {2, 0}, new double[] {0, 2}), Vec.of(-2, -5), null, null, null, null).x(), 1e-12);
        // an infeasible set, and a singular H with nothing to pin the free direction
        assertEquals(Status.INFEASIBLE, Optimise.quadraticProgram(Mat.ofRows(new double[] {2}), Vec.of(0), null, null, Mat.ofRows(new double[] {1}, new double[] {-1}), Vec.of(-1, -1)).status());
        assertThrows(MathException.class, () -> Optimise.quadraticProgram(Mat.ofRows(new double[] {0}), Vec.of(1), null, null, null, null));
    }
}
