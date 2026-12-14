/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.testsupport.Tables;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class QuadraticFormsTest {
    private static final List<Map<String, Object>> ROWS = Tables.read("s7.jsonl");

    private static void near(double expected, double actual, double rel, String what) {
        assertEquals(expected, actual, rel * Math.max(1, Math.abs(expected)), what + ": " + expected + " vs " + actual);
    }

    @Test
    void aggregateAndContributionsAgainstNumpy() {
        int checked = 0;
        for (Map<String, Object> r : ROWS) {
            if (!r.get("k").equals("agg")) {
                continue;
            }
            int m = (int) Tables.num(r.get("m"));
            Mat rho = Mat.rowMajor(Tables.arr(r.get("r")), m, m);
            Vec w = Vec.of(Tables.arr(r.get("w")));
            double k = QuadraticForms.root(w, rho);
            near(Tables.num(r.get("K")), k, 1e-13, "aggregate m=" + m);
            double[] parts = QuadraticForms.eulerShares(w, rho);
            double[] ref = Tables.arr(r.get("parts"));
            double sum = 0;
            for (int i = 0; i < m; i++) {
                near(ref[i], parts[i], 1e-12, "part " + i);
                sum += parts[i];
            }
            near(k, sum, 1e-13, "parts add up");
            checked++;
        }
        assertEquals(4, checked);
    }

    @Test
    void byHand() {
        // two inputs 3 and 4, correlation 0: 5; correlation 1: 7; correlation -1: 1
        for (double[] c : new double[][] {{0, 5}, {1, 7}, {-1, 1}}) {
            Mat rho = Mat.ofRows(new double[] {1, c[0]}, new double[] {c[0], 1});
            assertEquals(c[1], QuadraticForms.root(Vec.of(3, 4), rho), 1e-14);
        }
        assertEquals(0.0, QuadraticForms.root(Vec.of(0, 0), Mat.ofRows(new double[] {1, 0}, new double[] {0, 1})));
        assertArrayEquals(new double[] {0, 0}, QuadraticForms.eulerShares(Vec.of(0, 0), Mat.ofRows(new double[] {1, 0}, new double[] {0, 1})));
        assertEquals(2.5, QuadraticForms.root(Vec.of(-2.5), Mat.ofRows(new double[] {1})), 0);
    }

    @Test
    void bucketedAgainstNumpy() {
        int checked = 0;
        for (Map<String, Object> r : ROWS) {
            if (!r.get("k").equals("bucket")) {
                continue;
            }
            double[] sizes = Tables.arr(r.get("sizes"));
            double[] w = Tables.arr(r.get("w"));
            double[] rr = Tables.arr(r.get("r"));
            Vec[] in = new Vec[sizes.length];
            Mat[] within = new Mat[sizes.length];
            int wo = 0;
            int ro = 0;
            for (int b = 0; b < sizes.length; b++) {
                int m = (int) sizes[b];
                in[b] = Vec.of(w, wo, m, 1);
                within[b] = Mat.rowMajor(java.util.Arrays.copyOfRange(rr, ro, ro + m * m), m, m);
                wo += m;
                ro += m * m;
            }
            Mat across = Mat.rowMajor(Tables.arr(r.get("g")), 3, 3);
            boolean clamp = Tables.num(r.get("clamp")) == 1;
            BucketedRoot res = QuadraticForms.bucketedRoot(in, within, across, clamp);
            near(Tables.num(r.get("total")), res.total(), 1e-13, "total clamp=" + clamp);
            double[] k = Tables.arr(r.get("K"));
            double[] s = Tables.arr(r.get("S"));
            for (int b = 0; b < 3; b++) {
                near(k[b], res.bucket()[b], 1e-13, "bucket " + b);
                near(s[b], res.bucketSum()[b], 1e-13, "sum " + b);
            }
            checked++;
        }
        assertEquals(2, checked);
    }

    @Test
    void oneBucketIsItsOwnAggregate() {
        Mat rho = Mat.ofRows(new double[] {1, 0.3}, new double[] {0.3, 1});
        Vec w = Vec.of(5, -2);
        BucketedRoot b = QuadraticForms.bucketedRoot(new Vec[] {w}, new Mat[] {rho}, Mat.ofRows(new double[] {1}), true);
        assertEquals(QuadraticForms.root(w, rho), b.total(), 0);
    }

    @Test
    void diversification() {
        assertEquals(1 - 5.0 / 7, QuadraticForms.rootReduction(Vec.of(3, 4), 5), 1e-15);
        assertEquals(0.0, QuadraticForms.rootReduction(Vec.of(3, 4), 7), 1e-15);
        assertThrows(MathException.class, () -> QuadraticForms.rootReduction(Vec.of(0, 0), 1));
        assertThrows(MathException.class, () -> QuadraticForms.rootReduction(Vec.of(-1, 2), 1));
    }

    @Test
    void refusals() {
        Mat notPsd = Mat.ofRows(new double[] {1, 2}, new double[] {2, 1});
        MathException e = assertThrows(MathException.class, () -> QuadraticForms.root(Vec.of(1, -1), notPsd));
        assertTrue(e.getMessage().contains("positive semi-definite"), e.getMessage());
        assertThrows(MathException.class, () -> QuadraticForms.root(Vec.of(1, 1), Mat.ofRows(new double[] {1, 0.2}, new double[] {0.9, 1})));
        assertThrows(MathException.class, () -> QuadraticForms.root(Vec.of(1, 1, 1), Mat.ofRows(new double[] {1, 0}, new double[] {0, 1})));
        assertThrows(MathException.class, () -> QuadraticForms.root(Vec.of(Double.NaN), Mat.ofRows(new double[] {1})));
        Mat id = Mat.ofRows(new double[] {1});
        Mat badAcross = Mat.ofRows(new double[] {1, -2}, new double[] {-2, 1}); // not a correlation matrix
        assertThrows(MathException.class, () -> QuadraticForms.bucketedRoot(new Vec[] {Vec.of(5), Vec.of(5)}, new Mat[] {id, id}, badAcross, false).total());
        assertThrows(MathException.class, () -> QuadraticForms.bucketedRoot(new Vec[] {Vec.of(1)}, new Mat[] {}, id, true));
    }
}
