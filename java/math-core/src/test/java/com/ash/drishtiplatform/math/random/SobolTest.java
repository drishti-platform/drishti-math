/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.random;

import static org.junit.jupiter.api.Assertions.*;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/** Sobol points against SciPy's unscrambled sequence (the same Joe-Kuo numbers), and the properties of the sequence. */
class SobolTest {
    private static final double HALF = 0x1.0p-33;

    private static List<double[]> rows(int dim, boolean tail) throws Exception {
        List<double[]> out = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new InputStreamReader(SobolTest.class.getResourceAsStream("/tables/sobol.jsonl"), StandardCharsets.UTF_8))) {
            for (String s = r.readLine(); s != null; s = r.readLine()) {
                if (!s.startsWith("{\"dim\":" + dim + ",")) {
                    continue;
                }
                String u = s.substring(s.indexOf("\"u\":[") + 5, s.length() - 2);
                String[] f = u.split(",");
                double[] v = new double[f.length];
                for (int i = 0; i < f.length; i++) {
                    v[i] = Double.parseDouble(f[i]);
                }
                out.add(v);
            }
        }
        return out;
    }

    @Test
    void firstDimensionsEqualSciPy() throws Exception {
        List<double[]> want = rows(8, false);
        assertEquals(40, want.size());
        Sobol s = new Sobol(8);
        double[] p = new double[8];
        for (int n = 0; n < 40; n++) {
            s.next(p);
            for (int j = 0; j < 8; j++) {
                assertEquals(want.get(n)[j] + HALF, p[j], 0, "point " + n + " dimension " + j);
            }
        }
    }

    @Test
    void theHighestDimensionsEqualSciPy() throws Exception {
        List<double[]> want = rows(1023, true);
        Sobol s = new Sobol(1023);
        double[] p = new double[1023];
        for (int n = 0; n < 40; n++) {
            s.next(p);
            double[] w = want.get(n);
            int off = w.length == 1023 ? 0 : 1023 - w.length;
            for (int j = off; j < 1023; j++) {
                assertEquals(w[j - off] + HALF, p[j], 0, "point " + n + " dimension " + j);
            }
        }
        assertEquals(1023, Sobol.maxDimension());
    }

    @Test
    void seekGivesTheSamePointsAsTheSequence() {
        Sobol seq = new Sobol(12);
        double[][] all = new double[300][12];
        for (double[] p : all) {
            seq.next(p);
        }
        Sobol jump = new Sobol(12);
        double[] p = new double[12];
        for (int n : new int[] {0, 1, 2, 3, 7, 8, 100, 255, 256, 299}) {
            jump.seek(n);
            jump.next(p);
            assertArrayEquals(all[n], p, 0, "index " + n);
            assertEquals(n + 1, jump.index());
        }
    }

    @Test
    void theFirstPointsOfADyadicBlockAreStratified() {
        // the first 2^k points of every coordinate hit each of the 2^k intervals of length 2^-k exactly once
        Sobol s = new Sobol(20);
        int n = 1024;
        boolean[][] hit = new boolean[20][n];
        double[] p = new double[20];
        for (int i = 0; i < n; i++) {
            s.next(p);
            for (int j = 0; j < 20; j++) {
                int cell = (int) (p[j] * n);
                assertFalse(hit[j][cell], "dimension " + j + " cell " + cell);
                hit[j][cell] = true;
            }
        }
    }

    @Test
    void quasiRandomIntegrationBeatsPseudoRandomOnASmoothIntegrand() {
        // integral over the unit cube of the product of (pi/2) sin(pi x_j) in 6 dimensions is 1
        int dim = 6;
        int n = 1 << 14;
        Sobol s = new Sobol(dim);
        double[] p = new double[dim];
        double sum = 0;
        for (int i = 0; i < n; i++) {
            s.next(p);
            double f = 1;
            for (double v : p) {
                f *= Math.PI / 2 * Math.sin(Math.PI * v);
            }
            sum += f;
        }
        double qmcError = Math.abs(sum / n - 1);
        // the variance of the integrand is (pi^2 / 8)^6 - 1 = 2.5, so a pseudo-random estimate has a standard error of 1.6 / sqrt(n) = 0.0123
        double mcStandardError = Math.sqrt(Math.pow(Math.PI * Math.PI / 8, 6) - 1) / Math.sqrt(n);
        assertTrue(qmcError < 0.5 * mcStandardError, "QMC error " + qmcError + " against a Monte Carlo standard error of " + mcStandardError);
    }

    @Test
    void aRandomDigitalShiftKeepsEachPointUniformAndDifferentShiftsDiffer() {
        Sobol a = new Sobol(4, new Philox4x32(1));
        Sobol b = new Sobol(4, new Philox4x32(2));
        double[] pa = new double[4];
        double[] pb = new double[4];
        double sum = 0;
        int n = 4096;
        for (int i = 0; i < n; i++) {
            a.next(pa);
            b.next(pb);
            assertNotEquals(pa[0], pb[0]);
            for (double v : pa) {
                assertTrue(v > 0 && v < 1);
                sum += v;
            }
        }
        assertEquals(0.5, sum / (4.0 * n), 1e-3);
    }

    @Test
    void refusalsAreInWords() {
        assertTrue(assertThrows(com.ash.drishtiplatform.math.core.MathException.class, () -> new Sobol(2000)).getMessage().contains("1023"));
        assertThrows(com.ash.drishtiplatform.math.core.MathException.class, () -> new Sobol(0));
        assertThrows(com.ash.drishtiplatform.math.core.MathException.class, () -> new Sobol(3).next(new double[2]));
    }
}
