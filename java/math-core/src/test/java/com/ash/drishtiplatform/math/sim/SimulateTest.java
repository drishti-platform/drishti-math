/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.sim;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.random.Philox4x32;
import com.ash.drishtiplatform.math.random.Sobol;
import java.util.Arrays;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Simulation: exact covariance of the Brownian constructions, closed-form moments of the transitions, factor and bootstrap draws. */
class SimulateTest {
    private static Mat identity(int m) {
        double[] e = new double[m * m];
        for (int i = 0; i < m; i++) {
            e[i * m + i] = 1;
        }
        return Mat.rowMajor(e, m, m);
    }

    @Test
    void bothBrownianOrdersHaveTheCovarianceMinOfTheTimesExactly() {
        for (int m : new int[] {1, 2, 3, 7, 16, 33}) {
            double[] t = new double[m];
            double at = 0;
            for (int i = 0; i < m; i++) {
                at += 0.1 + 0.05 * ((i * 7) % 5);
                t[i] = at;
            }
            for (PathOrder order : PathOrder.values()) {
                Mat w = Simulate.brownianPaths(identity(m), Vec.of(t), order); // the paths driven by each unit vector
                for (int i = 0; i < m; i++) {
                    for (int j = 0; j < m; j++) {
                        double cov = 0;
                        for (int k = 0; k < m; k++) {
                            cov += w.get(k, i) * w.get(k, j);
                        }
                        assertEquals(Math.min(t[i], t[j]), cov, 1e-14, order + " m=" + m + " (" + i + "," + j + ")");
                    }
                }
            }
        }
    }

    @Test
    void theBridgeUsesTheFirstNormalForTheEndpoint() {
        Mat z = Mat.rowMajor(new double[] {1, 0, 0, 0}, 1, 4);
        Mat w = Simulate.brownianPaths(z, Vec.of(1, 2, 3, 4), PathOrder.BRIDGE);
        assertEquals(2.0, w.get(0, 3), 1e-15);
        assertEquals(1.0, w.get(0, 1), 1e-15, "the mean of the bridge is the straight line");
        assertEquals(0.5, w.get(0, 0), 1e-15);
        assertThrows(MathException.class, () -> Simulate.brownianPaths(z, Vec.of(1, 2, 2, 4), PathOrder.BRIDGE));
        assertThrows(MathException.class, () -> Simulate.brownianPaths(z, Vec.of(1, 2, 3), PathOrder.SEQUENTIAL));
    }

    @Test
    void geometricBrownianMotionIsExactAtTheMeanAndThePaths() {
        Vec times = Vec.of(0.25, 0.5, 1.0, 2.0);
        Mat zero = Mat.rowMajor(new double[4], 1, 4);
        Mat s = Simulate.geometricBrownianPaths(zero, times, 100, 0.05, 0.2, PathOrder.SEQUENTIAL);
        for (int i = 0; i < 4; i++) {
            assertEquals(100 * Math.exp((0.05 - 0.02) * times.get(i)), s.get(0, i), 1e-12);
        }
        int n = 40000;
        Mat normals = Simulate.standardNormals(new Philox4x32(5, 1), n, 4);
        for (PathOrder order : PathOrder.values()) {
            Mat p = Simulate.geometricBrownianPaths(normals, times, 100, 0.05, 0.2, order);
            double mean = 0;
            double logVar = 0;
            for (int r = 0; r < n; r++) {
                mean += p.get(r, 3);
                double l = Math.log(p.get(r, 3) / 100) - (0.05 - 0.02) * 2.0;
                logVar += l * l;
            }
            mean /= n;
            logVar /= n;
            double se = 100 * Math.exp(0.1) * Math.sqrt(Math.exp(0.04 * 2) - 1) / Math.sqrt(n);
            assertEquals(100 * Math.exp(0.1), mean, 4 * se, order + " mean");
            assertEquals(0.04 * 2, logVar, 0.04 * 2 * 0.03, order + " variance of the log");
        }
        assertThrows(IllegalArgumentException.class, () -> Simulate.geometricBrownianPaths(zero, times, -1, 0, 0.2, PathOrder.SEQUENTIAL));
    }

    @Test
    void meanRevertingTransitionHasTheClosedFormMeanAndVariance() {
        Vec times = Vec.of(0.5, 1.0, 3.0);
        Vec level = Vec.of(0.04, 0.05, 0.03);
        Mat zero = Mat.rowMajor(new double[3], 1, 3);
        Mat m = Simulate.meanRevertingPaths(zero, times, 0.02, 0.8, level, 0.01);
        double x = 0.02;
        double[] dt = {0.5, 0.5, 2.0};
        for (int i = 0; i < 3; i++) {
            x = level.get(i) + (x - level.get(i)) * Math.exp(-0.8 * dt[i]);
            assertEquals(x, m.get(0, i), 1e-15);
        }
        // one step from a known point: variance sigma^2 (1 - e^{-2 a dt}) / (2 a), by sampling
        int n = 60000;
        Mat z = Simulate.standardNormals(new Philox4x32(9, 2), n, 1);
        Mat one = Simulate.meanRevertingPaths(z, Vec.of(2.0), 0.0, 0.8, Vec.of(0.0), 0.3);
        double ss = 0;
        for (int r = 0; r < n; r++) {
            ss += one.get(r, 0) * one.get(r, 0);
        }
        assertEquals(0.09 * (1 - Math.exp(-3.2)) / 1.6, ss / n, 0.09 * 0.03);
        // speed zero: Brownian motion with drift
        Mat bm = Simulate.meanRevertingPaths(Mat.rowMajor(new double[] {0, 0}, 1, 2), Vec.of(1, 3), 1.0, 0.0, Vec.of(0.5, 0.5), 0.2);
        assertEquals(1.5, bm.get(0, 0), 1e-15);
        assertEquals(2.5, bm.get(0, 1), 1e-15);
        assertThrows(MathException.class, () -> Simulate.meanRevertingPaths(zero, times, 0, 1, Vec.of(1, 2), 0.1));
    }

    @Test
    void pcaLoadingsReproduceTheCovarianceAndServeRankDeficientMatrices() {
        Mat c = Mat.ofRows(new double[] {4, 2, 0.6}, new double[] {2, 3, 0.5}, new double[] {0.6, 0.5, 1});
        Mat a = Simulate.pcaLoadings(c, 3);
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                double s = 0;
                for (int k = 0; k < 3; k++) {
                    s += a.get(i, k) * a.get(j, k);
                }
                assertEquals(c.get(i, j), s, 1e-13);
            }
        }
        // rank two in four dimensions: x2 = x0 + x1, x3 = x0 - x1
        Mat r = Mat.ofRows(new double[] {1, 0, 1, 1}, new double[] {0, 1, 1, -1}, new double[] {1, 1, 2, 0}, new double[] {1, -1, 0, 2});
        Mat ar = Simulate.pcaLoadings(r, 2);
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                assertEquals(r.get(i, j), ar.get(i, 0) * ar.get(j, 0) + ar.get(i, 1) * ar.get(j, 1), 1e-13);
            }
        }
        Mat draws = Simulate.factorDraws(Simulate.standardNormals(new Philox4x32(3, 3), 200, 2), Vec.of(1, 2, 3, 4), ar);
        for (int i = 0; i < 200; i++) {
            assertEquals(draws.get(i, 0) + draws.get(i, 1), draws.get(i, 2), 1e-12, "x2 = x0 + x1, and the means 1 + 2 = 3 agree");
        }
        assertThrows(IllegalArgumentException.class, () -> Simulate.pcaLoadings(c, 4));
        assertThrows(MathException.class, () -> Simulate.factorDraws(Mat.rowMajor(new double[3], 1, 3), Vec.of(1, 2, 3, 4), ar));
    }

    @Test
    void bootstrapDrawsWithReplacementAndInBlocks() {
        int[] idx = Simulate.resampleIndices(new Philox4x32(1, 1), 10, 100000, 1);
        int[] counts = new int[10];
        for (int v : idx) {
            counts[v]++;
        }
        for (int c : counts) {
            assertEquals(10000, c, 400);
        }
        assertArrayEquals(idx, Simulate.resampleIndices(new Philox4x32(1, 1), 10, 100000, 1), "the same stream gives the same sample");
        int[] blocks = Simulate.resampleIndices(new Philox4x32(2, 1), 7, 23, 5);
        for (int b = 0; b < 4; b++) {
            for (int k = 1; k < 5; k++) {
                assertEquals((blocks[b * 5] + k) % 7, blocks[b * 5 + k], "block " + b);
            }
        }
        assertEquals(23, blocks.length);
        double[] data = {10, 20, 30};
        double[] sample = Simulate.resample(Vec.of(data), new Philox4x32(4, 4), 50, 1);
        assertTrue(Arrays.stream(sample).allMatch(v -> v == 10 || v == 20 || v == 30));
        assertThrows(IllegalArgumentException.class, () -> Simulate.resampleIndices(new Philox4x32(1), 0, 5, 1));
    }

    @Test
    void sobolPointsThroughTheBridgeGiveTheSecondMoment() {
        // the second moment of the average of W at four times is the sum of min(t_i, t_j) over 16, a smooth integrand for Sobol points
        Vec t = Vec.of(0.25, 0.5, 0.75, 1.0);
        int n = 1024;
        Sobol sobol = new Sobol(4, new Philox4x32(8)); // a random digital shift: the unshifted first point is the corner of the cube
        double[] u = new double[4];
        double[] z = new double[n * 4];
        for (int r = 0; r < n; r++) {
            sobol.next(u);
            for (int j = 0; j < 4; j++) {
                z[r * 4 + j] = com.ash.drishtiplatform.math.special.Special.normalQuantile(Math.min(Math.max(u[j], 1e-12), 1 - 1e-12));
            }
        }
        Mat w = Simulate.brownianPaths(Mat.rowMajor(z, n, 4), t, PathOrder.BRIDGE);
        double qmc = 0;
        for (int r = 0; r < n; r++) {
            double avg = (w.get(r, 0) + w.get(r, 1) + w.get(r, 2) + w.get(r, 3)) / 4;
            qmc += avg * avg;
        }
        qmc /= n;
        double exact = (2.5 + 2 * 2.5) / 16.0; // the sum of min(t_i, t_j) over all pairs, over 16
        assertEquals(exact, qmc, 0.02 * exact, "bridge with 1024 shifted Sobol points");
    }
}
