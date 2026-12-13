/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import java.util.Arrays;
import java.util.SplittableRandom;
import org.apache.commons.math3.linear.Array2DRowRealMatrix;
import org.apache.commons.math3.stat.correlation.Covariance;
import org.apache.commons.math3.stat.correlation.PearsonsCorrelation;
import org.junit.jupiter.api.Test;

class CovarianceTest {
    static double[][] rows(int n, int p, long seed) {
        SplittableRandom r = new SplittableRandom(seed);
        double[][] d = new double[n][p];
        for (int i = 0; i < n; i++) {
            double common = r.nextDouble() - 0.5;
            for (int j = 0; j < p; j++) {
                d[i][j] = 100 * j + common * (j + 1) + r.nextDouble() * (1 + j % 3);
            }
        }
        return d;
    }

    @Test
    void pairMatchesCommonsMath() {
        double[][] d = rows(1000, 2, 5);
        double[] x = new double[1000];
        double[] y = new double[1000];
        for (int i = 0; i < 1000; i++) {
            x[i] = d[i][0];
            y[i] = d[i][1];
        }
        assertEquals(new Covariance().covariance(x, y, true), com.ash.drishtiplatform.math.stats.descriptive.Covariance.covariance(Vec.of(x), Vec.of(y), 1), 1e-12);
        assertEquals(new Covariance().covariance(x, y, false), com.ash.drishtiplatform.math.stats.descriptive.Covariance.covariance(Vec.of(x), Vec.of(y), 0), 1e-12);
        assertEquals(new PearsonsCorrelation().correlation(x, y), com.ash.drishtiplatform.math.stats.descriptive.Covariance.correlation(Vec.of(x), Vec.of(y)), 1e-12);
        assertTrue(Double.isNaN(com.ash.drishtiplatform.math.stats.descriptive.Covariance.correlation(Vec.of(1, 1, 1), Vec.of(1, 2, 3))));
        assertTrue(Double.isNaN(com.ash.drishtiplatform.math.stats.descriptive.Covariance.covariance(Vec.of(1), Vec.of(2), 1)));
        assertEquals(1.0, com.ash.drishtiplatform.math.stats.descriptive.Covariance.correlation(Vec.of(1, 2, 3), Vec.of(2, 4, 6)), 1e-15);
        assertEquals(-1.0, com.ash.drishtiplatform.math.stats.descriptive.Covariance.correlation(Vec.of(1, 2, 3), Vec.of(6, 4, 2)), 1e-15);
    }

    @Test
    void matricesMatchCommonsMath() {
        for (int n : new int[] {2, 127, 129, 1001}) {
            int p = 6;
            double[][] d = rows(n, p, n);
            Mat data = Mat.ofRows(d);
            Mat cov = com.ash.drishtiplatform.math.stats.descriptive.Covariance.covarianceMatrix(data, 1);
            Mat cor = com.ash.drishtiplatform.math.stats.descriptive.Covariance.correlationMatrix(data);
            double[][] refCov = new Covariance(new Array2DRowRealMatrix(d), true).getCovarianceMatrix().getData();
            double[][] refCor = n > 2 ? new PearsonsCorrelation(new Array2DRowRealMatrix(d)).getCorrelationMatrix().getData() : null;
            for (int i = 0; i < p; i++) {
                for (int j = 0; j < p; j++) {
                    assertEquals(refCov[i][j], cov.get(i, j), 1e-10 * (1 + Math.abs(refCov[i][j])));
                    assertEquals(cov.get(i, j), cov.get(j, i), 0.0, "symmetric");
                    if (refCor != null) {
                        assertEquals(refCor[i][j], cor.get(i, j), 1e-12);
                    }
                }
            }
        }
    }

    @Test
    void spanChunksAndMergeGiveTheSameAnswer() {
        int n = 2500;
        int p = 5;
        double[][] d = rows(n, p, 77);
        double[] flat = new double[n * p];
        for (int i = 0; i < n; i++) {
            System.arraycopy(d[i], 0, flat, i * p, p);
        }
        CovarianceSummary whole = com.ash.drishtiplatform.math.stats.descriptive.Covariance.covarianceOfSpan(Span.ofArrays(flat), p);
        // chunks that end inside rows
        CovarianceSummary chunked = com.ash.drishtiplatform.math.stats.descriptive.Covariance.covarianceOfSpan(
                Span.ofArrays(Arrays.copyOfRange(flat, 0, 7), Arrays.copyOfRange(flat, 7, 5001), Arrays.copyOfRange(flat, 5001, flat.length)), p);
        assertArrayEquals(whole.comoment().toRowMajorArray(), chunked.comoment().toRowMajorArray());
        assertArrayEquals(whole.mean(), chunked.mean());
        // two halves merged
        CovarianceAccumulator a = new CovarianceAccumulator(p);
        CovarianceAccumulator b = new CovarianceAccumulator(p);
        a.add(Vec.of(Arrays.copyOfRange(flat, 0, 1000 * p)));
        b.add(Vec.of(Arrays.copyOfRange(flat, 1000 * p, flat.length)));
        a.merge(b);
        CovarianceSummary m = a.result();
        assertEquals(n, m.count());
        for (int i = 0; i < p; i++) {
            assertEquals(whole.mean()[i], m.mean()[i], 1e-11);
            for (int j = 0; j < p; j++) {
                assertEquals(whole.comoment().get(i, j), m.comoment().get(i, j), 1e-10 * (1 + Math.abs(whole.comoment().get(i, j))));
            }
        }
        assertEquals(1000, b.result().count() == 1500 ? 1000 : -1, "merge leaves the other alone");
    }

    @Test
    void incompleteRowAndMismatchesAreRefused() {
        CovarianceAccumulator a = new CovarianceAccumulator(3);
        a.add(Vec.of(1, 2, 3, 4));
        assertThrows(com.ash.drishtiplatform.math.core.MathException.class, a::result);
        assertThrows(IllegalArgumentException.class, () -> new CovarianceAccumulator(0));
        assertThrows(IllegalArgumentException.class, () -> new CovarianceAccumulator(2).merge(new CovarianceAccumulator(3)));
        assertThrows(IllegalArgumentException.class, () -> com.ash.drishtiplatform.math.stats.descriptive.Covariance.covariance(Vec.of(1, 2), Vec.of(1), 1));
    }

    @Test
    void aLargeMeanDoesNotCostDigits() {
        double[][] d = rows(3000, 3, 99);
        for (double[] r : d) {
            for (int j = 0; j < 3; j++) {
                r[j] += 1e9;
            }
        }
        Mat cov = com.ash.drishtiplatform.math.stats.descriptive.Covariance.covarianceMatrix(Mat.ofRows(d), 1);
        // the same data centred by hand in exact decimal steps (the shift of 1e9 is exact in doubles up to 2^-23)
        double[][] c = new double[3000][3];
        for (int i = 0; i < 3000; i++) {
            for (int j = 0; j < 3; j++) {
                c[i][j] = d[i][j] - 1e9;
            }
        }
        double[][] ref = new Covariance(new Array2DRowRealMatrix(c), true).getCovarianceMatrix().getData();
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                assertEquals(ref[i][j], cov.get(i, j), 1e-9 * (1 + Math.abs(ref[i][j])));
            }
        }
    }
}
