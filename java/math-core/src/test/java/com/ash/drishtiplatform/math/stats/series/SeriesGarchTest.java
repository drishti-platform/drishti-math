/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.series;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.testsupport.Tables;
import com.ash.drishtiplatform.math.random.Philox4x32;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.distribution.Distribution;
import com.ash.drishtiplatform.math.stats.distribution.Distributions;
import java.util.Arrays;
import java.util.Map;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Time series functions and GARCH(1,1) against numpy and scipy tables (tools/math_tables.py s6), hand computations and simulations. */
class SeriesGarchTest {
    @Test
    void autocorrelationPartialAndAutoregressionMatchNumpy() {
        Map<String, Object> r = Tables.s6("series").get(0);
        Vec x = Vec.of(Tables.arr(r.get("x")));
        Tables.close(Tables.arr(r.get("acf")), Series.autocorrelation(x, 12), 1e-12, "acf");
        double[] pacf = Series.partialAutocorrelation(x, 12);
        double[] want = Tables.arr(r.get("pacf"));
        for (int k = 0; k <= 12; k++) {
            assertEquals(want[k], pacf[k], 1e-11, "pacf " + k);
        }
        ArFit ar = Series.autoregression(x, 3);
        Tables.close(Tables.arr(r.get("phi")), ar.phi(), 1e-10, "phi");
        assertEquals(Tables.num(r.get("s2")), ar.noiseVariance(), 1e-10 * Tables.num(r.get("s2")));
        assertEquals(Tables.num(r.get("mean")), ar.mean(), 1e-12);
        // generated with phi = (0.6, -0.25): within three standard errors (1 / sqrt 1200 = 0.029)
        assertEquals(0.6, ar.phi()[0], 0.1);
        assertEquals(-0.25, ar.phi()[1], 0.1);
        assertEquals(1.0, Series.autocorrelation(x, 3)[0], 0.0);
    }

    @Test
    void autoregressionForecastsTowardsTheMean() {
        ArFit ar = new ArFit(10.0, new double[] {0.5}, 1.0);
        double[] f = ar.forecast(Vec.of(1, 2, 14), 3);
        assertArrayEquals(new double[] {12.0, 11.0, 10.5}, f, 1e-12);
        assertThrows(IllegalArgumentException.class, () -> new ArFit(0, new double[] {0.1, 0.2}, 1).forecast(Vec.of(1), 1));
        assertThrows(MathException.class, () -> Series.autoregression(Vec.of(3, 3, 3, 3, 3), 1));
    }

    @Test
    void ewmaAndEwmaVarianceByHand() {
        assertArrayEquals(new double[] {1, 1.5, 2.25}, Series.ewma(Vec.of(1, 2, 3), 0.5), 1e-15);
        double[] h = Series.ewmaVariance(Vec.of(0.1, -0.2, 0.0), 0.9, 0.04);
        assertArrayEquals(new double[] {0.04, 0.9 * 0.04 + 0.1 * 0.01, 0.9 * (0.9 * 0.04 + 0.001) + 0.1 * 0.04, 0.9 * (0.9 * (0.9 * 0.04 + 0.001) + 0.004)}, h, 1e-15);
        double[] seeded = Series.ewmaVariance(Vec.of(0.1, -0.1), 0.94, Double.NaN);
        assertEquals(0.01, seeded[0], 1e-15);
        assertThrows(IllegalArgumentException.class, () -> Series.ewma(Vec.of(1), 0));
        assertThrows(IllegalArgumentException.class, () -> Series.ewmaVariance(Vec.of(1), 1.0, 1));
    }

    @Test
    void differencing() {
        assertArrayEquals(new double[] {2, 3, 4}, Series.difference(Vec.of(1, 3, 6, 10), 1, 1));
        assertArrayEquals(new double[] {1, 1}, Series.difference(Vec.of(1, 3, 6, 10), 1, 2));
        assertArrayEquals(new double[] {5, 7}, Series.difference(Vec.of(1, 3, 6, 10), 2, 1));
        assertArrayEquals(new double[] {1, 3, 6, 10}, Series.difference(Vec.of(1, 3, 6, 10), 1, 0));
        assertEquals(0, Series.difference(Vec.of(1, 2), 3, 1).length);
    }

    @Test
    void rollingWindowsMatchBruteForceEvenWithALargeOffset() {
        SplittableRandom rnd = new SplittableRandom(9);
        int n = 1000;
        int w = 17;
        double[] a = new double[n];
        for (int i = 0; i < n; i++) {
            a[i] = 1e9 + rnd.nextDouble() * 10;
        }
        double[] mean = Series.rollingMean(Vec.of(a), w);
        double[] var = Series.rollingVariance(Vec.of(a), w, 1);
        double[] max = Series.rollingMax(Vec.of(a), w);
        double[] min = Series.rollingMin(Vec.of(a), w);
        assertEquals(n - w + 1, mean.length);
        for (int i = 0; i < mean.length; i++) {
            double[] win = Arrays.copyOfRange(a, i, i + w);
            assertEquals(Moments.mean(Vec.of(win)), mean[i], 1e-6, "mean " + i);
            assertEquals(Moments.variance(Vec.of(win), 1), var[i], 1e-9 * Moments.variance(Vec.of(win), 1) + 1e-9, "variance " + i);
            assertEquals(Arrays.stream(win).max().getAsDouble(), max[i], 0);
            assertEquals(Arrays.stream(win).min().getAsDouble(), min[i], 0);
        }
        assertArrayEquals(new double[] {5}, Series.rollingMean(Vec.of(5), 1));
        assertThrows(IllegalArgumentException.class, () -> Series.rollingMean(Vec.of(1, 2), 3));
        assertThrows(IllegalArgumentException.class, () -> Series.rollingMean(Vec.of(1, Double.NaN, 3), 2));
        assertThrows(IllegalArgumentException.class, () -> Series.rollingVariance(Vec.of(1, 2, 3), 2, 2));
    }

    @Test
    void periodogramMatchesNumpyAndFindsTheSeason() {
        Map<String, Object> r = Tables.s6("period").get(0);
        Vec x = Vec.of(Tables.arr(r.get("x")));
        double[] want = Tables.arr(r.get("p"));
        double[] got = Series.periodogram(x);
        assertEquals(want.length, got.length);
        double top = Arrays.stream(want).max().getAsDouble();
        for (int k = 0; k < want.length; k++) {
            assertEquals(want[k], got[k], 1e-12 * top, "k " + k);
        }
        assertEquals(12.0, Series.dominantPeriod(x), 0);
        double sum = 0;
        for (int k = 1; k < got.length; k++) {
            sum += (k == x.length() / 2 && x.length() % 2 == 0) ? got[k] : 2 * got[k]; // the Nyquist value of an even length counts once
        }
        assertEquals(Moments.variance(x, 0), sum / x.length(), 1e-10); // Parseval
        assertTrue(Double.isNaN(Series.dominantPeriod(Vec.of(1, 2, 3))));
    }

    @Test
    void garchReachesTheLikelihoodOfScipy() {
        Map<String, Object> r = Tables.s6("garch").get(0);
        Vec x = Vec.of(Tables.arr(r.get("x")));
        GarchFit f = Garch.fit(x);
        assertTrue(f.converged());
        assertEquals(Tables.num(r.get("ll")), f.logLikelihood(), 1e-6);
        assertTrue(f.logLikelihood() >= Tables.num(r.get("ll")) - 1e-6, "no worse than scipy");
        assertEquals(Tables.num(r.get("alpha")), f.alpha(), 0.02);
        assertEquals(Tables.num(r.get("beta")), f.beta(), 0.03);
        assertTrue(f.persistence() < 1 && f.omega() > 0);
        double[] h = f.variances(x);
        assertEquals(x.length() + 1, h.length);
        assertEquals(f.omega() + f.alpha() * x.get(x.length() - 1) * x.get(x.length() - 1) + f.beta() * h[x.length() - 1], h[x.length()], 1e-18);
        double u = f.unconditionalVariance();
        assertEquals(h[x.length()], f.forecastVariance(x, 1), 0);
        assertEquals(u, f.forecastVariance(x, 100000), 1e-12);
    }

    @Test
    void garchRecoversTheGeneratingParameters() {
        int n = 40000;
        double omega = 2e-6;
        double alpha = 0.08;
        double beta = 0.90;
        Philox4x32 g = new Philox4x32(77);
        double[] r = new double[n];
        double h = omega / (1 - alpha - beta);
        Distribution normal = Distributions.normal(0, 1);
        for (int t = 0; t < n; t++) {
            r[t] = Math.sqrt(h) * normal.sample(g);
            h = omega + alpha * r[t] * r[t] + beta * h;
        }
        GarchFit f = Garch.fit(Vec.of(r));
        assertEquals(alpha, f.alpha(), 0.015);
        assertEquals(beta, f.beta(), 0.02);
        assertEquals(omega / (1 - alpha - beta), f.unconditionalVariance(), 0.15 * omega / (1 - alpha - beta));
        assertThrows(MathException.class, () -> Garch.fit(Vec.of(new double[100])));
        assertThrows(MathException.class, () -> Garch.fit(Vec.of(1, 2, 3)));
    }
}
