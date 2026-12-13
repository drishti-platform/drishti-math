/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.distribution;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.testsupport.Tables;
import com.ash.drishtiplatform.math.random.Philox4x32;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Distributions against tables of tools/math_tables.py (mpmath, 40 digits), and the properties that tie the functions together. */
class DistributionsTest {
    private static Distribution make(String name, double[] p) {
        return switch (name) {
            case "normal" -> Distributions.normal(p[0], p[1]);
            case "studentT" -> Distributions.studentT(p[0]);
            case "chiSquared" -> Distributions.chiSquared(p[0]);
            case "gamma" -> Distributions.gamma(p[0], p[1]);
            case "beta" -> Distributions.beta(p[0], p[1]);
            case "fDist" -> Distributions.fDist(p[0], p[1]);
            case "lognormal" -> Distributions.lognormal(p[0], p[1]);
            case "exponential" -> Distributions.exponential(p[0]);
            case "weibull" -> Distributions.weibull(p[0], p[1]);
            case "gev" -> Distributions.gev(p[0], p[1], p[2]);
            case "gpd" -> Distributions.gpd(p[0], p[1], p[2]);
            case "binomial" -> Distributions.binomial((int) p[0], p[1]);
            case "poisson" -> Distributions.poisson(p[0]);
            default -> throw new IllegalArgumentException(name);
        };
    }

    @Test
    void cdfPdfAndQuantileMatchTheTables() {
        List<Map<String, Object>> rows = Tables.read("distributions.jsonl");
        assertTrue(rows.size() > 900);
        Map<String, Double> worst = new TreeMap<>();
        StringBuilder bad = new StringBuilder();
        for (Map<String, Object> r : rows) {
            String name = (String) r.get("d");
            double[] par = Tables.arr(r.get("p"));
            String f = (String) r.get("f");
            double x = Tables.num(r.get("x"));
            double want = Tables.num(r.get("v"));
            Distribution d = make(name, par);
            double got;
            double tol;
            switch (f) {
                case "cdf" -> {
                    got = d.cdf(x);
                    tol = 1e-12;
                }
                case "pdf" -> {
                    got = d.pdf(x);
                    tol = 1e-12;
                }
                default -> {
                    got = d.quantile(x);
                    tol = 1e-11;
                }
            }
            if (f.equals("quantile") && d.isDiscrete()) {
                assertEquals(want, got, 0, d.name() + " quantile " + x);
                continue;
            }
            if (Math.abs(want) < 1e-300) {
                continue;
            }
            double err = want == got ? 0 : Math.abs(got - want) / Math.max(Math.abs(want), f.equals("quantile") ? 1e-3 : 0);
            // quantiles of the heavy tails are relative to the value; values near zero get an absolute floor of 1e-3 times the tolerance
            worst.merge(name + "." + f, err, Math::max);
            if (!(err <= tol)) {
                bad.append(d.name()).append(' ').append(f).append('(').append(x).append(") got ").append(got).append(" want ").append(want).append(" rel ")
                        .append(err).append('\n');
            }
        }
        System.out.println("worst relative errors: " + worst);
        assertEquals("", bad.toString());
    }

    @Test
    void quantileInvertsCdfAndSurvivalIsTheComplement() {
        Distribution[] all = {Distributions.normal(1, 2), Distributions.studentT(2.5), Distributions.studentT(1), Distributions.studentT(2),
            Distributions.chiSquared(7), Distributions.fDist(4, 9), Distributions.gamma(0.3, 2), Distributions.gamma(250, 0.5), Distributions.beta(0.4, 3),
            Distributions.beta(40, 60), Distributions.lognormal(0, 0.5), Distributions.exponential(2), Distributions.weibull(1.7, 3),
            Distributions.gev(0, 1, 0.25), Distributions.gev(0, 1, -0.4), Distributions.gev(2, 3, 0), Distributions.gpd(0, 1, 0.3), Distributions.gpd(0, 2, -0.2)};
        double[] ps = {1e-8, 1e-4, 0.01, 0.2, 0.5, 0.8, 0.99, 0.9999, 1 - 1e-8};
        for (Distribution d : all) {
            for (double p : ps) {
                double x = d.quantile(p);
                double back = p <= 0.5 ? d.cdf(x) : 1 - d.survival(x);
                assertEquals(p, back, 1e-11 * Math.min(p, 1 - p) + 1e-15, d.name() + " p=" + p + " x=" + x);
                assertEquals(1.0, d.cdf(x) + d.survival(x), 1e-14, d.name());
            }
            assertTrue(d.quantile(0.1) < d.quantile(0.9), d.name());
            assertTrue(Double.isNaN(d.quantile(1.1)) && Double.isNaN(d.quantile(-0.1)), d.name());
        }
    }

    @Test
    void theDensityIntegratesToTheCdfAndTheMomentsMatch() {
        Distribution[] all = {Distributions.normal(1, 2), Distributions.studentT(5), Distributions.chiSquared(7), Distributions.fDist(6, 12), Distributions.gamma(3, 2),
            Distributions.beta(2, 5), Distributions.lognormal(0, 0.4), Distributions.exponential(2), Distributions.weibull(1.7, 3), Distributions.gev(0, 1, 0.1),
            Distributions.gpd(0, 1, 0.2)};
        for (Distribution d : all) {
            // midpoint rule over the central 99.98% in quantile space: integral of x pdf(x) dx = integral of quantile(p) dp
            int n = 200_000;
            double mean = 0;
            for (int i = 0; i < n; i++) {
                mean += d.quantile((i + 0.5) / n);
            }
            mean /= n;
            assertEquals(d.mean(), mean, 0.02 * Math.sqrt(d.variance()) + 1e-3, d.name() + " mean");
            double lo = d.quantile(0.2);
            double hi = d.quantile(0.7);
            int m = 4000;
            double h = (hi - lo) / m;
            double integral = 0;
            for (int i = 0; i < m; i++) {
                integral += d.pdf(lo + (i + 0.5) * h) * h;
            }
            assertEquals(d.cdf(hi) - d.cdf(lo), integral, 1e-7, d.name() + " integral");
        }
    }

    @Test
    void discreteDistributionsAreConsistent() {
        Distribution b = Distributions.binomial(40, 0.3);
        Distribution po = Distributions.poisson(6.5);
        for (Distribution d : new Distribution[] {b, po}) {
            assertTrue(d.isDiscrete());
            double cum = 0;
            for (int k = 0; k <= 40; k++) {
                cum += d.pdf(k);
                assertEquals(cum, d.cdf(k), 1e-13, d.name() + " k=" + k);
                assertEquals(d.cdf(k + 0.7), d.cdf(k), 0);
            }
            assertEquals(0, d.pdf(2.5), 0);
            assertEquals(0, d.pdf(-1), 0);
            assertEquals(1.0, d.cdf(30) + d.survival(30), 1e-14);
            for (double p : new double[] {0.001, 0.3, 0.5, 0.9, 0.999}) {
                double k = d.quantile(p);
                assertTrue(d.cdf(k) >= p && (k == 0 || d.cdf(k - 1) < p), d.name() + " p=" + p + " k=" + k);
            }
        }
        assertEquals(40, b.quantile(1), 0);
        assertEquals(Double.POSITIVE_INFINITY, po.quantile(1), 0);
        assertEquals(1, Distributions.binomial(5, 1).pdf(5), 0);
        assertEquals(1, Distributions.binomial(5, 0).cdf(0), 0);
    }

    @Test
    void drawsAreInverseTransformsOfTheStreamAndReproducible() {
        Distribution d = Distributions.gamma(3, 2);
        Philox4x32 a = new Philox4x32(99);
        Philox4x32 b = new Philox4x32(99);
        double[] xs = new double[8];
        d.sample(a, xs);
        for (int i = 0; i < 8; i++) {
            assertEquals(d.quantile(b.nextDouble()), xs[i], 0, "one uniform number per draw");
        }
        // the sample mean and variance of 200,000 draws sit within four standard errors
        Philox4x32 s = new Philox4x32(5);
        int n = 200_000;
        double sum = 0;
        double sq = 0;
        for (int i = 0; i < n; i++) {
            double v = d.sample(s);
            sum += v;
            sq += v * v;
        }
        double mean = sum / n;
        assertEquals(6.0, mean, 4 * Math.sqrt(12.0 / n));
        assertEquals(12.0, sq / n - mean * mean, 0.3);
    }

    @Test
    void parametersOutsideTheDomainAreRefusedInWords() {
        assertTrue(assertThrows(MathException.class, () -> Distributions.normal(0, 0)).getMessage().contains("sigma"));
        assertThrows(MathException.class, () -> Distributions.studentT(-1));
        assertThrows(MathException.class, () -> Distributions.binomial(-1, 0.5));
        assertThrows(MathException.class, () -> Distributions.binomial(5, 1.5));
        assertThrows(MathException.class, () -> Distributions.gev(Double.NaN, 1, 0));
        assertEquals(Double.NaN, Distributions.studentT(1).mean());
        assertEquals(Double.POSITIVE_INFINITY, Distributions.studentT(2).variance());
    }
}
