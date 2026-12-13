/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quant.backtest;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.stats.test.HypothesisTests;
import com.ash.drishtiplatform.math.testsupport.Tables;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class BacktestTest {
    @Test
    void zonesAgainstScipyBinomialForEveryExceptionCount() {
        int checked = 0;
        for (Map<String, Object> r : Tables.read("s7.jsonl")) {
            if (!r.get("k").equals("zone")) {
                continue;
            }
            int n = (int) Tables.num(r.get("n"));
            double c = Tables.num(r.get("c"));
            double[] zones = Tables.arr(r.get("zones"));
            for (int x = 0; x < zones.length && x <= n; x++) {
                assertEquals(Zone.values()[(int) zones[x]], Backtest.trafficLight(n, x, c), "n=" + n + " c=" + c + " x=" + x);
            }
            checked++;
        }
        assertEquals(4, checked);
    }

    @Test
    void thePublishedTableOf250DaysAt99Percent() {
        for (int x = 0; x <= 4; x++) {
            assertEquals(Zone.GREEN, Backtest.trafficLight(250, x, 0.99), "x=" + x);
        }
        for (int x = 5; x <= 9; x++) {
            assertEquals(Zone.YELLOW, Backtest.trafficLight(250, x, 0.99), "x=" + x);
        }
        for (int x = 10; x <= 15; x++) {
            assertEquals(Zone.RED, Backtest.trafficLight(250, x, 0.99), "x=" + x);
        }
    }

    @Test
    void exceptionsAreStrict() {
        double[] hits = Backtest.exceptions(Vec.of(-10, -5, 3, -5.1, 0), Vec.of(5, 5, 5, 5, 5));
        assertArrayEquals(new double[] {1, 0, 0, 1, 0}, hits);
        assertThrows(MathException.class, () -> Backtest.exceptions(Vec.of(1, 2), Vec.of(1)));
        assertThrows(MathException.class, () -> Backtest.exceptions(Vec.of(Double.NaN), Vec.of(1)));
    }

    @Test
    void fullBacktest() {
        int n = 250;
        double[] pnl = new double[n];
        double[] var = new double[n];
        java.util.Arrays.fill(var, 10);
        for (int i = 0; i < n; i++) {
            pnl[i] = 1;
        }
        for (int d : new int[] {10, 11, 40, 90, 130, 131, 200, 240}) {
            pnl[d] = -12; // eight exceptions, two of them adjacent twice
        }
        BacktestResult r = Backtest.run(Vec.of(pnl), Vec.of(var), 0.99);
        assertEquals(250, r.trials());
        assertEquals(8, r.exceptions());
        assertEquals(2.5, r.expected(), 1e-12);
        assertEquals(Zone.YELLOW, r.zone());
        // the tutorial's case: 8 exceptions in 250 days at 99 percent
        assertEquals(HypothesisTests.kupiecProportionOfFailures(250, 8, 0.01).statistic(), r.coverage().statistic(), 0);
        assertEquals(7.734, r.coverage().statistic(), 1e-3);
        double[] h = Backtest.exceptions(Vec.of(pnl), Vec.of(var));
        assertEquals(HypothesisTests.christoffersenIndependence(Vec.of(h)).statistic(), r.independence().statistic(), 0);
        assertEquals(HypothesisTests.christoffersenConditionalCoverage(Vec.of(h), 0.01).pValue(), r.conditionalCoverage().pValue(), 0);
        assertEquals(r.coverage().statistic() + r.independence().statistic(), r.conditionalCoverage().statistic(), 1e-12);
    }

    @Test
    void zeroExceptionsAndOneDay() {
        BacktestResult r = Backtest.run(Vec.of(1, 2, 3, 4), Vec.of(5, 5, 5, 5), 0.95);
        assertEquals(0, r.exceptions());
        assertEquals(Zone.GREEN, r.zone());
        BacktestResult one = Backtest.run(Vec.of(1), Vec.of(5), 0.95);
        assertNull(one.independence());
        assertThrows(MathException.class, () -> Backtest.run(Vec.of(), Vec.of(), 0.95));
        assertThrows(MathException.class, () -> Backtest.trafficLight(10, 11, 0.95));
        assertThrows(MathException.class, () -> Backtest.trafficLight(10, 1, 1.5));
    }
}
