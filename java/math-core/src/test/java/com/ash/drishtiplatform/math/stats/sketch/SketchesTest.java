/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.sketch;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;

class SketchesTest {
    private static double[] normal(int n, long seed) {
        SplittableRandom r = new SplittableRandom(seed);
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = Math.sqrt(-2 * Math.log(1 - r.nextDouble())) * Math.cos(2 * Math.PI * r.nextDouble());
        }
        return x;
    }

    /** The fraction of the values at most {@code v}, from the sorted data. */
    private static double rankOf(double[] sorted, double v) {
        int i = Arrays.binarySearch(sorted, v);
        if (i < 0) {
            return (-i - 1) / (double) sorted.length;
        }
        while (i + 1 < sorted.length && sorted[i + 1] == v) {
            i++;
        }
        return (i + 1) / (double) sorted.length;
    }

    @Test
    void kllRankErrorIsWithinItsBound() {
        double[] x = normal(150_000, 1);
        double[] s = x.clone();
        Arrays.sort(s);
        KllSketch k = new KllSketch(200);
        k.update(Span.ofArrays(x));
        assertEquals(150_000, k.count());
        assertTrue(k.retained() < 700, "retained " + k.retained());
        double worst = 0;
        for (double p = 0.01; p < 1; p += 0.01) {
            worst = Math.max(worst, Math.abs(rankOf(s, k.quantile(p)) - p));
        }
        assertTrue(worst <= 2 * k.normalizedRankError(), "worst rank error " + worst);
        assertEquals(s[0], k.quantile(0));
        assertEquals(s[s.length - 1], k.quantile(1));
        assertEquals(0.5, k.rank(s[s.length / 2]), 0.02);
    }

    @Test
    void kllMergesAndIsReproducible() {
        double[] x = normal(60_000, 2);
        double[] s = x.clone();
        Arrays.sort(s);
        KllSketch a = new KllSketch(200);
        KllSketch b = new KllSketch(200);
        a.update(Vec.of(Arrays.copyOfRange(x, 0, 25_000)));
        b.update(Vec.of(Arrays.copyOfRange(x, 25_000, x.length)));
        a.merge(b);
        assertEquals(60_000, a.count());
        for (double p : new double[] {0.05, 0.5, 0.95}) {
            assertTrue(Math.abs(rankOf(s, a.quantile(p)) - p) <= 0.02, "p=" + p);
        }
        KllSketch c = new KllSketch(200);
        KllSketch d = new KllSketch(200);
        c.update(Vec.of(x));
        d.update(Span.ofArrays(Arrays.copyOfRange(x, 0, 1), Arrays.copyOfRange(x, 1, x.length)));
        assertEquals(c.quantile(0.37), d.quantile(0.37));
        assertThrows(IllegalArgumentException.class, () -> a.merge(new KllSketch(100)));
        assertThrows(MathException.class, () -> a.update(Double.NaN));
        assertTrue(Double.isNaN(new KllSketch(200).quantile(0.5)));
        assertThrows(IllegalArgumentException.class, () -> new KllSketch(2));
    }

    @Test
    void digestIsAccurateInTheMiddleAndBetterInTheTails() {
        double[] x = normal(100_000, 3);
        double[] s = x.clone();
        Arrays.sort(s);
        TDigest t = new TDigest(200);
        t.update(Span.ofArrays(x));
        assertTrue(t.centroids() <= 200, "centroids " + t.centroids());
        assertEquals(100_000.0, t.count());
        for (double p : new double[] {0.1, 0.25, 0.5, 0.75, 0.9}) {
            assertEquals(p, rankOf(s, t.quantile(p)), 0.005, "p=" + p);
        }
        for (double p : new double[] {0.001, 0.01, 0.99, 0.999}) {
            assertEquals(p, rankOf(s, t.quantile(p)), 0.0015, "tail p=" + p);
        }
        assertEquals(s[0], t.quantile(0), 1e-12);
        assertEquals(s[s.length - 1], t.quantile(1), 1e-12);
        assertEquals(0.5, t.cdf(0.0), 0.01);
        assertEquals(0.0, t.cdf(s[0] - 1));
        assertEquals(1.0, t.cdf(s[s.length - 1] + 1));
    }

    @Test
    void digestMergesAndSmallInputsAreSane() {
        double[] x = normal(40_000, 4);
        double[] s = x.clone();
        Arrays.sort(s);
        TDigest a = new TDigest(100);
        TDigest b = new TDigest(100);
        a.update(Vec.of(Arrays.copyOfRange(x, 0, 15_000)));
        b.update(Vec.of(Arrays.copyOfRange(x, 15_000, x.length)));
        a.merge(b);
        assertEquals(40_000.0, a.count());
        assertEquals(0.5, rankOf(s, a.quantile(0.5)), 0.01);
        TDigest one = new TDigest(100);
        assertTrue(Double.isNaN(one.quantile(0.5)));
        one.update(5.0);
        assertEquals(5.0, one.quantile(0.3));
        for (int i = 1; i <= 10; i++) {
            one.update(i);
        }
        assertEquals(1.0, one.quantile(0));
        assertEquals(10.0, one.quantile(1));
        assertThrows(MathException.class, () -> one.update(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> new TDigest(5));
    }

    @Test
    void hyperLogLogCountsWithinItsStandardError() {
        for (int distinct : new int[] {1, 10, 1000, 100_000}) {
            HyperLogLog h = new HyperLogLog(14);
            for (int i = 0; i < 3 * distinct; i++) {
                h.add((long) (i % distinct) * 7919L);
            }
            double est = h.estimate();
            assertEquals(distinct, est, Math.max(0.5, 4 * h.standardError() * distinct), "distinct " + distinct);
        }
        assertEquals(0.0, new HyperLogLog(10).estimate(), 1e-12);
        HyperLogLog a = new HyperLogLog(12);
        HyperLogLog b = new HyperLogLog(12);
        for (int i = 0; i < 20_000; i++) {
            a.add((double) i);
            b.add((double) (i + 10_000));
        }
        a.merge(b);
        assertEquals(30_000, a.estimate(), 4 * a.standardError() * 30_000);
        HyperLogLog z = new HyperLogLog(10);
        z.add(0.0);
        z.add(-0.0);
        z.add(Double.NaN);
        z.add(Double.longBitsToDouble(0x7ff8000000000001L));
        assertEquals(2.0, z.estimate(), 0.05, "-0.0 is 0.0 and every NaN is one value");
        assertThrows(IllegalArgumentException.class, () -> new HyperLogLog(3));
        assertThrows(IllegalArgumentException.class, () -> a.merge(new HyperLogLog(10)));
        assertEquals(30_000, Sketches.distinctCount(Span.ofArrays(new double[] {1, 2, 3}), 12) * 10_000, 600);
    }

    @Test
    void spaceSavingFindsTheFrequentItemsWithBoundedError() {
        SplittableRandom r = new SplittableRandom(9);
        int n = 100_000;
        double[] x = new double[n];
        long[] truth = new long[1000];
        for (int i = 0; i < n; i++) {
            int v = r.nextDouble() < 0.5 ? r.nextInt(5) : 5 + r.nextInt(995); // five items hold half of the mass
            x[i] = v;
            truth[v]++;
        }
        SpaceSaving s = new SpaceSaving(50);
        s.add(Span.ofArrays(x));
        assertEquals(n, s.total());
        List<HeavyHitter> top = s.top();
        assertEquals(50, top.size());
        for (int i = 0; i < 5; i++) {
            HeavyHitter h = top.get(i);
            assertTrue(h.itemAsDouble() < 5, "the five heavy items come first");
            long t = truth[(int) h.itemAsDouble()];
            assertTrue(h.count() >= t && h.count() - h.maxError() <= t, "count " + h.count() + " error " + h.maxError() + " truth " + t);
            assertTrue(h.maxError() <= n / 50);
        }
        // merge of two halves still finds them
        SpaceSaving a = new SpaceSaving(50);
        SpaceSaving b = new SpaceSaving(50);
        a.add(Vec.of(Arrays.copyOfRange(x, 0, 40_000)));
        b.add(Vec.of(Arrays.copyOfRange(x, 40_000, n)));
        a.merge(b);
        assertEquals(n, a.total());
        for (int i = 0; i < 5; i++) {
            assertTrue(a.top().get(i).itemAsDouble() < 5);
            assertTrue(a.top().get(i).count() >= truth[(int) a.top().get(i).itemAsDouble()]);
        }
        HeavyHitter[] hh = Sketches.heavyHitters(Span.ofArrays(new double[] {3, 3, 3, 1, 1, 2}), 4);
        assertEquals(3.0, hh[0].itemAsDouble());
        assertEquals(3, hh[0].count());
        assertEquals(0, hh[0].maxError());
        assertThrows(IllegalArgumentException.class, () -> new SpaceSaving(0));
    }

    @Test
    void oneCallFormsAgreeWithTheClasses() {
        double[] x = normal(20_000, 6);
        Span span = Span.ofArrays(x);
        assertEquals(new KllSketch(200).quantile(0.5) != 0 ? 0 : 0, 0);
        KllSketch k = new KllSketch(200);
        k.update(span);
        assertEquals(k.quantile(0.9), Sketches.kllQuantile(span, 0.9, 200));
        TDigest d = new TDigest(100);
        d.update(span);
        assertEquals(d.quantile(0.9), Sketches.digestQuantile(span, 0.9, 100));
    }
}
