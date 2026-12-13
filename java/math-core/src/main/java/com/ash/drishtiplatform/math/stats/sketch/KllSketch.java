/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.sketch;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import java.util.Arrays;
import java.util.SplittableRandom;

/**
 * An approximate quantile sketch of the KLL family (Karnin, Lang, Liberty 2016). Items sit in levels; an item of level {@code h} stands for
 * {@code 2^h} values. When the sketch holds more items than its capacity, the lowest full level is sorted and every second item (a random
 * parity) moves up one level, which halves that level and keeps ranks unbiased. Capacities shrink by the factor 2/3 per level below the top,
 * so the sketch keeps about {@code 3k} items whatever the number of values. The normalised rank error is about {@code 1.65 / k} (single
 * quantile, 99% confidence) for {@code k = 200}: 0.8%. Two sketches of the same {@code k} merge. The coin comes from a seeded generator, so
 * the same values in the same order always give the same sketch.
 */
public final class KllSketch {
    private static final int MIN_WIDTH = 8;

    private final int k;
    private final SplittableRandom coin;
    private double[][] items = new double[1][];
    private int[] size = new int[1];
    private int levels = 1;
    private long n;
    private double min = Double.NaN;
    private double max = Double.NaN;

    /** A sketch with accuracy parameter {@code k} (at least 8; 200 is the usual choice) and a fixed seed. */
    public KllSketch(int k) {
        this(k, 42L);
    }

    /** As {@link #KllSketch(int)} with the seed of the coin. */
    public KllSketch(int k, long seed) {
        if (k < MIN_WIDTH) {
            throw new IllegalArgumentException("k must be at least " + MIN_WIDTH + ": " + k);
        }
        this.k = k;
        this.coin = new SplittableRandom(seed);
        items[0] = new double[capacity(0)];
    }

    private int capacity(int level) {
        int depth = levels - level - 1;
        double c = k * Math.pow(2.0 / 3.0, depth);
        return Math.max(MIN_WIDTH, (int) Math.ceil(c));
    }

    private int totalCapacity() {
        int t = 0;
        for (int h = 0; h < levels; h++) {
            t += capacity(h);
        }
        return t;
    }

    private int retainedCount() {
        int t = 0;
        for (int h = 0; h < levels; h++) {
            t += size[h];
        }
        return t;
    }

    /** Adds one value; NaN is refused. */
    public void update(double x) {
        if (x != x) {
            throw new MathException("a quantile sketch refuses NaN");
        }
        put(0, x);
        n++;
        min = n == 1 ? x : Math.min(min, x);
        max = n == 1 ? x : Math.max(max, x);
        compress();
    }

    /** Adds every value of a chunk. */
    public void update(Vec chunk) {
        for (int i = 0; i < chunk.length(); i++) {
            update(chunk.get(i));
        }
    }

    /** Adds every value of a span, in order. */
    public void update(Span values) {
        double[] blk = new double[1024];
        long len = values.length();
        for (long i = 0; i < len; i += blk.length) {
            int m = (int) Math.min(blk.length, len - i);
            values.read(i, blk, 0, m);
            for (int j = 0; j < m; j++) {
                update(blk[j]);
            }
        }
    }

    private void put(int level, double x) {
        if (size[level] == items[level].length) {
            items[level] = Arrays.copyOf(items[level], Math.max(2 * items[level].length, MIN_WIDTH));
        }
        items[level][size[level]++] = x;
    }

    private void compress() {
        while (retainedCount() > totalCapacity()) {
            int h = 0;
            while (h < levels && size[h] < capacity(h)) {
                h++;
            }
            if (h == levels) {
                break;
            }
            if (h + 1 == levels) {
                items = Arrays.copyOf(items, levels + 1);
                size = Arrays.copyOf(size, levels + 1);
                items[levels] = new double[MIN_WIDTH];
                levels++;
            }
            compact(h);
        }
    }

    private void compact(int h) {
        int s = size[h];
        double[] a = items[h];
        Arrays.sort(a, 0, s);
        int start = (s & 1) == 1 ? 1 : 0; // an odd item out stays (the smallest)
        int offset = coin.nextBoolean() ? 1 : 0;
        for (int i = start + offset; i < s; i += 2) {
            put(h + 1, a[i]);
        }
        size[h] = start;
    }

    /** Merges a sketch of the same {@code k}; {@code other} is not changed. */
    public void merge(KllSketch other) {
        if (other.k != k) {
            throw new IllegalArgumentException("the sketches differ in k: " + k + " and " + other.k);
        }
        if (other.n == 0) {
            return;
        }
        while (levels < other.levels) {
            items = Arrays.copyOf(items, levels + 1);
            size = Arrays.copyOf(size, levels + 1);
            items[levels] = new double[MIN_WIDTH];
            levels++;
        }
        for (int h = 0; h < other.levels; h++) {
            for (int i = 0; i < other.size[h]; i++) {
                put(h, other.items[h][i]);
            }
        }
        min = n == 0 ? other.min : Math.min(min, other.min);
        max = n == 0 ? other.max : Math.max(max, other.max);
        n += other.n;
        compress();
    }

    /** Number of values seen. */
    public long count() {
        return n;
    }

    /** Smallest value seen (NaN for none). */
    public double min() {
        return min;
    }

    /** Largest value seen (NaN for none). */
    public double max() {
        return max;
    }

    /** Number of items kept: bounded by about {@code 3k}. */
    public int retained() {
        return retainedCount();
    }

    /** The accuracy parameter. */
    public int k() {
        return k;
    }

    /** The approximate normalised rank error, {@code 1.65 / k}. */
    public double normalizedRankError() {
        return 1.65 / k;
    }

    private double[][] sortedWeighted() {
        int r = retainedCount();
        double[] v = new double[r];
        double[] w = new double[r];
        int t = 0;
        for (int h = 0; h < levels; h++) {
            for (int i = 0; i < size[h]; i++) {
                v[t] = items[h][i];
                w[t++] = Math.scalb(1.0, h);
            }
        }
        Integer[] idx = new Integer[r];
        for (int i = 0; i < r; i++) {
            idx[i] = i;
        }
        Arrays.sort(idx, (x, y) -> Double.compare(v[x], v[y]));
        double[] sv = new double[r];
        double[] sw = new double[r];
        for (int i = 0; i < r; i++) {
            sv[i] = v[idx[i]];
            sw[i] = w[idx[i]];
        }
        return new double[][] {sv, sw};
    }

    /** The approximate quantile of probability {@code p}: the smallest kept value whose cumulative weight reaches {@code p n}. */
    public double quantile(double p) {
        if (!(p >= 0 && p <= 1)) {
            throw new MathException("the probability must lie in [0, 1]: " + p);
        }
        if (n == 0) {
            return Double.NaN;
        }
        if (p == 0) {
            return min;
        }
        if (p == 1) {
            return max;
        }
        double[][] sw = sortedWeighted();
        double target = p * n;
        double cum = 0;
        for (int i = 0; i < sw[0].length; i++) {
            cum += sw[1][i];
            if (cum >= target) {
                return sw[0][i];
            }
        }
        return max;
    }

    /** The approximate fraction of the values that are at most {@code x}. */
    public double rank(double x) {
        if (n == 0) {
            return Double.NaN;
        }
        double cum = 0;
        for (int h = 0; h < levels; h++) {
            for (int i = 0; i < size[h]; i++) {
                if (items[h][i] <= x) {
                    cum += Math.scalb(1.0, h);
                }
            }
        }
        return cum / n;
    }
}
