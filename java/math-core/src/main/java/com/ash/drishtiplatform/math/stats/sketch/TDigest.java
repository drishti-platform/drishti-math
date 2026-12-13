/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.sketch;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Sorting;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import java.util.Arrays;

/**
 * A merging t-digest (Dunning and Ertl, 2019). Values are summarised as centroids (a mean and a weight) sorted by mean; the size of a
 * centroid is limited by the scale function {@code k(q) = compression / (2 pi) asin(2q - 1)}: a centroid may span at most one unit of
 * {@code k}, which makes centroids tiny near the tails (q near 0 or 1) and wide in the middle, so the relative error of extreme quantiles is
 * small. Incoming values wait in a buffer and are merged in one sorted pass when it is full. The digest keeps at most {@code compression}
 * centroids. Two digests merge by merging their centroids as weighted values.
 */
public final class TDigest {
    private final double compression;
    private double[] mean;
    private double[] weight;
    private int m;
    private final double[] bufMean;
    private final double[] bufWeight;
    private int nb;
    private double total;
    private double min = Double.NaN;
    private double max = Double.NaN;

    /** A digest with the given compression (at least 20; 100 is the usual choice, 200 for tails below 0.1%). */
    public TDigest(double compression) {
        if (!(compression >= 20)) {
            throw new IllegalArgumentException("compression must be at least 20: " + compression);
        }
        this.compression = compression;
        int cap = (int) Math.ceil(compression) + 10;
        mean = new double[cap];
        weight = new double[cap];
        int buf = (int) (5 * compression);
        bufMean = new double[buf];
        bufWeight = new double[buf];
    }

    /** Adds one value; NaN is refused. */
    public void update(double x) {
        addWeighted(x, 1.0);
    }

    private void addWeighted(double x, double w) {
        if (x != x) {
            throw new MathException("a t-digest refuses NaN");
        }
        if (nb == bufMean.length) {
            mergeBuffer();
        }
        bufMean[nb] = x;
        bufWeight[nb++] = w;
        total += w;
        min = Double.isNaN(min) ? x : Math.min(min, x);
        max = Double.isNaN(max) ? x : Math.max(max, x);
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
            int c = (int) Math.min(blk.length, len - i);
            values.read(i, blk, 0, c);
            for (int j = 0; j < c; j++) {
                update(blk[j]);
            }
        }
    }

    /** Merges another digest (any compression); {@code other} is not changed. */
    public void merge(TDigest other) {
        other.mergeBuffer();
        for (int i = 0; i < other.m; i++) {
            addWeighted(other.mean[i], other.weight[i]);
        }
        if (!Double.isNaN(other.min)) {
            min = Double.isNaN(min) ? other.min : Math.min(min, other.min);
            max = Double.isNaN(max) ? other.max : Math.max(max, other.max);
        }
    }

    private double k(double q) {
        return compression / (2 * Math.PI) * Math.asin(2 * q - 1);
    }

    private void mergeBuffer() {
        if (nb == 0) {
            return;
        }
        int all = m + nb;
        double[] am = new double[all];
        double[] aw = new double[all];
        System.arraycopy(mean, 0, am, 0, m);
        System.arraycopy(weight, 0, aw, 0, m);
        System.arraycopy(bufMean, 0, am, m, nb);
        System.arraycopy(bufWeight, 0, aw, m, nb);
        nb = 0;
        int[] order = Sorting.argsort(Vec.of(am));
        double w = 0;
        for (int i = 0; i < all; i++) {
            w += aw[i];
        }
        int out = 0;
        double soFar = 0;
        double kLimit = k(0) + 1;
        double cm = am[order[0]];
        double cw = aw[order[0]];
        double[] nm = new double[Math.max(mean.length, all)];
        double[] nw = new double[nm.length];
        for (int t = 1; t < all; t++) {
            int i = order[t];
            double prop = cw + aw[i];
            if (k((soFar + prop) / w) <= kLimit) {
                cm += (am[i] - cm) * aw[i] / prop;
                cw = prop;
            } else {
                nm[out] = cm;
                nw[out++] = cw;
                soFar += cw;
                kLimit = k(soFar / w) + 1;
                cm = am[i];
                cw = aw[i];
            }
        }
        nm[out] = cm;
        nw[out++] = cw;
        mean = nm;
        weight = nw;
        m = out;
    }

    /** Total weight, the number of values added. */
    public double count() {
        return total;
    }

    /** Number of centroids kept (after merging the buffer). */
    public int centroids() {
        mergeBuffer();
        return m;
    }

    /** The approximate quantile of probability {@code p}; NaN for an empty digest. */
    public double quantile(double p) {
        if (!(p >= 0 && p <= 1)) {
            throw new MathException("the probability must lie in [0, 1]: " + p);
        }
        mergeBuffer();
        if (m == 0) {
            return Double.NaN;
        }
        if (m == 1) {
            return mean[0];
        }
        double index = p * total;
        if (index < weight[0] / 2) {
            return weight[0] / 2 == 0 ? min : min + (mean[0] - min) * index / (weight[0] / 2);
        }
        double soFar = weight[0] / 2;
        for (int i = 0; i < m - 1; i++) {
            double dw = (weight[i] + weight[i + 1]) / 2;
            if (soFar + dw > index) {
                double z1 = index - soFar;
                double z2 = soFar + dw - index;
                return (mean[i] * z2 + mean[i + 1] * z1) / (z1 + z2);
            }
            soFar += dw;
        }
        double half = weight[m - 1] / 2;
        double z = Math.min(1.0, (index - (total - half)) / half);
        return mean[m - 1] + (max - mean[m - 1]) * z;
    }

    /** The approximate fraction of the values at most {@code x}; NaN for an empty digest. */
    public double cdf(double x) {
        mergeBuffer();
        if (m == 0) {
            return Double.NaN;
        }
        if (x < min) {
            return 0;
        }
        if (x >= max) {
            return 1;
        }
        if (m == 1) {
            return 0.5;
        }
        if (x < mean[0]) {
            return mean[0] == min ? 0 : (weight[0] / 2) * (x - min) / (mean[0] - min) / total;
        }
        double soFar = weight[0] / 2;
        for (int i = 0; i < m - 1; i++) {
            double dw = (weight[i] + weight[i + 1]) / 2;
            if (x < mean[i + 1]) {
                double f = (x - mean[i]) / (mean[i + 1] - mean[i]);
                return (soFar + f * dw) / total;
            }
            soFar += dw;
        }
        double half = weight[m - 1] / 2;
        double f = max == mean[m - 1] ? 1 : (x - mean[m - 1]) / (max - mean[m - 1]);
        return (total - half + f * half) / total;
    }

    /** The compression. */
    public double compression() {
        return compression;
    }

    @Override
    public String toString() {
        return "TDigest[compression=" + compression + ", centroids=" + m + ", count=" + total + ", " + Arrays.toString(new double[] {min, max}) + "]";
    }
}
