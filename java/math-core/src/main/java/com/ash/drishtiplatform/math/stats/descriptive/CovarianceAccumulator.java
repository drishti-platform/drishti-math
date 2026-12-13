/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.PairwiseSum;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;

/**
 * Streaming mean vector and covariance of {@code p} variables, mergeable. The input is a row-major stream of observations (one row of
 * {@code p} values after another; chunks may end anywhere, even inside a row). Blocks of 128 rows are centred by two passes and combined by
 * the exact pairwise formula of Chan, Golub and LeVeque, so the result does not depend on the chunk lengths. Memory {@code p^2 + 128 p}
 * doubles; a 509-variable accumulator is about 2.1 MB.
 */
public final class CovarianceAccumulator implements Accumulator<CovarianceAccumulator, CovarianceSummary> {
    private static final int B = PairwiseSum.BLOCK;

    private final int p;
    private long n;
    private final double[] shift; // the first row: moments are kept about it, so large means do not cost digits
    private final double[] mean; // mean minus shift
    private final double[] c; // upper triangle (row i, column j >= i) of the centred cross-products, row-major p x p
    private final double[] pending;
    private int np; // values pending

    /** @param variables the number of variables {@code p}, at least 1 */
    public CovarianceAccumulator(int variables) {
        if (variables < 1) {
            throw new IllegalArgumentException("at least one variable is needed: " + variables);
        }
        p = variables;
        shift = new double[p];
        mean = new double[p];
        c = new double[p * p];
        pending = new double[B * p];
    }

    /** The number of variables. */
    public int variables() {
        return p;
    }

    @Override
    public void add(Vec chunk) {
        int len = chunk.length();
        double[] tmp = new double[Math.min(len, 1024)];
        for (int i = 0; i < len; i += tmp.length) {
            int m = Math.min(tmp.length, len - i);
            chunk.read(i, tmp, 0, m);
            for (int k = 0; k < m; k++) {
                pending[np++] = tmp[k];
                if (np == pending.length) {
                    flush();
                }
            }
        }
    }

    @Override
    public void add(Span values) {
        double[] tmp = new double[1024];
        long len = values.length();
        for (long i = 0; i < len; i += tmp.length) {
            int m = (int) Math.min(tmp.length, len - i);
            values.read(i, tmp, 0, m);
            add(Vec.of(tmp, 0, m, 1));
        }
    }

    private void flush() {
        if (np == 0) {
            return;
        }
        if (np % p != 0) {
            throw new MathException("a row is incomplete: " + np + " values pending for " + p + " variables");
        }
        int m = np / p;
        np = 0;
        if (n == 0) {
            for (int j = 0; j < p; j++) {
                shift[j] = Double.isFinite(pending[j]) ? pending[j] : 0.0;
            }
        }
        double[] bm = new double[p];
        for (int r = 0; r < m; r++) {
            for (int j = 0; j < p; j++) {
                pending[r * p + j] -= shift[j];
                bm[j] += pending[r * p + j];
            }
        }
        for (int j = 0; j < p; j++) {
            bm[j] /= m;
        }
        for (int r = 0; r < m; r++) {
            for (int j = 0; j < p; j++) {
                pending[r * p + j] -= bm[j];
            }
        }
        double[] cb = new double[p * p];
        for (int r = 0; r < m; r++) {
            int base = r * p;
            for (int i = 0; i < p; i++) {
                double di = pending[base + i];
                int row = i * p;
                for (int j = i; j < p; j++) {
                    cb[row + j] += di * pending[base + j];
                }
            }
        }
        combine(m, bm, cb);
    }

    private void combine(long nb, double[] meanB, double[] cb) {
        if (n == 0) {
            System.arraycopy(meanB, 0, mean, 0, p);
            System.arraycopy(cb, 0, c, 0, p * p);
            n = nb;
            return;
        }
        double f = (double) n * nb / (n + nb);
        double[] d = new double[p];
        for (int j = 0; j < p; j++) {
            d[j] = meanB[j] - mean[j];
        }
        for (int i = 0; i < p; i++) {
            for (int j = i; j < p; j++) {
                c[i * p + j] += cb[i * p + j] + d[i] * d[j] * f;
            }
        }
        for (int j = 0; j < p; j++) {
            mean[j] += d[j] * nb / (double) (n + nb);
        }
        n += nb;
    }

    @Override
    public void merge(CovarianceAccumulator other) {
        if (other == this) {
            throw new IllegalArgumentException("an accumulator cannot be merged into itself");
        }
        if (other.p != p) {
            throw new IllegalArgumentException("the accumulators differ in variables: " + p + " and " + other.p);
        }
        flush();
        CovarianceAccumulator o = other.copy();
        o.flush();
        if (o.n > 0) {
            if (n == 0) {
                System.arraycopy(o.shift, 0, shift, 0, p);
            }
            double[] mb = new double[p];
            for (int j = 0; j < p; j++) {
                mb[j] = o.mean[j] + (o.shift[j] - shift[j]);
            }
            combine(o.n, mb, o.c);
        }
    }

    private CovarianceAccumulator copy() {
        CovarianceAccumulator k = new CovarianceAccumulator(p);
        k.n = n;
        System.arraycopy(shift, 0, k.shift, 0, p);
        System.arraycopy(mean, 0, k.mean, 0, p);
        System.arraycopy(c, 0, k.c, 0, p * p);
        System.arraycopy(pending, 0, k.pending, 0, np);
        k.np = np;
        return k;
    }

    @Override
    public CovarianceSummary result() {
        CovarianceAccumulator k = copy();
        k.flush();
        double[] full = new double[p * p];
        for (int i = 0; i < p; i++) {
            for (int j = i; j < p; j++) {
                full[i * p + j] = k.c[i * p + j];
                full[j * p + i] = k.c[i * p + j];
            }
        }
        double[] mu = new double[p];
        for (int j = 0; j < p; j++) {
            mu[j] = k.mean[j] + k.shift[j];
        }
        return new CovarianceSummary(k.n, mu, Mat.rowMajor(full, p, p));
    }
}
