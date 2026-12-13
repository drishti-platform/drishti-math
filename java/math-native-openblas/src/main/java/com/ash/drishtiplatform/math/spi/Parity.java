/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import java.util.SplittableRandom;

/**
 * The agreement check between a candidate {@link LinearAlgebra} and a reference (the Java one), on seeded random data of a given size. It is the
 * start-up self-test and the periodic canary of {@link GuardedLinearAlgebra} and the body of the parity suite. Products agree to a relative 1e-12 (the
 * difference as a fraction of the largest magnitude of the reference result, at least 1); factorisations are checked by their backward errors
 * and, where the factor is unique, against the reference's factor; signs of vectors are not compared.
 */
final class Parity {
    /** The relative tolerance between providers. */
    static final double TOL = 1e-12;

    private Parity() {
    }

    /** Runs every check; null when all agree, else the first disagreement in words. */
    static String compare(LinearAlgebra cand, LinearAlgebra ref, long seed, int size) {
        SplittableRandom rnd = new SplittableRandom(seed);
        int m = size;
        int k = size * 3 / 4 + 1;
        int n = size * 2 / 3 + 2;
        double[] av = random(rnd, m * k);
        double[] bv = random(rnd, k * n);
        Mat a = Mat.rowMajor(av, m, k);
        Mat b = Mat.rowMajor(bv, k, n);
        double[] c0 = random(rnd, m * n);
        MutableMat c1 = MutableMat.rowMajor(c0.clone(), m, n);
        MutableMat c2 = MutableMat.rowMajor(c0.clone(), m, n);
        cand.gemm(0.7, a, b, 0.3, c1);
        ref.gemm(0.7, a, b, 0.3, c2);
        String r = close("gemm", c1.asMat().toRowMajorArray(), c2.asMat().toRowMajorArray());
        if (r != null) {
            return r;
        }
        double[] xv = random(rnd, k);
        double[] y0 = random(rnd, m);
        MutableVec y1 = MutableVec.of(y0.clone());
        MutableVec y2 = MutableVec.of(y0.clone());
        cand.gemv(-1.3, a, Vec.of(xv), 0.5, y1);
        ref.gemv(-1.3, a, Vec.of(xv), 0.5, y2);
        if ((r = close("gemv", y1.asVec().toArray(), y2.asVec().toArray())) != null) {
            return r;
        }
        double[] u = random(rnd, size * 4);
        double[] v = random(rnd, size * 4);
        double d1 = cand.dot(Vec.of(u), Vec.of(v));
        double d2 = ref.dot(Vec.of(u), Vec.of(v));
        if ((r = close("dot", new double[] {d1}, new double[] {d2})) != null) {
            return r;
        }
        MutableVec z1 = MutableVec.of(v.clone());
        MutableVec z2 = MutableVec.of(v.clone());
        cand.axpy(2.5, Vec.of(u), z1);
        ref.axpy(2.5, Vec.of(u), z2);
        if ((r = close("axpy", z1.asVec().toArray(), z2.asVec().toArray())) != null) {
            return r;
        }
        return factorisations(cand, ref, rnd, size);
    }

    private static String factorisations(LinearAlgebra cand, LinearAlgebra ref, SplittableRandom rnd, int size) {
        int n = size;
        double[] sq = random(rnd, n * n);
        Mat a = Mat.rowMajor(sq, n, n);
        // symmetric positive definite: A A^T + n I
        double[] spd = new double[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double s = i == j ? n : 0.0;
                for (int p = 0; p < n; p++) {
                    s += sq[i * n + p] * sq[j * n + p];
                }
                spd[i * n + j] = s;
            }
        }
        Mat s = Mat.rowMajor(spd, n, n);
        String r = close("cholesky", cand.cholesky(s).toRowMajorArray(), ref.cholesky(s).toRowMajorArray());
        if (r != null) {
            return r;
        }
        LuFactors lc = cand.lu(a);
        LuFactors lr = ref.lu(a);
        if (lc.singular() != lr.singular() || !java.util.Arrays.equals(lc.permutation(), lr.permutation())) {
            return "lu: the pivoting differs from the reference";
        }
        double[] p = lc.packed().toRowMajorArray();
        double worst = 0.0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double sum = 0.0;
                for (int q = 0; q <= Math.min(i, j); q++) {
                    sum += (q == i ? 1.0 : p[i * n + q]) * p[q * n + j];
                }
                worst = Math.max(worst, Math.abs(sum - sq[lc.permutation()[i] * n + j]));
            }
        }
        if (worst > TOL * (1 + maxAbs(sq))) {
            return "lu: P A - L U is " + worst + ", over the tolerance";
        }
        if ((r = shape("qr tall", cand, ref, random(rnd, n * (n / 2 + 1)), n, n / 2 + 1)) != null
                || (r = shape("qr wide", cand, ref, random(rnd, (n / 2 + 1) * n), n / 2 + 1, n)) != null) {
            return r;
        }
        double[] sym = new double[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                sym[i * n + j] = (sq[i * n + j] + sq[j * n + i]) / 2;
            }
        }
        EigenFactors ec = cand.symmetricEigen(Mat.rowMajor(sym, n, n));
        EigenFactors er = ref.symmetricEigen(Mat.rowMajor(sym, n, n));
        if ((r = close("eigenvalues", ec.values(), er.values())) != null) {
            return r;
        }
        double[] vv = ec.vectors().toRowMajorArray();
        double res = 0.0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double t = 0.0;
                for (int q = 0; q < n; q++) {
                    t += sym[i * n + q] * vv[q * n + j];
                }
                res = Math.max(res, Math.abs(t - ec.values()[j] * vv[i * n + j]));
            }
        }
        if (res > 1e-11 * (1 + maxAbs(sym))) {
            return "eigen: A V - V diag(w) is " + res + ", over the tolerance";
        }
        if ((r = svdShape("svd tall", cand, ref, random(rnd, n * (n / 2 + 1)), n, n / 2 + 1)) != null) {
            return r;
        }
        return svdShape("svd wide", cand, ref, random(rnd, (n / 2 + 1) * n), n / 2 + 1, n);
    }

    private static String shape(String what, LinearAlgebra cand, LinearAlgebra ref, double[] data, int m, int n) {
        Mat a = Mat.rowMajor(data, m, n);
        QrFactors qc = cand.qr(a);
        QrFactors qr = ref.qr(a);
        int k = Math.min(m, n);
        double[] q = qc.q().toRowMajorArray();
        double[] r = qc.r().toRowMajorArray();
        double worst = 0.0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double t = 0.0;
                for (int p = 0; p < k; p++) {
                    t += q[i * k + p] * r[p * n + j];
                }
                worst = Math.max(worst, Math.abs(t - data[i * n + j]));
            }
        }
        if (worst > TOL * (1 + maxAbs(data))) {
            return what + ": A - Q R is " + worst + ", over the tolerance";
        }
        for (int i = 0; i < k; i++) {
            for (int j = 0; j < k; j++) {
                double t = 0.0;
                for (int p = 0; p < m; p++) {
                    t += q[p * k + i] * q[p * k + j];
                }
                if (Math.abs(t - (i == j ? 1.0 : 0.0)) > TOL * m) {
                    return what + ": Q is not orthonormal at (" + i + ", " + j + ")";
                }
            }
            if (Math.abs(Math.abs(r[i * n + i]) - Math.abs(qr.r().get(i, i))) > TOL * (1 + maxAbs(data))) {
                return what + ": |R(" + i + "," + i + ")| differs from the reference";
            }
        }
        return null;
    }

    private static String svdShape(String what, LinearAlgebra cand, LinearAlgebra ref, double[] data, int m, int n) {
        Mat a = Mat.rowMajor(data, m, n);
        SvdFactors sc = cand.svd(a);
        try {
            String r = close(what + " values", sc.values(), ref.svd(a).values());
            if (r != null) {
                return r;
            }
        } catch (com.ash.drishtiplatform.math.core.MathException e) {
            // the reference's Jacobi iteration may refuse a matrix the candidate factors (its stopping test is tighter than rounding allows
            // on some random shapes): then only the candidate's own reconstruction is checked
        }
        int k = Math.min(m, n);
        double[] u = sc.u().toRowMajorArray();
        double[] v = sc.v().toRowMajorArray();
        double worst = 0.0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double t = 0.0;
                for (int p = 0; p < k; p++) {
                    t += u[i * k + p] * sc.values()[p] * v[j * k + p];
                }
                worst = Math.max(worst, Math.abs(t - data[i * n + j]));
            }
        }
        return worst > TOL * (1 + maxAbs(data)) ? what + ": A - U diag(s) V^T is " + worst + ", over the tolerance" : null;
    }

    /** Elementwise agreement to {@link #TOL} of the largest magnitude of the reference (at least 1); NaN anywhere disagrees. */
    static String close(String what, double[] got, double[] want) {
        if (got.length != want.length) {
            return what + ": " + got.length + " values, the reference has " + want.length;
        }
        double scale = 1 + maxAbs(want);
        for (int i = 0; i < got.length; i++) {
            double d = Math.abs(got[i] - want[i]);
            if (!(d <= TOL * scale)) {
                return what + ": value " + i + " is " + got[i] + ", the reference says " + want[i];
            }
        }
        return null;
    }

    static double maxAbs(double[] v) {
        double m = 0.0;
        for (double d : v) {
            m = Math.max(m, Math.abs(d));
        }
        return m;
    }

    static double[] random(SplittableRandom r, int n) {
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = r.nextDouble() * 2 - 1;
        }
        return x;
    }
}
