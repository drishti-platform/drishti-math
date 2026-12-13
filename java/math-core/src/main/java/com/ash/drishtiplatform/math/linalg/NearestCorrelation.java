/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MutableMat;

/** Higham's alternating projections with Dykstra's correction for the nearest correlation matrix in the Frobenius norm (Higham 2002). */
final class NearestCorrelation {
    private NearestCorrelation() {
    }

    static RepairedCorrelation repair(Mat a, RepairOptions o) {
        int n = a.rows();
        if (a.cols() != n) {
            throw new IllegalArgumentException("the matrix must be square, it is " + n + " x " + a.cols());
        }
        if (o.maxIterations() < 1 || !(o.tolerance() > 0) || o.minEigenvalue() < 0) {
            throw new IllegalArgumentException("invalid options: " + o);
        }
        double[] input = new double[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double x = 0.5 * (a.get(i, j) + a.get(j, i));
                if (Double.isNaN(x) || Double.isInfinite(x)) {
                    throw new MathException("the matrix holds a NaN or an infinite value at (" + i + ", " + j + ")");
                }
                input[i * n + j] = x;
            }
        }
        double[] y = input.clone();
        double[] ds = new double[n * n];
        int it = 0;
        boolean converged = false;
        while (it < o.maxIterations() && !converged) {
            it++;
            double[] r = new double[n * n];
            for (int i = 0; i < r.length; i++) {
                r[i] = y[i] - ds[i];
            }
            double[] x = clip(r, n, o.minEigenvalue());
            for (int i = 0; i < r.length; i++) {
                ds[i] = x[i] - r[i];
            }
            double[] ynew = x.clone();
            for (int i = 0; i < n; i++) {
                ynew[i * n + i] = 1.0;
            }
            double diff = 0.0;
            double norm = 0.0;
            for (int i = 0; i < ynew.length; i++) {
                diff += (ynew[i] - y[i]) * (ynew[i] - y[i]);
                norm += ynew[i] * ynew[i];
            }
            y = ynew;
            converged = Math.sqrt(diff) <= o.tolerance() * Math.sqrt(norm);
        }
        double[] x = clip(y, n, o.minEigenvalue());
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            d[i] = Math.sqrt(x[i * n + i]);
        }
        double dist = 0.0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                x[i * n + j] = i == j ? 1.0 : 0.5 * (x[i * n + j] + x[j * n + i]) / (d[i] * d[j]);
                dist += (x[i * n + j] - input[i * n + j]) * (x[i * n + j] - input[i * n + j]);
            }
        }
        return new RepairedCorrelation(Mat.rowMajor(x, n, n), it, converged, Math.sqrt(dist));
    }

    /** The projection onto the symmetric matrices with every eigenvalue at least {@code floor}: V max(w, floor) V^T. */
    private static double[] clip(double[] s, int n, double floor) {
        SymmetricEigen e = SymmetricEigen.factor(Mat.rowMajor(s, n, n));
        double[] w = e.values();
        double[] vw = e.vectors().toRowMajorArray();
        for (int j = 0; j < n; j++) {
            double c = Math.max(w[j], floor);
            for (int i = 0; i < n; i++) {
                vw[i * n + j] *= c;
            }
        }
        MutableMat out = MutableMat.zeros(n, n);
        Blas.gemm(1.0, Mat.rowMajor(vw, n, n), e.vectors().transpose(), 0.0, out);
        return out.asMat().toRowMajorArray();
    }
}
