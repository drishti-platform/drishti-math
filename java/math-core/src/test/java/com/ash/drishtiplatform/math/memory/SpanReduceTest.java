/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.memory;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.SplittableRandom;
import org.apache.commons.math3.linear.Array2DRowRealMatrix;
import org.apache.commons.math3.linear.ArrayRealVector;
import org.apache.commons.math3.stat.StatUtils;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class SpanReduceTest {
    @TempDir
    Path dir;

    static double[] random(int n, long seed) {
        SplittableRandom r = new SplittableRandom(seed);
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = (r.nextDouble() - 0.5) * Math.pow(10, r.nextInt(7) - 3);
        }
        return x;
    }

    /** Cuts n values into chunks of random lengths from a seeded generator, including empty-ish and 1-long chunks. */
    static int[] cut(int n, long seed) {
        SplittableRandom r = new SplittableRandom(seed);
        int[] sizes = new int[n + 1];
        int k = 0;
        int left = n;
        while (left > 0) {
            int s = Math.min(left, 1 + r.nextInt(r.nextBoolean() ? 5 : 700));
            sizes[k++] = s;
            left -= s;
        }
        return Arrays.copyOf(sizes, k);
    }

    @Test
    void chunkedReductionsEqualTheWholeArrayBitForBit() {
        for (int n : new int[] {0, 1, 127, 128, 129, 1000, 20_001}) {
            double[] x = random(n, n);
            double[] y = random(n, n + 1);
            for (long seed = 0; seed < 4; seed++) {
                Span sx = SpanTest.chunked(x, cut(n, seed));
                Span sy = SpanTest.chunked(y, cut(n, seed + 100));
                String why = "n=" + n + " seed=" + seed;
                assertEquals(Reduce.sum(Vec.of(x)), SpanReduce.sum(sx), why);
                assertEquals(Reduce.asum(Vec.of(x)), SpanReduce.asum(sx), why);
                assertEquals(Reduce.dot(Vec.of(x), Vec.of(y)), SpanReduce.dot(sx, sy), why);
            }
        }
    }

    @Test
    void minAndMaxAgreeWithReduceAndPropagateNaN() {
        double[] x = random(5000, 3);
        Span s = SpanTest.chunked(x, cut(5000, 9));
        assertEquals(Reduce.min(Vec.of(x)), SpanReduce.min(s));
        assertEquals(Reduce.max(Vec.of(x)), SpanReduce.max(s));
        double[] withNaN = x.clone();
        withNaN[4321] = Double.NaN;
        assertTrue(Double.isNaN(SpanReduce.min(SpanTest.chunked(withNaN, cut(5000, 9)))));
        assertTrue(Double.isNaN(SpanReduce.max(SpanTest.chunked(withNaN, cut(5000, 9)))));
        assertThrows(MathException.class, () -> SpanReduce.min(Span.of()));
        assertThrows(IllegalArgumentException.class, () -> SpanReduce.dot(s, Span.ofArrays(new double[3])));
    }

    @Test
    void matchesCommonsMath3WithinTheStatedBound() {
        double[] x = random(30_000, 11);
        double[] y = random(30_000, 12);
        Span sx = SpanTest.chunked(x, cut(30_000, 5));
        Span sy = SpanTest.chunked(y, cut(30_000, 6));
        double absX = 0;
        double absDot = 0;
        for (int i = 0; i < x.length; i++) {
            absX += Math.abs(x[i]);
            absDot += Math.abs(x[i] * y[i]);
        }
        double eps = Math.ulp(1.0) / 2;
        double logb = Math.log(30_000 / 128.0) / Math.log(2);
        // the reference is itself a rounded loop, so the test allows the sum of both error bounds
        assertEquals(StatUtils.sum(x), SpanReduce.sum(sx), (logb + 127 + 30_000) * eps * absX);
        assertEquals(new ArrayRealVector(x).dotProduct(new ArrayRealVector(y)), SpanReduce.dot(sx, sy), (logb + 128 + 30_000) * eps * absDot);
        assertEquals(StatUtils.min(x), SpanReduce.min(sx));
        assertEquals(StatUtils.max(x), SpanReduce.max(sx));
    }

    @Test
    void gemvRowsOverAMappedStoreEqualsTheRowDotProductsAndCommonsMath3() {
        int rows = 300;
        int cols = 509; // the scenario count of the P&L store
        double[] a = random(rows * cols, 21);
        double[] w = random(cols, 22);
        double[] y = new double[rows];
        try (MappedFile f = MappedFile.create(dir.resolve("store.bin"), (long) rows * cols, ByteOrder.LITTLE_ENDIAN, 10_007)) {
            f.mutableSpan().write(0, a, 0, a.length);
            SpanReduce.gemvRows(f.span(), rows, cols, Vec.of(w), MutableVec.of(y));
        }
        double[][] m = new double[rows][];
        for (int i = 0; i < rows; i++) {
            double[] row = Arrays.copyOfRange(a, i * cols, (i + 1) * cols);
            m[i] = row;
            assertEquals(Reduce.dot(Vec.of(row), Vec.of(w)), y[i], "row " + i);
        }
        double[] ref = new Array2DRowRealMatrix(m, false).operate(w);
        for (int i = 0; i < rows; i++) {
            assertEquals(ref[i], y[i], 1e-12 * 509 * 1e3, "row " + i);
        }
        assertThrows(IllegalArgumentException.class, () -> SpanReduce.gemvRows(Span.ofArrays(a), rows, cols + 1, Vec.of(new double[cols + 1]), MutableVec.zeros(rows)));
    }
}
