/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import static org.junit.jupiter.api.Assertions.*;

import java.math.BigDecimal;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;

class ReduceTest {
    static double[] random(int n, long seed) {
        SplittableRandom r = new SplittableRandom(seed);
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = (r.nextDouble() - 0.5) * Math.pow(10, r.nextInt(7) - 3);
        }
        return x;
    }

    static DoubleBuffer direct(double[] x) {
        ByteBuffer b = ByteBuffer.allocateDirect(x.length * 8).order(ByteOrder.nativeOrder());
        DoubleBuffer d = b.asDoubleBuffer();
        d.put(x);
        d.flip();
        return d;
    }

    static BigDecimal exactSum(double[] x) {
        BigDecimal s = BigDecimal.ZERO;
        for (double v : x) {
            s = s.add(new BigDecimal(v));
        }
        return s;
    }

    @Test
    void knownAnswers() {
        assertEquals(0.0, Reduce.sum(Vec.of()));
        assertEquals(15.0, Reduce.sum(Vec.of(1, 2, 3, 4, 5)));
        assertEquals(32.0, Reduce.dot(Vec.of(1, 2, 3), Vec.of(4, 5, 6)));
        assertEquals(5.0, Reduce.norm2(Vec.of(3, 4)));
        assertEquals(6.0, Reduce.asum(Vec.of(1, -2, 3)));
        assertTrue(Double.isNaN(Reduce.sum(Vec.of(1, Double.NaN))));
    }

    @Test
    void sumIsWithinTheStatedBoundOfTheExactSum() {
        for (int n : new int[] {1, 127, 128, 129, 1000, 20000}) {
            double[] x = random(n, n);
            double exact = exactSum(x).doubleValue();
            double abs = 0;
            for (double v : x) {
                abs += Math.abs(v);
            }
            double eps = Math.ulp(1.0) / 2;
            double bound = (Math.log(Math.max(n / 128.0, 1)) / Math.log(2) + 127) * eps * abs;
            assertEquals(exact, Reduce.sum(Vec.of(x)), bound, "n=" + n);
        }
    }

    @Test
    void pairwiseBeatsNaiveOnManySmallTerms() {
        double[] x = new double[1 << 20];
        java.util.Arrays.fill(x, 0.1);
        double exact = exactSum(x).doubleValue();
        double naive = 0;
        for (double v : x) {
            naive += v;
        }
        assertTrue(Math.abs(Reduce.sum(Vec.of(x)) - exact) < Math.abs(naive - exact) / 10);
    }

    @Test
    void everyViewKindGivesTheSameBits() {
        double[] x = random(5000, 7);
        double[] y = random(5000, 8);
        double s = Reduce.sum(Vec.of(x));
        double d = Reduce.dot(Vec.of(x), Vec.of(y));
        double nrm = Reduce.norm2(Vec.of(x));
        Vec[] xs = {Vec.of(direct(x)), Vec.ofBytes(ByteBuffer.wrap(toBytes(x)))};
        for (Vec v : xs) {
            assertEquals(Double.doubleToLongBits(s), Double.doubleToLongBits(Reduce.sum(v)));
            assertEquals(Double.doubleToLongBits(nrm), Double.doubleToLongBits(Reduce.norm2(v)));
        }
        // a strided view over interleaved storage reads the same terms
        double[] inter = new double[x.length * 2];
        for (int i = 0; i < x.length; i++) {
            inter[2 * i] = x[i];
            inter[2 * i + 1] = y[i];
        }
        Vec sx = Vec.of(inter, 0, x.length, 2);
        Vec sy = Vec.of(inter, 1, x.length, 2);
        assertEquals(Double.doubleToLongBits(s), Double.doubleToLongBits(Reduce.sum(sx)));
        assertEquals(Double.doubleToLongBits(d), Double.doubleToLongBits(Reduce.dot(sx, sy)));
        assertEquals(Double.doubleToLongBits(d), Double.doubleToLongBits(Reduce.dot(Vec.of(direct(x)), Vec.of(direct(y)))));
    }

    private static byte[] toBytes(double[] x) {
        ByteBuffer b = ByteBuffer.allocate(x.length * 8);
        for (double v : x) {
            b.putDouble(v);
        }
        return b.array();
    }

    @Test
    void chunkedAtBlockBoundariesEqualsWhole() {
        double[] x = random(1000, 3);
        PairwiseSum acc = new PairwiseSum(1);
        double[] one = new double[1];
        for (int from = 0; from < x.length; from += 256) { // chunks of two blocks
            for (int b = from; b < Math.min(from + 256, x.length); b += 128) {
                double s = 0.0;
                for (int k = b; k < Math.min(b + 128, x.length); k++) {
                    s += x[k];
                }
                one[0] = s;
                acc.addBlock(one);
            }
        }
        acc.finish(one);
        assertEquals(Double.doubleToLongBits(Reduce.sum(Vec.of(x))), Double.doubleToLongBits(one[0]));
    }

    @Test
    void dotWithinBoundOfExact() {
        double[] x = random(3000, 11);
        double[] y = random(3000, 12);
        BigDecimal e = BigDecimal.ZERO;
        double abs = 0;
        for (int i = 0; i < x.length; i++) {
            e = e.add(new BigDecimal(x[i]).multiply(new BigDecimal(y[i])));
            abs += Math.abs(x[i] * y[i]);
        }
        double eps = Math.ulp(1.0) / 2;
        assertEquals(e.doubleValue(), Reduce.dot(Vec.of(x), Vec.of(y)), (Math.log(3000 / 128.0) / Math.log(2) + 128) * eps * abs);
        assertThrows(IllegalArgumentException.class, () -> Reduce.dot(Vec.of(1), Vec.of(1, 2)));
    }

    @Test
    void normDoesNotOverflowOrUnderflow() {
        assertEquals(Math.sqrt(2) * 1e200, Reduce.norm2(Vec.of(1e200, 1e200)), 1e186);
        assertEquals(Math.sqrt(2) * 1e-200, Reduce.norm2(Vec.of(1e-200, 1e-200)), 1e-214);
        assertEquals(0.0, Reduce.norm2(Vec.of(0, 0)));
        assertEquals(Double.POSITIVE_INFINITY, Reduce.norm2(Vec.of(1, Double.POSITIVE_INFINITY)));
        assertTrue(Double.isNaN(Reduce.norm2(Vec.of(1, Double.NaN))));
    }

    @Test
    void extremesTiesAndNaN() {
        Vec x = Vec.of(3, 1, 2, 1, 3);
        assertEquals(1, Reduce.argmin(x));
        assertEquals(0, Reduce.argmax(x));
        assertEquals(1.0, Reduce.min(x));
        assertEquals(3.0, Reduce.max(x));
        assertEquals(2, Reduce.argmin(Vec.of(5, 4, Double.NaN, Double.NaN)));
        assertEquals(0, Reduce.argmax(Vec.of(Double.NaN, 4)));
        assertEquals(0, Reduce.argmin(Vec.of(-0.0, 0.0)));
        assertThrows(MathException.class, () -> Reduce.min(Vec.of()));
    }
}
