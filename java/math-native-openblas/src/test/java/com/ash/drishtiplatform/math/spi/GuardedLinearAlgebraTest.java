/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * The guards, on injected failures: no native library is needed, the "native" side is a delegating fake that misbehaves on request, so this test
 * runs on every platform and in the java-only lane.
 */
class GuardedLinearAlgebraTest {
    private static final LinearAlgebra JAVA = DrishtiMath.javaLinearAlgebra();

    /** A native stand-in that delegates to Java unless told to throw, return NaN or return wrong numbers. */
    static final class Fake implements LinearAlgebra {
        enum Fault { NONE, THROW, NAN, WRONG, LINKAGE, REFUSE }

        volatile Fault fault = Fault.NONE;
        int calls;

        @Override
        public String name() {
            return "fake";
        }

        @Override
        public boolean isNative() {
            return true;
        }

        private void maybeThrow() {
            calls++;
            if (fault == Fault.THROW) {
                throw new IllegalStateException("injected failure");
            }
            if (fault == Fault.LINKAGE) {
                throw new UnsatisfiedLinkError("injected: library gone");
            }
            if (fault == Fault.REFUSE) {
                throw new MathException("injected refusal");
            }
        }

        @Override
        public void gemm(double alpha, Mat a, Mat b, double beta, MutableMat c) {
            maybeThrow();
            JAVA.gemm(alpha, a, b, beta, c);
            if (fault == Fault.NAN) {
                c.set(0, 0, Double.NaN);
            } else if (fault == Fault.WRONG) {
                c.set(0, 0, c.get(0, 0) + 1e-3);
            }
        }

        @Override
        public void gemv(double alpha, Mat a, Vec x, double beta, MutableVec y) {
            maybeThrow();
            JAVA.gemv(alpha, a, x, beta, y);
            if (fault == Fault.NAN) {
                y.set(0, Double.POSITIVE_INFINITY);
            } else if (fault == Fault.WRONG) {
                y.set(0, y.get(0) * 1.001);
            }
        }

        @Override
        public double dot(Vec x, Vec y) {
            maybeThrow();
            return fault == Fault.NAN ? Double.NaN : fault == Fault.WRONG ? JAVA.dot(x, y) + 1e-3 : JAVA.dot(x, y);
        }

        @Override
        public void axpy(double alpha, Vec x, MutableVec y) {
            maybeThrow();
            JAVA.axpy(alpha, x, y);
            if (fault == Fault.NAN) {
                y.set(0, Double.NaN);
            } else if (fault == Fault.WRONG) {
                y.set(0, y.get(0) + 1e-3);
            }
        }

        @Override
        public Mat cholesky(Mat a) {
            maybeThrow();
            return fault == Fault.NAN ? Mat.rowMajor(new double[] {Double.NaN}, 1, 1) : JAVA.cholesky(a);
        }

        @Override
        public LuFactors lu(Mat a) {
            maybeThrow();
            return JAVA.lu(a);
        }

        @Override
        public QrFactors qr(Mat a) {
            maybeThrow();
            return JAVA.qr(a);
        }

        @Override
        public EigenFactors symmetricEigen(Mat a) {
            maybeThrow();
            return JAVA.symmetricEigen(a);
        }

        @Override
        public SvdFactors svd(Mat a) {
            maybeThrow();
            return JAVA.svd(a);
        }
    }

    private static Mat small() {
        return Mat.ofRows(new double[] {4, 2}, new double[] {2, 3});
    }

    @Test
    void aHealthyNativeServesAndTheSelfTestPasses() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        assertNull(g.selfTest());
        assertTrue(g.isNative());
        assertEquals("fake", g.name());
        int before = f.calls;
        assertEquals(2.0, g.cholesky(small()).get(0, 0), 1e-15);
        assertEquals(before + 1, f.calls);
        assertNull(g.tripped());
    }

    @Test
    void aThrowingNativeIsRedoneOnJavaFromTheOriginalOutputAndTripsOnce() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        List<String> heard = new ArrayList<>();
        g.onTrip(heard::add);
        f.fault = Fake.Fault.THROW;
        MutableMat c = MutableMat.rowMajor(new double[] {1, 1, 1, 1}, 2, 2);
        g.gemm(2.0, small(), small(), 0.5, c);
        MutableMat want = MutableMat.rowMajor(new double[] {1, 1, 1, 1}, 2, 2);
        JAVA.gemm(2.0, small(), small(), 0.5, want);
        assertArrayEquals(want.asMat().toRowMajorArray(), c.asMat().toRowMajorArray());
        assertFalse(g.isNative());
        assertEquals("java", g.name());
        assertEquals(1, heard.size());
        assertTrue(heard.get(0).contains("gemm failed") && heard.get(0).contains("injected failure"), heard.get(0));
        g.gemv(1.0, small(), Vec.of(1, 1), 0.0, MutableVec.zeros(2));
        assertEquals(1, heard.size(), "one event per trip");
        int calls = f.calls;
        g.dot(Vec.of(1), Vec.of(1));
        assertEquals(calls, f.calls, "once tripped, native is not called");
    }

    @Test
    void aMissingLibraryIsAnErrorNotAnExceptionOfTheCaller() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        f.fault = Fake.Fault.LINKAGE;
        assertEquals(2.0, g.cholesky(small()).get(0, 0), 1e-15);
        assertTrue(g.tripped().contains("UnsatisfiedLinkError"), g.tripped());
    }

    @Test
    void nanFromFiniteInputsTripsAndJavaAnswers() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        f.fault = Fake.Fault.NAN;
        double d = g.dot(Vec.of(1, 2), Vec.of(3, 4));
        assertEquals(11.0, d);
        assertTrue(g.tripped().contains("NaN or infinity"), g.tripped());
        assertTrue(g.retest() != null, "the fake still diverges: the breaker stays");
        assertNotNull(g.tripped());
    }

    @Test
    void nanInTheInputIsNotADivergence() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        f.fault = Fake.Fault.NAN;
        assertTrue(Double.isNaN(g.dot(Vec.of(Double.NaN, 1), Vec.of(1, 1))));
        assertNull(g.tripped(), "NaN in, NaN out is the right answer");
    }

    @Test
    void everyOperationFallsBackAfterNativeNaN() {
        for (int op = 0; op < 3; op++) {
            Fake f = new Fake();
            GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
            f.fault = Fake.Fault.NAN;
            if (op == 0) {
                MutableMat c = MutableMat.zeros(2, 2);
                g.gemm(1.0, small(), small(), 0.0, c);
                assertArrayEquals(new double[] {20, 14, 14, 13}, c.asMat().toRowMajorArray());
            } else if (op == 1) {
                MutableVec y = MutableVec.of(new double[] {1, 1});
                g.gemv(1.0, small(), Vec.of(1, 1), 1.0, y);
                assertArrayEquals(new double[] {7, 6}, y.asVec().toArray());
            } else {
                MutableVec y = MutableVec.of(new double[] {1, 1});
                g.axpy(2.0, Vec.of(1, 2), y);
                assertArrayEquals(new double[] {3, 5}, y.asVec().toArray());
            }
            assertNotNull(g.tripped());
        }
    }

    @Test
    void wrongNumbersAreCaughtByTheCanaryNotByTheCall() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        f.fault = Fake.Fault.WRONG;
        String why = g.selfTest();
        assertNotNull(why);
        assertTrue(g.tripped().startsWith("self-test failed"), g.tripped());
        assertFalse(g.isNative());
    }

    @Test
    void retestClosesTheBreakerWhenTheFaultIsGone() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        f.fault = Fake.Fault.THROW;
        g.cholesky(small());
        assertNotNull(g.tripped());
        f.fault = Fake.Fault.NONE;
        assertNull(g.retest());
        assertNull(g.tripped());
        assertTrue(g.isNative());
    }

    @Test
    void shapesAreRefusedInJavaBeforeAnyNativeCall() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> g.gemm(1.0, Mat.ofRows(new double[] {1, 2}), small(), 0.0, MutableMat.zeros(1, 1)));
        assertTrue(e.getMessage().startsWith("gemm shapes"), e.getMessage());
        assertThrows(IllegalArgumentException.class, () -> g.gemv(1.0, small(), Vec.of(1), 0.0, MutableVec.zeros(2)));
        assertThrows(IllegalArgumentException.class, () -> g.dot(Vec.of(1), Vec.of(1, 2)));
        assertThrows(IllegalArgumentException.class, () -> g.axpy(1.0, Vec.of(1), MutableVec.zeros(2)));
        assertThrows(IllegalArgumentException.class, () -> g.cholesky(Mat.ofRows(new double[] {1, 2})));
        assertEquals(0, f.calls);
        assertNull(g.tripped());
    }

    @Test
    void aCallOverTheSizeBoundRunsOnJavaWithoutTripping() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 16);
        g.cholesky(small());
        assertEquals(0, f.calls);
        assertNull(g.tripped());
    }

    @Test
    void nonFiniteMatricesAreLeftToJavaWhichRefusesThem() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        Mat bad = Mat.ofRows(new double[] {1, Double.NaN}, new double[] {Double.NaN, 1});
        assertThrows(MathException.class, () -> g.cholesky(bad));
        assertThrows(MathException.class, () -> g.qr(bad));
        assertEquals(0, f.calls);
        assertNull(g.tripped());
    }

    @Test
    void aDomainRefusalIsConfirmedByJava() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        Mat notPd = Mat.ofRows(new double[] {1, 2}, new double[] {2, 1});
        f.fault = Fake.Fault.REFUSE;
        assertThrows(MathException.class, () -> g.cholesky(notPd));
        assertNull(g.tripped(), "Java refuses too: the native refusal was right");
        g.cholesky(small());                                    // native refuses a good matrix: Java answers, and the breaker trips
        assertNotNull(g.tripped());
        assertTrue(g.tripped().contains("native refused"), g.tripped());
    }

    @Test
    void aListenerThatThrowsDoesNotStopTheFallback() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        g.onTrip(r -> {
            throw new IllegalStateException("listener bug");
        });
        f.fault = Fake.Fault.THROW;
        assertEquals(2.0, g.cholesky(small()).get(0, 0), 1e-15);
    }

    @Test
    void aListenerAddedAfterTheTripHearsItAtOnce() {
        Fake f = new Fake();
        GuardedLinearAlgebra g = new GuardedLinearAlgebra(f, JAVA, 0);
        f.fault = Fake.Fault.THROW;
        g.dot(Vec.of(1), Vec.of(1));
        List<String> heard = new ArrayList<>();
        g.onTrip(heard::add);
        assertEquals(1, heard.size());
    }
}
