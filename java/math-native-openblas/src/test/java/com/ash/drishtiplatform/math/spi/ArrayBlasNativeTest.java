/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import org.junit.jupiter.api.Test;

/** The {@code double[]} seam on OpenBLAS: parity with the Java kernels, the input guards, the injected failures and the shared breaker. */
class ArrayBlasNativeTest {
    private static final ArrayBlas JAVA = DrishtiMath.javaArrayBlas();

    private static double[] fill(int n, int seed) {
        return ArrayCanary.fill(n, seed);
    }

    /** A native stand-in that delegates to Java unless told to throw or return wrong numbers. */
    static final class Fake implements ArrayBlas {
        enum Fault { NONE, THROW, NAN, WRONG }

        volatile Fault fault = Fault.NONE;

        @Override
        public String name() {
            return "fake";
        }

        @Override
        public boolean isNative() {
            return true;
        }

        @Override
        public void dgemm(boolean ta, boolean tb, int m, int n, int k, double alpha, double[] a, int aOff, int lda, double[] b, int bOff, int ldb, double beta,
                double[] c, int cOff, int ldc) {
            if (fault == Fault.THROW) {
                throw new UnsatisfiedLinkError("injected: library gone");
            }
            JAVA.dgemm(ta, tb, m, n, k, alpha, a, aOff, lda, b, bOff, ldb, beta, c, cOff, ldc);
            if (fault == Fault.NAN) {
                c[cOff] = Double.NaN;
            } else if (fault == Fault.WRONG) {
                c[cOff] += 1e-3;
            }
        }

        @Override
        public void dgemv(boolean t, int m, int n, double alpha, double[] a, int aOff, int lda, double[] x, int xOff, double beta, double[] y, int yOff) {
            if (fault == Fault.THROW) {
                throw new IllegalStateException("injected failure");
            }
            JAVA.dgemv(t, m, n, alpha, a, aOff, lda, x, xOff, beta, y, yOff);
        }

        @Override
        public double ddot(int n, double[] x, int xOff, double[] y, int yOff) {
            return fault == Fault.NAN ? Double.NaN : JAVA.ddot(n, x, xOff, y, yOff);
        }

        @Override
        public void daxpy(int n, double alpha, double[] x, int xOff, double[] y, int yOff) {
            JAVA.daxpy(n, alpha, x, xOff, y, yOff);
        }
    }

    private static GuardedLinearAlgebra breaker() {
        return new GuardedLinearAlgebra(DrishtiMath.javaLinearAlgebra(), DrishtiMath.javaLinearAlgebra(), 0);
    }

    @Test
    void aFailingNativeCallIsRedoneOnJavaTripsTheSharedBreakerAndKeepsTheCallersOutput() {
        Fake fake = new Fake();
        GuardedLinearAlgebra b = breaker();
        GuardedArrayBlas g = new GuardedArrayBlas(fake, JAVA, 0, b);
        double[] a = fill(12, 1);
        double[] x = fill(12, 2);
        double[] c0 = fill(9, 3);
        double[] want = c0.clone();
        JAVA.dgemm(false, false, 3, 3, 4, 1.0, a, 0, 3, x, 0, 4, 0.5, want, 0, 3);
        fake.fault = Fake.Fault.THROW;
        double[] c = c0.clone();
        g.dgemm(false, false, 3, 3, 4, 1.0, a, 0, 3, x, 0, 4, 0.5, c, 0, 3);
        assertEquals(java.util.Arrays.toString(want), java.util.Arrays.toString(c));
        assertNotNull(b.tripped());
        assertFalse(g.isNative());
        assertEquals("java", g.name());
    }

    @Test
    void aNaNFromFiniteInputsIsADivergence() {
        Fake fake = new Fake();
        GuardedLinearAlgebra b = breaker();
        GuardedArrayBlas g = new GuardedArrayBlas(fake, JAVA, 0, b);
        fake.fault = Fake.Fault.NAN;
        double[] c = new double[4];
        g.dgemm(false, false, 2, 2, 2, 1.0, new double[] {1, 2, 3, 4}, 0, 2, new double[] {1, 0, 0, 1}, 0, 2, 0.0, c, 0, 2);
        assertEquals(1.0, c[0], 0.0);
        assertTrue(b.tripped().contains("NaN or infinity"), b.tripped());
        assertEquals(7.0, g.ddot(2, new double[] {1, 2}, 0, new double[] {3, 2}, 0), 0.0);
    }

    @Test
    void aWrongAnswerIsCaughtByTheSelfTest() {
        Fake fake = new Fake();
        fake.fault = Fake.Fault.WRONG;
        GuardedLinearAlgebra b = breaker();
        GuardedArrayBlas g = new GuardedArrayBlas(fake, JAVA, 0, b);
        assertNotNull(g.selfTest());
        assertNotNull(b.tripped());
        GuardedArrayBlas ok = new GuardedArrayBlas(new Fake(), JAVA, 0, breaker());
        assertNull(ok.selfTest());
    }

    @Test
    void badArgumentsNeverReachTheNativeCode() {
        GuardedArrayBlas g = new GuardedArrayBlas(new Fake(), JAVA, 0, breaker());
        assertThrows(IllegalArgumentException.class, () -> g.dgemm(false, false, 3, 3, 3, 1, new double[4], 0, 3, new double[9], 0, 3, 0, new double[9], 0, 3));
        assertThrows(IllegalArgumentException.class, () -> g.ddot(-1, new double[1], 0, new double[1], 0));
        assertThrows(IllegalArgumentException.class, () -> g.daxpy(2, 1, new double[2], 1, new double[2], 0));
    }

    @Test
    void anOversizedCallRunsOnJavaWithoutTrippingTheBreaker() {
        Fake fake = new Fake();
        fake.fault = Fake.Fault.THROW;
        GuardedLinearAlgebra b = breaker();
        GuardedArrayBlas g = new GuardedArrayBlas(fake, JAVA, 8, b);       // 8 bytes: every call is too big
        double[] c = new double[4];
        g.dgemm(false, false, 2, 2, 2, 1.0, new double[] {1, 2, 3, 4}, 0, 2, new double[] {1, 0, 0, 1}, 0, 2, 0.0, c, 0, 2);
        assertNull(b.tripped());
        assertEquals(3.0, c[2], 0.0);
    }

    @Test
    void theBundledLibraryAgreesWithJavaAndSharesOneBreakerWithTheViewKernels() {
        assumeTrue(DrishtiMath.mode() == DrishtiMath.Mode.AUTO, "the java-only lane: every native is switched off");
        OpenBlasProvider p = new OpenBlasProvider();
        assumeTrue(p.arrayBlas() != null, () -> "OpenBLAS is not loaded here: " + p.nativeInfo().reason());
        ArrayBlas nb = p.arrayBlas();
        assertTrue(nb.isNative());
        assertEquals("openblas", nb.name());
        assertNull(ArrayCanary.selfTest(nb, JAVA));
        assertNull(p.health().state() == MathHealth.State.UP ? null : p.health().reasons().toString());
        assertNull(p.retest().state() == MathHealth.State.UP ? null : "not up after a retest");
    }
}
