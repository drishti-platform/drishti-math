/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Consumer;
import java.util.function.Function;

/**
 * A native {@link LinearAlgebra} behind its guards, with the pure-Java kernels as the answer to anything that goes wrong. The guards:
 *
 * <ul>
 *   <li><b>Input guards</b>: shapes are checked in Java, with the messages of the Java kernels, before any native call (a bad argument must never
 *       reach native code, where a fault would end the JVM); sizes are computed in {@code long};
 *   <li><b>Non-finite input</b>: factorisations of a matrix holding a NaN or an infinity run on Java, which defines what is refused;
 *   <li><b>Size bound</b>: a call whose operands pass {@code maxCallBytes} runs on Java (native copies stay bounded);
 *   <li><b>Per-call fallback</b>: any {@link Throwable} from the native call (a link error, an out-of-memory) redoes that call on Java from the
 *       caller's original output and trips the breaker;
 *   <li><b>Divergence</b>: a NaN or an infinity in the native result where the inputs had none redoes the call on Java and trips the breaker; a
 *       domain refusal ("not positive definite") is confirmed by Java, which has the last word;
 *   <li><b>Circuit breaker</b>: once tripped, every later call runs on Java until {@link #retest()} passes; listeners hear it once;
 *   <li><b>Canary</b>: {@link #selfTest()} at start and on a schedule compares the native kernels with Java ({@link Parity}); a failure trips it.
 * </ul>
 */
public final class GuardedLinearAlgebra implements LinearAlgebra {
    private final LinearAlgebra primary;
    private final LinearAlgebra fallback;
    private final long maxCallBytes;
    private final List<Consumer<String>> listeners = new CopyOnWriteArrayList<>();
    private volatile String tripped;

    /**
     * @param primary      the native implementation
     * @param fallback     the pure-Java implementation
     * @param maxCallBytes the most operand bytes one native call may take (larger: Java); 0 for no bound
     */
    public GuardedLinearAlgebra(LinearAlgebra primary, LinearAlgebra fallback, long maxCallBytes) {
        this.primary = primary;
        this.fallback = fallback;
        this.maxCallBytes = maxCallBytes;
    }

    /** Why the breaker tripped, or null while native serves. */
    public String tripped() {
        return tripped;
    }

    /** Told once, with the reason, when the breaker trips (at once when it already has). */
    public void onTrip(Consumer<String> listener) {
        listeners.add(listener);
        String t = tripped;
        if (t != null) {
            listener.accept(t);
        }
    }

    /** Switches to Java until a retest passes (once; the first reason stays). */
    public void trip(String reason) {
        synchronized (this) {
            if (tripped != null) {
                return;
            }
            tripped = reason;
        }
        for (Consumer<String> l : listeners) {
            try {
                l.accept(reason);
            } catch (RuntimeException e) {
                // a listener's failure never stops the fallback
            }
        }
    }

    /** The self-test against Java (start and the schedule): null when it passes; else the breaker trips and the reason is returned. */
    public String selfTest() {
        if (tripped != null) {
            return tripped;
        }
        String r = canary();
        if (r != null) {
            trip("self-test failed: " + r);
        }
        return r;
    }

    /** The self-test again, whatever the breaker says: null when it passes and the breaker closes; else why not, and the breaker stays as it was. */
    public synchronized String retest() {
        String r = canary();
        if (r == null) {
            tripped = null;
        }
        return r;
    }

    private String canary() {
        try {
            String r = Parity.compare(primary, fallback, 20260101L, 24);
            return r != null ? r : Parity.compare(primary, fallback, 20260102L, 7);
        } catch (Throwable t) {
            return "the self-test threw " + t;
        }
    }

    @Override
    public String name() {
        return tripped == null ? primary.name() : fallback.name();
    }

    @Override
    public boolean isNative() {
        return tripped == null && primary.isNative();
    }

    @Override
    public void gemm(double alpha, Mat a, Mat b, double beta, MutableMat c) {
        int m = a.rows();
        int k = a.cols();
        int n = b.cols();
        if (b.rows() != k || c.rows() != m || c.cols() != n) {
            throw new IllegalArgumentException("gemm shapes: A is " + m + " x " + k + ", B is " + b.rows() + " x " + n + ", C is " + c.rows() + " x " + c.cols());
        }
        if (useJava(8L * ((long) m * k + (long) k * n + (long) m * n))) {
            fallback.gemm(alpha, a, b, beta, c);
            return;
        }
        double[] keep = beta == 0.0 ? null : Packing.colMajor(c);
        try {
            primary.gemm(alpha, a, b, beta, c);
            if (!Packing.finite(c.asMat()) && Packing.finite(a) && Packing.finite(b) && (keep == null || Packing.finite(keep))
                    && Double.isFinite(alpha) && Double.isFinite(beta)) {
                throw new Divergence("gemm gave NaN or infinity from finite inputs");
            }
        } catch (Throwable t) {
            failed("gemm", t);
            if (keep != null) {
                Packing.store(keep, c);
            }
            fallback.gemm(alpha, a, b, beta, c);
        }
    }

    @Override
    public void gemv(double alpha, Mat a, Vec x, double beta, MutableVec y) {
        if (a.cols() != x.length() || a.rows() != y.length()) {
            throw new IllegalArgumentException("gemv shapes: A is " + a.rows() + " x " + a.cols() + ", x has " + x.length() + ", y has " + y.length());
        }
        if (useJava(8L * ((long) a.rows() * a.cols() + x.length() + y.length()))) {
            fallback.gemv(alpha, a, x, beta, y);
            return;
        }
        double[] keep = beta == 0.0 ? null : y.asVec().toArray();
        try {
            primary.gemv(alpha, a, x, beta, y);
            if (!Packing.finite(y.asVec()) && Packing.finite(a) && Packing.finite(x) && (keep == null || Packing.finite(keep))
                    && Double.isFinite(alpha) && Double.isFinite(beta)) {
                throw new Divergence("gemv gave NaN or infinity from finite inputs");
            }
        } catch (Throwable t) {
            failed("gemv", t);
            if (keep != null) {
                Packing.store(keep, y);
            }
            fallback.gemv(alpha, a, x, beta, y);
        }
    }

    @Override
    public double dot(Vec x, Vec y) {
        if (x.length() != y.length()) {
            throw new IllegalArgumentException("the vectors differ in length: " + x.length() + " and " + y.length());
        }
        if (useJava(16L * x.length())) {
            return fallback.dot(x, y);
        }
        try {
            double d = primary.dot(x, y);
            if (!Double.isFinite(d) && Packing.finite(x) && Packing.finite(y)) {
                throw new Divergence("dot gave NaN or infinity from finite inputs");
            }
            return d;
        } catch (Throwable t) {
            failed("dot", t);
            return fallback.dot(x, y);
        }
    }

    @Override
    public void axpy(double alpha, Vec x, MutableVec y) {
        if (x.length() != y.length()) {
            throw new IllegalArgumentException("the vectors differ in length: " + x.length() + " and " + y.length());
        }
        if (useJava(16L * x.length())) {
            fallback.axpy(alpha, x, y);
            return;
        }
        double[] keep = y.asVec().toArray();
        try {
            primary.axpy(alpha, x, y);
            if (!Packing.finite(y.asVec()) && Packing.finite(x) && Packing.finite(keep) && Double.isFinite(alpha)) {
                throw new Divergence("axpy gave NaN or infinity from finite inputs");
            }
        } catch (Throwable t) {
            failed("axpy", t);
            Packing.store(keep, y);
            fallback.axpy(alpha, x, y);
        }
    }

    @Override
    public Mat cholesky(Mat a) {
        square(a);
        return factor("cholesky", a, a.rows(), a.cols(), f -> f.cholesky(a), r -> Packing.finite(r));
    }

    @Override
    public LuFactors lu(Mat a) {
        square(a);
        return factor("lu", a, a.rows(), a.cols(), f -> f.lu(a), r -> Packing.finite(r.packed()));
    }

    @Override
    public QrFactors qr(Mat a) {
        return factor("qr", a, a.rows(), a.cols(), f -> f.qr(a), r -> Packing.finite(r.q()) && Packing.finite(r.r()));
    }

    @Override
    public EigenFactors symmetricEigen(Mat a) {
        square(a);
        return factor("eigen", a, a.rows(), a.cols(), f -> f.symmetricEigen(a), r -> Packing.finite(r.values()) && Packing.finite(r.vectors()));
    }

    @Override
    public SvdFactors svd(Mat a) {
        return factor("svd", a, a.rows(), a.cols(), f -> f.svd(a),
                r -> Packing.finite(r.values()) && Packing.finite(r.u()) && Packing.finite(r.v()));
    }

    private <T> T factor(String call, Mat a, int rows, int cols, Function<LinearAlgebra, T> op, java.util.function.Predicate<T> finiteResult) {
        if (useJava(24L * rows * cols) || !Packing.finite(a)) {
            return op.apply(fallback);
        }
        try {
            T r = op.apply(primary);
            if (!finiteResult.test(r)) {
                throw new Divergence(call + " gave NaN or infinity from a finite matrix");
            }
            return r;
        } catch (IllegalArgumentException e) {
            throw e;
        } catch (MathException e) {
            T r = op.apply(fallback);                       // Java has the last word on what is refused: if it accepts, native was wrong
            trip(call + ": native refused a matrix that Java accepts (" + e.getMessage() + ")");
            return r;
        } catch (Throwable t) {
            failed(call, t);
            return op.apply(fallback);
        }
    }

    private static void square(Mat a) {
        if (a.rows() != a.cols()) {
            throw new IllegalArgumentException("the matrix must be square, it is " + a.rows() + " x " + a.cols());
        }
    }

    private boolean useJava(long bytes) {
        return tripped != null || maxCallBytes > 0 && bytes > maxCallBytes;
    }

    /** Any throwable of a native call, even an out-of-memory or a link error: the breaker trips and Java redoes the call. */
    private void failed(String call, Throwable t) {
        trip(call + " failed: " + t);
    }

    /** Native output that cannot be right (NaN or infinity from finite inputs). */
    static final class Divergence extends RuntimeException {
        private static final long serialVersionUID = 1L;

        Divergence(String m) {
            super(m);
        }
    }
}
