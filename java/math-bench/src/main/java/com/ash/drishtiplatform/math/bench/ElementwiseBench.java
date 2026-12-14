/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.bench;

import com.ash.drishtiplatform.math.simd.Elementwise;
import java.util.Random;
import java.util.concurrent.TimeUnit;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.Warmup;

/**
 * Element-wise kernels. Run once as is and once with {@code -jvmArgsAppend -XX:-UseSuperWord} (auto-vectorisation off) to measure what the JIT's
 * SIMD gives; the decision rule is a gain of 1.5 times or more before an explicit Vector API kernel is considered.
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(value = 2, jvmArgs = {"-Xmx1g"})
public class ElementwiseBench {
    @Param({"4096", "1048576"})
    public int n;

    private double[] a;
    private double[] b;
    private double[] out;

    /** Builds the arrays. */
    @Setup
    public void setup() {
        Random r = new Random(2);
        a = new double[n];
        b = new double[n];
        out = new double[n];
        for (int i = 0; i < n; i++) {
            a[i] = r.nextGaussian();
            b[i] = 1.0 + r.nextDouble();
        }
    }

    /** {@code Elementwise.add}. */
    @Benchmark
    public double[] add() {
        Elementwise.add(a, 0, b, 0, out, 0, n);
        return out;
    }

    /** {@code Elementwise.axpy} (two roundings). */
    @Benchmark
    public double[] axpy() {
        Elementwise.axpy(0.5, a, 0, out, 0, n);
        return out;
    }

    /** {@code Elementwise.div}. */
    @Benchmark
    public double[] div() {
        Elementwise.div(a, 0, b, 0, out, 0, n);
        return out;
    }

    /** {@code Elementwise.sqrt} of positive values. */
    @Benchmark
    public double[] sqrt() {
        Elementwise.sqrt(b, 0, out, 0, n);
        return out;
    }

    /** {@code Elementwise.exp}: a scalar {@code StrictMath} call per element. */
    @Benchmark
    public double[] exp() {
        Elementwise.exp(a, 0, out, 0, n);
        return out;
    }
}
