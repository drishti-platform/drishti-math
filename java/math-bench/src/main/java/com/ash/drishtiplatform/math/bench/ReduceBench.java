/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.bench;

import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.memory.SpanReduce;
import com.ash.drishtiplatform.math.parallel.CancelToken;
import com.ash.drishtiplatform.math.parallel.ChunkPool;
import com.ash.drishtiplatform.math.parallel.ParallelReduce;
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
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Warmup;

/** Sum and dot: the serial functions against {@code ParallelReduce} on 1, 2, 8 and 24 threads, same bits (a check runs in setup). */
@State(Scope.Benchmark)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 2)
@Measurement(iterations = 5, time = 2)
@Fork(value = 2, jvmArgs = {"-Xmx2g"})
public class ReduceBench {
    @Param({"1000000", "16000000"})
    public int n;
    @Param({"1", "2", "8", "24"})
    public int threads;

    private Vec x;
    private Vec y;
    private Span sx;
    private Span sy;
    private ChunkPool pool;

    /** Builds the data and proves the parallel sum equals the serial sum bit for bit before anything is timed. */
    @Setup
    public void setup() {
        Random r = new Random(1);
        double[] a = new double[n];
        double[] b = new double[n];
        for (int i = 0; i < n; i++) {
            a[i] = r.nextGaussian();
            b[i] = r.nextGaussian();
        }
        x = Vec.of(a);
        y = Vec.of(b);
        sx = Span.of(x);
        sy = Span.of(y);
        pool = ChunkPool.create(threads);
        if (Double.doubleToRawLongBits(Reduce.sum(x)) != Double.doubleToRawLongBits(ParallelReduce.sum(sx, pool, CancelToken.none()))) {
            throw new IllegalStateException("parallel sum differs from the serial sum");
        }
    }

    /** Closes the pool. */
    @TearDown
    public void tearDown() {
        pool.close();
    }

    /** Serial {@code Reduce.sum}. */
    @Benchmark
    public double sumSerial() {
        return Reduce.sum(x);
    }

    /** Serial {@code SpanReduce.sum}. */
    @Benchmark
    public double sumSpanSerial() {
        return SpanReduce.sum(sx);
    }

    /** {@code ParallelReduce.sum} on {@code threads} threads. */
    @Benchmark
    public double sumParallel() {
        return ParallelReduce.sum(sx, pool, CancelToken.none());
    }

    /** Serial {@code Reduce.dot}. */
    @Benchmark
    public double dotSerial() {
        return Reduce.dot(x, y);
    }

    /** {@code ParallelReduce.dot} on {@code threads} threads. */
    @Benchmark
    public double dotParallel() {
        return ParallelReduce.dot(sx, sy, pool, CancelToken.none());
    }
}
