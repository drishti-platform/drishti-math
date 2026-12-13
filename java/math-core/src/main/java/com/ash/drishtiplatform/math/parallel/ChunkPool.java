/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.parallel;

import com.ash.drishtiplatform.math.core.MathException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * A bounded set of worker threads that the host creates, sizes and closes. Nothing in drishti-math starts a thread on its own: a parallel
 * call without a pool does not exist, and {@link #serial()} (one thread, the caller) is the default shape.
 *
 * <p>A pool of {@code threads} runs a call on the calling thread plus {@code threads - 1} pool threads, so {@code threads} is the total
 * parallelism and {@code ChunkPool.create(1)} starts no thread. Workers take fixed-size segments of the input from a shared counter; the
 * number of threads changes only the speed, never the result. A pool may serve several callers at once; a call made from one of the pool's
 * own threads is refused (it could wait for itself). Close the pool when done: its threads are named {@code drishti-math-chunk-N} and are
 * not daemons, so an unclosed pool keeps the process alive.
 */
public final class ChunkPool implements AutoCloseable {
    /** The largest pool: a guard against a mistyped size, not a tuned limit. */
    public static final int MAX_THREADS = 256;

    private static final AtomicInteger IDS = new AtomicInteger();

    private final int threads;
    private final ThreadPoolExecutor executor;
    private volatile boolean closed;

    private ChunkPool(int threads) {
        this.threads = threads;
        if (threads > 1) {
            int id = IDS.incrementAndGet();
            AtomicInteger n = new AtomicInteger();
            this.executor = (ThreadPoolExecutor) Executors.newFixedThreadPool(threads - 1,
                    r -> new ChunkThread(r, "drishti-math-chunk-" + id + "." + n.incrementAndGet()));
        } else {
            this.executor = null;
        }
    }

    /** A pool of {@code threads} in total (the caller counts as one), 1 to {@value #MAX_THREADS}. */
    public static ChunkPool create(int threads) {
        if (threads < 1 || threads > MAX_THREADS) {
            throw new IllegalArgumentException("threads must be 1.." + MAX_THREADS + ": " + threads);
        }
        return new ChunkPool(threads);
    }

    /** A pool of one: every call runs on the calling thread. */
    public static ChunkPool serial() {
        return new ChunkPool(1);
    }

    /** The total parallelism of a call, the calling thread included. */
    public int threads() {
        return threads;
    }

    /** Stops the pool threads after the calls in flight end. Safe to call twice. */
    @Override
    public void close() {
        closed = true;
        if (executor != null) {
            executor.shutdown();
        }
    }

    /** What one worker does: take work until none is left or {@code stop} is set. */
    interface Worker {
        void run(int index, java.util.function.BooleanSupplier stop) throws Exception;
    }

    private static final class ChunkThread extends Thread {
        ChunkThread(Runnable r, String name) {
            super(r, name);
        }
    }

    /**
     * Runs {@code worker} on the calling thread and on {@code threads - 1} pool threads, waits for all, and rethrows the first failure. A failure
     * or a cancel sets the stop flag the other workers see. The calling thread's interrupt stops the call with {@link CancelledException}.
     */
    void runAll(CancelToken token, Worker worker) {
        if (closed) {
            throw new IllegalStateException("the ChunkPool is closed");
        }
        if (Thread.currentThread() instanceof ChunkThread) {
            throw new IllegalStateException("a parallel call from a ChunkPool thread could wait for itself");
        }
        token.throwIfCancelled();
        AtomicReference<Throwable> failure = new AtomicReference<>();
        java.util.function.BooleanSupplier stop = () -> failure.get() != null || token.isCancelled();
        CountDownLatch done = new CountDownLatch(threads - 1);
        for (int i = 1; i < threads; i++) {
            int index = i;
            executor.execute(() -> {
                try {
                    worker.run(index, stop);
                } catch (Throwable t) {
                    failure.compareAndSet(null, t);
                } finally {
                    done.countDown();
                }
            });
        }
        try {
            worker.run(0, stop);
        } catch (Throwable t) {
            failure.compareAndSet(null, t);
        }
        boolean interrupted = false;
        while (true) {
            try {
                done.await();
                break;
            } catch (InterruptedException e) {
                interrupted = true;
                failure.compareAndSet(null, new CancelledException("the calling thread was interrupted"));
            }
        }
        if (interrupted) {
            Thread.currentThread().interrupt();
        }
        Throwable t = failure.get();
        if (t == null) {
            token.throwIfCancelled();
            return;
        }
        if (t instanceof RuntimeException r) {
            throw r;
        }
        if (t instanceof Error e) {
            throw e;
        }
        throw new MathException("a parallel worker failed: " + t);
    }
}
