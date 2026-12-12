/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.memory;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathHealth;
import com.ash.drishtiplatform.math.core.MutableVec;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * The scratch memory of a computation: results and temporaries come from here, never from one allocation per call. A workspace has a byte
 * cap. Requests are served from off-heap slabs (direct buffers, in chunks of at most {@code chunkDoubles} values, rounded up to a power of
 * two so that closed scratch is pooled and reused); when the cap would be exceeded the request spills to a mapped file in the folder the host
 * named, up to a spill cap, and when there is no spill folder or the spill cap is reached the request is refused in words. The library never
 * chooses a folder itself (never {@code /tmp}): the host names it, for Drishti the data tmp folder.
 *
 * <p>Heap use is a few small objects per scratch. The off-heap total of in-memory scratch plus pooled slabs never exceeds the cap. Slabs are
 * zero-filled when handed out. Thread-safe: allocation and release are synchronized, the returned spans are not shared.
 */
public final class Workspace implements AutoCloseable {
    private static final int MIN_SLAB = 1024;
    private static final String PREFIX = "drishti_math_scratch_";

    /**
     * The limits of a workspace.
     *
     * @param capBytes      off-heap bytes in memory (scratch in use plus pooled slabs)
     * @param spillDir      the folder for spill files, or {@code null} to refuse above the cap
     * @param spillCapBytes bytes that may be spilled at one time (0 when there is no spill folder)
     * @param chunkDoubles  the largest chunk of one scratch, in values
     */
    public record Options(long capBytes, Path spillDir, long spillCapBytes, int chunkDoubles) {
        /** Checks the values. */
        public Options {
            if (capBytes < 0 || spillCapBytes < 0 || chunkDoubles < 1) {
                throw new IllegalArgumentException("a workspace needs a non-negative cap and spill cap and a positive chunk length");
            }
        }

        /** A workspace that never spills. */
        public static Options inMemory(long capBytes) {
            return new Options(capBytes, null, 0, MappedFile.DEFAULT_CHUNK_DOUBLES);
        }

        /** A workspace that spills to {@code spillDir} up to {@code spillCapBytes}. */
        public static Options withSpill(long capBytes, Path spillDir, long spillCapBytes) {
            return new Options(capBytes, spillDir, spillCapBytes, MappedFile.DEFAULT_CHUNK_DOUBLES);
        }

        /** The same limits with another chunk length. */
        public Options withChunkDoubles(int chunk) {
            return new Options(capBytes, spillDir, spillCapBytes, chunk);
        }
    }

    /** A block of scratch values: a writable span with a lease; closing it returns the memory to the workspace. */
    public final class Scratch implements AutoCloseable {
        private final MutableSpan span;
        private final Lease lease;
        private final boolean spilled;
        private final long bytes;

        private Scratch(MutableSpan span, Lease lease, boolean spilled, long bytes) {
            this.span = span;
            this.lease = lease;
            this.spilled = spilled;
            this.bytes = bytes;
        }

        /** The values (zero-filled when handed out). */
        public MutableSpan span() {
            return span;
        }

        /** Number of values. */
        public long length() {
            return span.length();
        }

        /** True when the values live in a spill file, not in memory. */
        public boolean spilled() {
            return spilled;
        }

        /** Bytes this scratch holds against the cap or the spill cap. */
        public long bytes() {
            return bytes;
        }

        /** Releases the scratch: the span's lease closes, so later access throws. */
        @Override
        public void close() {
            lease.close();
        }
    }

    private final Options options;
    private final Map<Integer, Deque<DoubleBuffer>> pool = new HashMap<>();
    private final List<Scratch> open = new ArrayList<>();
    private long usedBytes;
    private long pooledBytes;
    private long peakBytes;
    private long spilledBytes;
    private long spillCount;
    private long fileCounter;
    private boolean closed;
    private final List<String> problems = new ArrayList<>();

    /** A workspace with the given limits. */
    public Workspace(Options options) {
        this.options = options;
    }

    /** Off-heap bytes in scratch that is open now. */
    public synchronized long usedBytes() {
        return usedBytes;
    }

    /** The highest {@link #usedBytes()} so far. */
    public synchronized long peakBytes() {
        return peakBytes;
    }

    /** Bytes in spill files that are open now. */
    public synchronized long spilledBytes() {
        return spilledBytes;
    }

    /** How many scratches have been spilled since the workspace was made. */
    public synchronized long spillCount() {
        return spillCount;
    }

    /** The limits. */
    public Options options() {
        return options;
    }

    /** UP; DEGRADED with the reason while a scratch is spilled or a spill file could not be removed; DOWN once closed. Never throws. */
    public synchronized MathHealth health() {
        if (closed) {
            return MathHealth.down("the workspace is closed");
        }
        List<String> why = new ArrayList<>(problems);
        if (spilledBytes > 0) {
            why.add(spilledBytes + " bytes of scratch are spilled to " + options.spillDir() + " (the in-memory cap is " + options.capBytes() + " bytes)");
        }
        return why.isEmpty() ? MathHealth.up() : new MathHealth(MathHealth.State.DEGRADED, why, java.time.Instant.now());
    }

    /**
     * Hands out {@code doubles} zero values: in memory when they fit under the cap, else in a spill file, else refused with a
     * {@link MathException} that says which limit was reached.
     */
    public synchronized Scratch allocate(long doubles) {
        if (closed) {
            throw new MathException("the workspace is closed");
        }
        if (doubles < 0) {
            throw new IllegalArgumentException("length must not be negative: " + doubles);
        }
        List<Integer> plan = plan(doubles);
        long need = 0;
        for (int c : plan) {
            need += (long) c * 8;
        }
        if (usedBytes + pooledBytes + need > options.capBytes() && usedBytes + need <= options.capBytes()) {
            pool.clear();
            pooledBytes = 0;
        }
        if (usedBytes + need <= options.capBytes()) {
            return inMemory(plan, need, doubles);
        }
        long bytes = doubles * 8;
        if (options.spillDir() == null) {
            throw new MathException("the workspace cap of " + options.capBytes() + " bytes is reached (" + usedBytes + " in use, " + bytes
                    + " requested) and no spill folder is configured: ask for less, or name a folder for spill files");
        }
        if (spilledBytes + bytes > options.spillCapBytes()) {
            throw new MathException("the workspace cap of " + options.capBytes() + " bytes is reached and the spill cap of " + options.spillCapBytes()
                    + " bytes would be exceeded (" + spilledBytes + " spilled, " + bytes + " requested)");
        }
        return spill(doubles, bytes);
    }

    private List<Integer> plan(long doubles) {
        List<Integer> plan = new ArrayList<>();
        long left = doubles;
        while (left > 0) {
            if (left >= options.chunkDoubles()) {
                plan.add(options.chunkDoubles());
                left -= options.chunkDoubles();
            } else {
                long slab = Math.max(MIN_SLAB, Long.highestOneBit(left) == left ? left : Long.highestOneBit(left) << 1);
                plan.add((int) Math.min(slab, options.chunkDoubles()));
                left = 0;
            }
        }
        return plan;
    }

    private Scratch inMemory(List<Integer> plan, long need, long doubles) {
        Lease lease = Lease.open("a workspace scratch of " + need + " bytes");
        MutableVec[] chunks = new MutableVec[plan.size()];
        List<DoubleBuffer> slabs = new ArrayList<>();
        long visible = doubles;
        for (int i = 0; i < chunks.length; i++) {
            int cap = plan.get(i);
            Deque<DoubleBuffer> q = pool.get(cap);
            DoubleBuffer d = q == null ? null : q.poll();
            if (d != null) {
                pooledBytes -= (long) cap * 8;
                zero(d);
            } else {
                d = ByteBuffer.allocateDirect(cap * 8).order(ByteOrder.nativeOrder()).asDoubleBuffer();
            }
            slabs.add(d);
            DoubleBuffer view = d.duplicate();
            view.limit((int) Math.min(cap, visible));
            visible -= view.limit();
            chunks[i] = MutableVec.of(view);
        }
        usedBytes += need;
        peakBytes = Math.max(peakBytes, usedBytes);
        Scratch s = new Scratch(new MutableSpan(lease, chunks), lease, false, need);
        open.add(s);
        lease.onClose(() -> release(s, slabs));
        return s;
    }

    private void zero(DoubleBuffer d) {
        double[] z = new double[Math.min(4096, d.capacity())];
        for (int i = 0; i < d.capacity(); i += z.length) {
            d.put(i, z, 0, Math.min(z.length, d.capacity() - i));
        }
    }

    private synchronized void release(Scratch s, List<DoubleBuffer> slabs) {
        open.remove(s);
        usedBytes -= s.bytes;
        if (!closed) {
            for (DoubleBuffer d : slabs) {
                long b = (long) d.capacity() * 8;
                if (usedBytes + pooledBytes + b <= options.capBytes()) {
                    pool.computeIfAbsent(d.capacity(), k -> new ArrayDeque<>()).push(d);
                    pooledBytes += b;
                }
            }
        }
    }

    private Scratch spill(long doubles, long bytes) {
        Path file = options.spillDir().resolve(PREFIX + ProcessHandle.current().pid() + "_" + (fileCounter++) + ".bin");
        try {
            Files.createDirectories(options.spillDir());
        } catch (IOException e) {
            throw new MathException("could not make the spill folder " + options.spillDir() + ": " + e.getMessage());
        }
        MappedFile f = MappedFile.create(file, doubles, ByteOrder.nativeOrder(), options.chunkDoubles());
        spilledBytes += bytes;
        spillCount++;
        Scratch s = new Scratch(f.mutableSpan(), f.lease(), true, bytes);
        open.add(s);
        f.lease().onClose(() -> removeSpill(s, f, file));
        return s;
    }

    private synchronized void removeSpill(Scratch s, MappedFile f, Path file) {
        open.remove(s);
        spilledBytes -= s.bytes;
        try {
            f.closeChannel();
            Files.deleteIfExists(file);
        } catch (IOException | MathException e) {
            file.toFile().deleteOnExit();
            problems.add("could not remove the spill file " + file + " now (" + e.getMessage() + "); it is removed when the process ends");
        }
    }

    /** Closes every open scratch, drops the pooled slabs and removes the spill files. The workspace cannot be used afterwards. */
    @Override
    public void close() {
        List<Scratch> left;
        synchronized (this) {
            if (closed) {
                return;
            }
            left = new ArrayList<>(open);
        }
        for (Scratch s : left) {
            s.close();
        }
        synchronized (this) {
            closed = true;
            pool.clear();
            pooledBytes = 0;
        }
    }
}
