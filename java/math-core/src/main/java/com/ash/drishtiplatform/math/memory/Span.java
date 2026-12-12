/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.memory;

import com.ash.drishtiplatform.math.core.Vec;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * A read-only sequence of float64 values addressed by a {@code long} index, made of chunks, each chunk one {@link Vec}. A chunk is at most
 * 2^31 - 1 values (a {@code ByteBuffer} cannot hold more), so a span is how data above 2 GiB, or a column of several Arrow record batches,
 * is seen as one sequence. A span copies nothing and keeps nothing; its optional {@link Lease} is checked on every access.
 *
 * <p>Element {@code i} lives in the chunk whose start is the largest one not above {@code i} (binary search, O(log chunks)); sequential
 * readers use {@link #read(long, double[], int, int)}, which crosses chunk borders without a per-element search.
 */
public final class Span {
    private final Vec[] chunks;
    private final long[] start;
    private final Lease lease;

    private Span(Vec[] chunks, Lease lease) {
        this.chunks = chunks;
        this.start = new long[chunks.length + 1];
        for (int i = 0; i < chunks.length; i++) {
            start[i + 1] = start[i] + chunks[i].length();
        }
        this.lease = lease;
    }

    /** A span of the given chunks (empty chunks are dropped), valid for ever (no lease). */
    public static Span of(Vec... chunks) {
        return of(null, chunks);
    }

    /** A span of the given chunks whose every access checks {@code lease}. */
    public static Span of(Lease lease, Vec... chunks) {
        List<Vec> keep = new ArrayList<>();
        for (Vec c : chunks) {
            if (c.length() > 0) {
                keep.add(c);
            }
        }
        return new Span(keep.toArray(new Vec[0]), lease);
    }

    /** A span of heap arrays, one chunk each. */
    public static Span ofArrays(double[]... arrays) {
        Vec[] v = new Vec[arrays.length];
        for (int i = 0; i < v.length; i++) {
            v[i] = Vec.of(arrays[i]);
        }
        return of(v);
    }

    private void check() {
        if (lease != null) {
            lease.requireOpen();
        }
    }

    /** Number of values. */
    public long length() {
        return start[chunks.length];
    }

    /** Number of chunks. */
    public int chunkCount() {
        return chunks.length;
    }

    /** The lease checked by this span, or {@code null}. */
    public Lease lease() {
        return lease;
    }

    /** Chunk {@code i} as a view; it is valid only while the lease is open and must not be kept after the call that received the span. */
    public Vec chunk(int i) {
        check();
        return chunks[i];
    }

    /** Index of the first value of chunk {@code i} (and {@link #length()} for {@code i == chunkCount()}). */
    public long chunkStart(int i) {
        return start[i];
    }

    /** Value {@code i}. */
    public double get(long i) {
        check();
        if (i < 0 || i >= length()) {
            throw new IndexOutOfBoundsException("index " + i + " of " + length());
        }
        int c = chunkOf(i);
        return chunks[c].get((int) (i - start[c]));
    }

    private int chunkOf(long i) {
        int p = Arrays.binarySearch(start, 0, chunks.length + 1, i);
        return p >= 0 ? p : -p - 2;
    }

    /** Copies {@code n} values from {@code from} into {@code dst} at {@code at}, across chunk borders. */
    public void read(long from, double[] dst, int at, int n) {
        check();
        if (from < 0 || n < 0 || from + n > length()) {
            throw new IndexOutOfBoundsException("read " + from + "+" + n + " of " + length());
        }
        if (n == 0) {
            return;
        }
        int c = chunkOf(from);
        int done = 0;
        while (done < n) {
            long off = from + done - start[c];
            int take = (int) Math.min(n - done, chunks[c].length() - off);
            chunks[c].read((int) off, dst, at + done, take);
            done += take;
            c++;
        }
    }

    /** The values {@code from} (inclusive) to {@code to} (exclusive) as a span of slices of the same chunks, sharing the lease. */
    public Span slice(long from, long to) {
        if (from < 0 || to > length() || from > to) {
            throw new IndexOutOfBoundsException("slice " + from + ".." + to + " of " + length());
        }
        List<Vec> out = new ArrayList<>();
        for (int c = 0; c < chunks.length; c++) {
            long lo = Math.max(from, start[c]);
            long hi = Math.min(to, start[c + 1]);
            if (lo < hi) {
                out.add(chunks[c].slice((int) (lo - start[c]), (int) (hi - start[c])));
            }
        }
        return new Span(out.toArray(new Vec[0]), lease);
    }

    /** A copy of {@code n} values from {@code from} as a new heap array. */
    public double[] toArray(long from, int n) {
        double[] r = new double[n];
        read(from, r, 0, n);
        return r;
    }
}
