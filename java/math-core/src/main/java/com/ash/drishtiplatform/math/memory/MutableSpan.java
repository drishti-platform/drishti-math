/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.memory;

import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import java.util.Arrays;

/** The writable counterpart of {@link Span}, a type of its own so that a read-only span can never be written through. */
public final class MutableSpan {
    private final MutableVec[] chunks;
    private final long[] start;
    private final Span view;

    MutableSpan(Lease lease, MutableVec[] chunks) {
        this.chunks = chunks;
        this.start = new long[chunks.length + 1];
        Vec[] ro = new Vec[chunks.length];
        for (int i = 0; i < chunks.length; i++) {
            start[i + 1] = start[i] + chunks[i].length();
            ro[i] = chunks[i].asVec();
        }
        this.view = Span.of(lease, ro);
    }

    /** A span of writable heap arrays, one chunk each, valid for ever (no lease). */
    public static MutableSpan ofArrays(double[]... arrays) {
        MutableVec[] v = new MutableVec[arrays.length];
        for (int i = 0; i < v.length; i++) {
            v[i] = MutableVec.of(arrays[i]);
        }
        return new MutableSpan(null, v);
    }

    /** Number of values. */
    public long length() {
        return start[chunks.length];
    }

    /** A read-only span of the same storage and lease. */
    public Span asSpan() {
        return view;
    }

    /** Value {@code i}. */
    public double get(long i) {
        return view.get(i);
    }

    /** Sets value {@code i}. */
    public void set(long i, double value) {
        if (view.lease() != null) {
            view.lease().requireOpen();
        }
        if (i < 0 || i >= length()) {
            throw new IndexOutOfBoundsException("index " + i + " of " + length());
        }
        int p = Arrays.binarySearch(start, 0, chunks.length + 1, i);
        int c = p >= 0 ? p : -p - 2;
        chunks[c].set((int) (i - start[c]), value);
    }

    /** Copies {@code n} values of {@code src} from {@code from} to this span at {@code at}, across chunk borders. */
    public void write(long at, double[] src, int from, int n) {
        if (at < 0 || n < 0 || at + n > length()) {
            throw new IndexOutOfBoundsException("write " + at + "+" + n + " of " + length());
        }
        for (int k = 0; k < n; k++) {
            set(at + k, src[from + k]);
        }
    }

    /** Sets every value. */
    public void fill(double value) {
        for (long i = 0; i < length(); i++) {
            set(i, value);
        }
    }
}
