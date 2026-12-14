/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import java.nio.ByteBuffer;
import java.nio.DoubleBuffer;

/**
 * A read-only view of {@code length} float64 values: element {@code i} is at {@code offset + i * stride} of the storage. It wraps, without
 * copying, a heap {@code double[]}, a {@code DoubleBuffer} or a {@code ByteBuffer} (heap, direct or mapped). A view is never written
 * through; {@link MutableVec} is the writable type. A view keeps no data of its own and is valid as long as its storage is.
 */
public final class Vec {
    final Buf buf;
    final int offset;
    final int length;
    final int stride;

    Vec(Buf buf, int offset, int length, int stride) {
        if (length < 0) {
            throw new IllegalArgumentException("length must not be negative: " + length);
        }
        if (length > 0) {
            long last = (long) offset + (long) (length - 1) * stride;
            if (offset < 0 || last < 0 || Math.max(offset, last) >= buf.capacity()) {
                throw new IllegalArgumentException("the view (offset " + offset + ", length " + length + ", stride " + stride
                        + ") does not fit its storage of " + buf.capacity() + " values");
            }
        }
        this.buf = buf;
        this.offset = offset;
        this.length = length;
        this.stride = stride;
    }

    /** A view of a whole heap array. */
    public static Vec of(double... values) {
        return new Vec(new Buf(values), 0, values.length, 1);
    }

    /** A view of a part of a heap array with a stride. */
    public static Vec of(double[] values, int offset, int length, int stride) {
        return new Vec(new Buf(values), offset, length, stride);
    }

    /** A view of the remaining values of a buffer (from its position to its limit); the buffer's own position is not moved. */
    public static Vec of(DoubleBuffer buffer) {
        DoubleBuffer d = buffer.duplicate();
        return new Vec(new Buf(d), d.position(), d.remaining(), 1);
    }

    /** A view of the remaining bytes of a buffer read as float64 in the buffer's byte order. */
    public static Vec ofBytes(ByteBuffer bytes) {
        return of(bytes.duplicate().order(bytes.order()).asDoubleBuffer());
    }

    /** The storage as BLAS takes it ({@code ld} is the increment), when this view has a positive stride over a direct buffer (see {@link DirectView}); else empty. */
    public java.util.Optional<DirectView> direct() {
        return direct(false);
    }

    java.util.Optional<DirectView> direct(boolean writable) {
        DoubleBuffer d = length == 0 || stride < 1 ? null : buf.direct(offset, writable);
        return d == null ? java.util.Optional.empty()
                : java.util.Optional.of(new DirectView(d, stride, false, (long) stride * (length - 1) + 1));
    }

    /** Number of elements. */
    public int length() {
        return length;
    }

    /** Element {@code i}. */
    public double get(int i) {
        if (i < 0 || i >= length) {
            throw new IndexOutOfBoundsException("index " + i + " of " + length);
        }
        return buf.get(offset + i * stride);
    }

    /** The elements {@code from} (inclusive) to {@code to} (exclusive) as a view of the same storage. */
    public Vec slice(int from, int to) {
        if (from < 0 || to > length || from > to) {
            throw new IndexOutOfBoundsException("slice " + from + ".." + to + " of " + length);
        }
        return new Vec(buf, offset + from * stride, to - from, stride);
    }

    /** Every {@code step}-th element as a view of the same storage. */
    public Vec strided(int step) {
        if (step <= 0) {
            throw new IllegalArgumentException("step must be positive: " + step);
        }
        return new Vec(buf, offset, (length + step - 1) / step, stride * step);
    }

    /** A copy of the elements as a new heap array. */
    public double[] toArray() {
        double[] r = new double[length];
        read(0, r, 0, length);
        return r;
    }

    /** Copies {@code n} elements from {@code from} into {@code dst} at {@code at}. */
    public void read(int from, double[] dst, int at, int n) {
        if (from < 0 || n < 0 || from + n > length) {
            throw new IndexOutOfBoundsException("read " + from + "+" + n + " of " + length);
        }
        if (buf.a != null && stride == 1) {
            System.arraycopy(buf.a, offset + from, dst, at, n);
        } else if (buf.b != null && stride == 1) {
            buf.b.get(offset + from, dst, at, n);
        } else {
            int p = offset + from * stride;
            for (int k = 0; k < n; k++, p += stride) {
                dst[at + k] = buf.get(p);
            }
        }
    }

    /** True when the elements are one contiguous run of a heap array, which kernels then read without a copy. */
    boolean isHeapContiguous() {
        return buf.a != null && stride == 1;
    }

    double[] heapArray() {
        return buf.a;
    }

    int heapOffset() {
        return offset;
    }
}
