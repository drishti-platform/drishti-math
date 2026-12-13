/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import java.nio.DoubleBuffer;

/**
 * The storage under a view: a heap array or a {@link DoubleBuffer} (heap, direct or mapped), addressed by an absolute element index.
 * Package-private: callers see only {@link Vec} and {@link Mat}.
 */
final class Buf {
    final double[] a;
    final DoubleBuffer b;
    final boolean writable;

    Buf(double[] a) {
        this.a = a;
        this.b = null;
        this.writable = true;
    }

    Buf(DoubleBuffer b) {
        this.a = null;
        this.b = b;
        this.writable = !b.isReadOnly();
    }

    Buf readOnly() {
        return new Buf(this);
    }

    private Buf(Buf o) {
        this.a = o.a;
        this.b = o.b;
        this.writable = false;
    }

    /** A duplicate positioned at {@code offset} when the storage is a direct buffer of native byte order (and writable when asked), else null. */
    DoubleBuffer direct(int offset, boolean writable) {
        if (b == null || !b.isDirect() || b.order() != java.nio.ByteOrder.nativeOrder() || writable && !this.writable) {
            return null;
        }
        DoubleBuffer d = b.duplicate();
        d.position(offset);
        return d;
    }

    int capacity() {
        return a != null ? a.length : b.limit();
    }

    double get(int i) {
        return a != null ? a[i] : b.get(i);
    }

    void set(int i, double v) {
        if (a != null) {
            a[i] = v;
        } else {
            b.put(i, v);
        }
    }
}
