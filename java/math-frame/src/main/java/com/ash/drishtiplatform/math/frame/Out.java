/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.frame.model.DataType;

/** Package-private builder of a column of known length and type: fill the arrays, mark nulls by leaving {@code ok[i]} false. */
final class Out {
    final String name;
    final DataType type;
    final int n;
    double[] d;
    long[] l;
    boolean[] b;
    String[] s;
    final boolean[] ok;

    Out(String name, DataType type, int n) {
        this.name = name;
        this.type = type;
        this.n = n;
        this.ok = new boolean[n];
        switch (type) {
            case FLOAT64 -> d = new double[n];
            case INT64 -> l = new long[n];
            case BOOL -> b = new boolean[n];
            default -> {
                s = new String[n];
                java.util.Arrays.fill(s, "");
            }
        }
    }

    void setNull(int i) {
        ok[i] = false;
    }

    void set(int i, double v) {
        d[i] = v;
        ok[i] = true;
    }

    void set(int i, long v) {
        l[i] = v;
        ok[i] = true;
    }

    void set(int i, boolean v) {
        b[i] = v;
        ok[i] = true;
    }

    void set(int i, String v) {
        s[i] = v;
        ok[i] = true;
    }

    /** Copies row {@code r} of {@code c} (same type) into position i, null included. */
    void copy(int i, Column c, int r) {
        if (c.isNull(r)) {
            ok[i] = false;
            return;
        }
        switch (type) {
            case FLOAT64 -> set(i, c.getDouble(r));
            case INT64 -> set(i, c.getLong(r));
            case BOOL -> set(i, c.getBool(r));
            default -> set(i, c.getString(r));
        }
    }

    Column build() {
        return new Column(name, type, n, d == null ? null : Vec.of(d), l, b, s, ok);
    }
}
