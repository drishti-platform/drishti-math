/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.frame.model.DataType;

/**
 * One named, typed column, immutable. A float64 column is a {@link Vec} view (heap, direct or mapped), so the maths families read it without
 * a copy; the other types are arrays. A null is a position marked invalid; the stored value there is a filler (0, false, empty text) that no
 * operation reads.
 */
public final class Column {
    private final String name;
    private final DataType type;
    private final int length;
    private final Vec f;
    private final long[] l;
    private final boolean[] b;
    private final String[] s;
    private final boolean[] valid; // null: no null in the column

    Column(String name, DataType type, int length, Vec f, long[] l, boolean[] b, String[] s, boolean[] valid) {
        if (name == null || name.isEmpty()) {
            throw new MathException("a column needs a name");
        }
        this.name = name;
        this.type = type;
        this.length = length;
        this.f = f;
        this.l = l;
        this.b = b;
        this.s = s;
        boolean any = false;
        if (valid != null) {
            for (boolean v : valid) {
                any |= !v;
            }
        }
        this.valid = any ? valid : null;
    }

    /** A float64 column over a copy of the values. */
    public static Column doubles(String name, double... values) {
        return new Column(name, DataType.FLOAT64, values.length, Vec.of(values.clone()), null, null, null, null);
    }

    /** A float64 column that is the given view itself: no copy, so a mapped or Arrow-backed vector stays where it is. */
    public static Column doubles(String name, Vec view) {
        return new Column(name, DataType.FLOAT64, view.length(), view, null, null, null, null);
    }

    /** An int64 column. */
    public static Column longs(String name, long... values) {
        return new Column(name, DataType.INT64, values.length, null, values.clone(), null, null, null);
    }

    /** A bool column. */
    public static Column bools(String name, boolean... values) {
        return new Column(name, DataType.BOOL, values.length, null, null, values.clone(), null, null);
    }

    /** A string column; a Java null is a null. */
    public static Column strings(String name, String... values) {
        boolean[] ok = new boolean[values.length];
        String[] v = new String[values.length];
        for (int i = 0; i < v.length; i++) {
            ok[i] = values[i] != null;
            v[i] = ok[i] ? values[i] : "";
        }
        return new Column(name, DataType.STRING, v.length, null, null, null, v, ok);
    }

    /**
     * A column from boxed values: Double, Float, Integer, Long, Boolean, String, or null. The type is the type of the values (integers and
     * doubles together make float64); a column of only nulls is float64; a mix of text with numbers or booleans is refused.
     */
    public static Column of(String name, Object... values) {
        boolean dbl = false;
        boolean lng = false;
        boolean bol = false;
        boolean str = false;
        for (Object o : values) {
            if (o == null) {
                continue;
            }
            if (o instanceof Double || o instanceof Float) {
                dbl = true;
            } else if (o instanceof Integer || o instanceof Long || o instanceof Short || o instanceof Byte) {
                lng = true;
            } else if (o instanceof Boolean) {
                bol = true;
            } else if (o instanceof String) {
                str = true;
            } else {
                throw new MathException("column '" + name + "': unsupported value " + o.getClass().getSimpleName());
            }
        }
        int kinds = (dbl || lng ? 1 : 0) + (bol ? 1 : 0) + (str ? 1 : 0);
        if (kinds > 1) {
            throw new MathException("column '" + name + "' mixes numbers, booleans and text");
        }
        int n = values.length;
        boolean[] ok = new boolean[n];
        for (int i = 0; i < n; i++) {
            ok[i] = values[i] != null;
        }
        if (str) {
            String[] v = new String[n];
            for (int i = 0; i < n; i++) {
                v[i] = ok[i] ? (String) values[i] : "";
            }
            return new Column(name, DataType.STRING, n, null, null, null, v, ok);
        }
        if (bol) {
            boolean[] v = new boolean[n];
            for (int i = 0; i < n; i++) {
                v[i] = ok[i] && (Boolean) values[i];
            }
            return new Column(name, DataType.BOOL, n, null, null, v, null, ok);
        }
        if (lng && !dbl) {
            long[] v = new long[n];
            for (int i = 0; i < n; i++) {
                v[i] = ok[i] ? ((Number) values[i]).longValue() : 0;
            }
            return new Column(name, DataType.INT64, n, null, v, null, null, ok);
        }
        double[] v = new double[n];
        for (int i = 0; i < n; i++) {
            v[i] = ok[i] ? ((Number) values[i]).doubleValue() : 0;
        }
        return new Column(name, DataType.FLOAT64, n, Vec.of(v), null, null, null, ok);
    }

    /** This column with nulls at the positions where {@code keep} is false. */
    public Column withValidity(boolean[] keep) {
        if (keep.length != length) {
            throw new MathException("validity has " + keep.length + " entries for a column of " + length);
        }
        boolean[] ok = new boolean[length];
        for (int i = 0; i < length; i++) {
            ok[i] = keep[i] && !isNull(i);
        }
        return new Column(name, type, length, f, l, b, s, ok);
    }

    /** The column name. */
    public String name() {
        return name;
    }

    /** The type. */
    public DataType type() {
        return type;
    }

    /** The number of rows. */
    public int length() {
        return length;
    }

    /** True where the value is null. */
    public boolean isNull(int i) {
        return valid != null && !valid[i];
    }

    /** The number of nulls. */
    public int nullCount() {
        int c = 0;
        if (valid != null) {
            for (boolean v : valid) {
                c += v ? 0 : 1;
            }
        }
        return c;
    }

    /** A float64 value (undefined at a null: check {@link #isNull} first). */
    public double getDouble(int i) {
        if (type == DataType.FLOAT64) {
            return f.get(i);
        }
        if (type == DataType.INT64) {
            return (double) l[i];
        }
        throw new MathException("column '" + name + "' is " + type.jsonName() + ", not a number");
    }

    /** An int64 value; the column must be int64. */
    public long getLong(int i) {
        if (type != DataType.INT64) {
            throw new MathException("column '" + name + "' is " + type.jsonName() + ", not int64");
        }
        return l[i];
    }

    /** A bool value; the column must be bool. */
    public boolean getBool(int i) {
        if (type != DataType.BOOL) {
            throw new MathException("column '" + name + "' is " + type.jsonName() + ", not bool");
        }
        return b[i];
    }

    /** A string value; the column must be string. */
    public String getString(int i) {
        if (type != DataType.STRING) {
            throw new MathException("column '" + name + "' is " + type.jsonName() + ", not string");
        }
        return s[i];
    }

    /** The value as an object (Double, Long, Boolean, String) or null. */
    public Object get(int i) {
        if (isNull(i)) {
            return null;
        }
        return switch (type) {
            case FLOAT64 -> f.get(i);
            case INT64 -> l[i];
            case BOOL -> b[i];
            case STRING -> s[i];
        };
    }

    /** The float64 values as a view without a copy; refuses an int64 or other column and a column that holds nulls. */
    public Vec vec() {
        if (type != DataType.FLOAT64) {
            throw new MathException("column '" + name + "' is " + type.jsonName() + "; cast it to float64 first");
        }
        if (valid != null) {
            throw new MathException("column '" + name + "' holds " + nullCount() + " nulls; fill or filter them, or use vecNaN");
        }
        return f;
    }

    /** The numeric values as a new float64 vector, nulls as NaN. */
    public Vec vecNaN() {
        if (!type.isNumeric()) {
            throw new MathException("column '" + name + "' is " + type.jsonName() + ", not a number");
        }
        double[] v = new double[length];
        for (int i = 0; i < length; i++) {
            v[i] = isNull(i) ? Double.NaN : getDouble(i);
        }
        return Vec.of(v);
    }

    /** The same data under another name. */
    public Column rename(String newName) {
        return new Column(newName, type, length, f, l, b, s, valid);
    }

    /** The rows at the given positions, in that order; a position of -1 gives a null. */
    public Column take(int[] idx) {
        int n = idx.length;
        boolean[] ok = new boolean[n];
        boolean anyNull = false;
        for (int i = 0; i < n; i++) {
            ok[i] = idx[i] >= 0 && !isNull(idx[i]);
            anyNull |= !ok[i];
        }
        boolean[] v = anyNull ? ok : null;
        switch (type) {
            case FLOAT64 -> {
                double[] o = new double[n];
                for (int i = 0; i < n; i++) {
                    o[i] = idx[i] >= 0 ? f.get(idx[i]) : 0;
                }
                return new Column(name, type, n, Vec.of(o), null, null, null, v);
            }
            case INT64 -> {
                long[] o = new long[n];
                for (int i = 0; i < n; i++) {
                    o[i] = idx[i] >= 0 ? l[idx[i]] : 0;
                }
                return new Column(name, type, n, null, o, null, null, v);
            }
            case BOOL -> {
                boolean[] o = new boolean[n];
                for (int i = 0; i < n; i++) {
                    o[i] = idx[i] >= 0 && b[idx[i]];
                }
                return new Column(name, type, n, null, null, o, null, v);
            }
            default -> {
                String[] o = new String[n];
                for (int i = 0; i < n; i++) {
                    o[i] = idx[i] >= 0 ? s[idx[i]] : "";
                }
                return new Column(name, type, n, null, null, null, o, v);
            }
        }
    }

    /** A column of n copies of row {@code i} (used to broadcast a result of length 1). */
    Column repeat(int i, int n) {
        int[] idx = new int[n];
        java.util.Arrays.fill(idx, i);
        return take(idx);
    }

    /** True when the two columns have the same name, type, nulls and values (float64 by bits, so NaN equals NaN and -0.0 differs from 0.0). */
    public boolean sameAs(Column o) {
        if (!name.equals(o.name) || type != o.type || length != o.length) {
            return false;
        }
        for (int i = 0; i < length; i++) {
            if (isNull(i) != o.isNull(i)) {
                return false;
            }
            if (isNull(i)) {
                continue;
            }
            boolean eq = switch (type) {
                case FLOAT64 -> Double.doubleToLongBits(f.get(i)) == Double.doubleToLongBits(o.f.get(i));
                case INT64 -> l[i] == o.l[i];
                case BOOL -> b[i] == o.b[i];
                case STRING -> s[i].equals(o.s[i]);
            };
            if (!eq) {
                return false;
            }
        }
        return true;
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder(name).append(" (").append(type.jsonName()).append("): [");
        for (int i = 0; i < Math.min(length, 8); i++) {
            sb.append(i > 0 ? ", " : "").append(isNull(i) ? "null" : get(i));
        }
        return sb.append(length > 8 ? ", ... " + length + " rows]" : "]").toString();
    }
}
