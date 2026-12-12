/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** An ordered list of named columns of equal length, immutable. */
public final class Frame {
    private final List<Column> columns;
    private final Map<String, Integer> index = new LinkedHashMap<>();
    private final int rows;

    private Frame(List<Column> columns, int rows) {
        this.columns = List.copyOf(columns);
        this.rows = rows;
        for (int i = 0; i < columns.size(); i++) {
            if (index.put(columns.get(i).name(), i) != null) {
                throw new MathException("duplicate column name '" + columns.get(i).name() + "'");
            }
        }
    }

    /** A frame of the columns, which must have one length and distinct names. */
    public static Frame of(Column... columns) {
        return of(List.of(columns));
    }

    /** A frame of the columns, which must have one length and distinct names. */
    public static Frame of(List<Column> columns) {
        int n = columns.isEmpty() ? 0 : columns.get(0).length();
        for (Column c : columns) {
            if (c.length() != n) {
                throw new MathException("column '" + c.name() + "' has " + c.length() + " rows, the first column has " + n);
            }
        }
        return new Frame(new ArrayList<>(columns), n);
    }

    /** The number of rows. */
    public int rows() {
        return rows;
    }

    /** The number of columns. */
    public int width() {
        return columns.size();
    }

    /** The column names in order. */
    public List<String> names() {
        return List.copyOf(index.keySet());
    }

    /** The columns in order. */
    public List<Column> columns() {
        return columns;
    }

    /** True when the frame has a column of that name. */
    public boolean has(String name) {
        return index.containsKey(name);
    }

    /** The column of that name; an unknown name is refused with the names that exist. */
    public Column column(String name) {
        Integer i = index.get(name);
        if (i == null) {
            throw new MathException("unknown column '" + name + "'; the columns are " + index.keySet());
        }
        return columns.get(i);
    }

    /** The rows at the given positions, every column; a position of -1 gives nulls. */
    public Frame take(int[] idx) {
        List<Column> out = new ArrayList<>();
        for (Column c : columns) {
            out.add(c.take(idx));
        }
        return new Frame(out, idx.length);
    }

    /** Starts a lazy plan that reads this frame under the source name {@code name}. */
    public LazyFrame lazy(String name) {
        return LazyFrame.scan(name, this);
    }

    /** True when both frames have the same columns in the same order with {@link Column#sameAs} data. */
    public boolean sameAs(Frame o) {
        if (rows != o.rows || columns.size() != o.columns.size()) {
            return false;
        }
        for (int i = 0; i < columns.size(); i++) {
            if (!columns.get(i).sameAs(o.columns.get(i))) {
                return false;
            }
        }
        return true;
    }

    /** A text table of the first rows (floats to four decimals), for tutorials and error messages. */
    public String show(int maxRows) {
        StringBuilder sb = new StringBuilder();
        for (int c = 0; c < columns.size(); c++) {
            sb.append(c > 0 ? " | " : "").append(columns.get(c).name()).append(':').append(columns.get(c).type().jsonName());
        }
        for (int r = 0; r < Math.min(rows, maxRows); r++) {
            sb.append('\n');
            for (int c = 0; c < columns.size(); c++) {
                Object v = columns.get(c).get(r);
                sb.append(c > 0 ? " | " : "").append(v == null ? "null" : v instanceof Double d ? String.format(java.util.Locale.ROOT, "%.4f", d) : v);
            }
        }
        if (rows > maxRows) {
            sb.append("\n... ").append(rows).append(" rows");
        }
        return sb.toString();
    }

    @Override
    public String toString() {
        return show(5);
    }
}
