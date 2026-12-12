/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import java.util.ArrayList;
import java.util.List;

/** Hash keys and orderings of column values: -0.0 and 0.0 are one key, all NaNs are one key, a null is its own key. */
final class Keys {
    static final Object NULL = new Object() {
        @Override
        public String toString() {
            return "null";
        }
    };

    private Keys() {
    }

    /** The key of the value at row r: Long for float64 (the bits after normalising) and int64, Boolean, String, or NULL. */
    static Object normal(Column c, int r) {
        if (c.isNull(r)) {
            return NULL;
        }
        return switch (c.type()) {
            case FLOAT64 -> {
                double d = c.getDouble(r);
                yield d == 0 ? Long.valueOf(0) : Long.valueOf(Double.doubleToLongBits(d));
            }
            case INT64 -> c.getLong(r);
            case BOOL -> c.getBool(r);
            case STRING -> c.getString(r);
        };
    }

    /** The composite key of several columns at row r. */
    static List<Object> row(List<Column> cols, int r) {
        List<Object> k = new ArrayList<>(cols.size());
        for (Column c : cols) {
            k.add(normal(c, r));
        }
        return k;
    }

    static boolean anyNull(List<Column> cols, int r) {
        for (Column c : cols) {
            if (c.isNull(r)) {
                return true;
            }
        }
        return false;
    }

    /** Order of two non-null values of one column: the total order for floats, code points for text, false before true. */
    static int compareValues(Column c, int a, int b) {
        return switch (c.type()) {
            case FLOAT64 -> Double.compare(c.getDouble(a), c.getDouble(b));
            case INT64 -> Long.compare(c.getLong(a), c.getLong(b));
            case BOOL -> Boolean.compare(c.getBool(a), c.getBool(b));
            case STRING -> Ops1.compareStrings(c.getString(a), c.getString(b));
        };
    }
}
