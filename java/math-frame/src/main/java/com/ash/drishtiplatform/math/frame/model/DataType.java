/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame.model;

import com.ash.drishtiplatform.math.core.MathException;

/** The four column types of the frame contract. */
public enum DataType {
    /** IEEE double; NaN is a value, not a null. */
    FLOAT64("float64"),
    /** 64-bit integer; overflow is an error. */
    INT64("int64"),
    /** true or false. */
    BOOL("bool"),
    /** Text, compared by code point order. */
    STRING("string");

    private final String json;

    DataType(String json) {
        this.json = json;
    }

    /** The name used in plans and fixtures. */
    public String jsonName() {
        return json;
    }

    /** The type of a plan or fixture name. */
    public static DataType ofName(String name) {
        for (DataType t : values()) {
            if (t.json.equals(name)) {
                return t;
            }
        }
        throw new MathException("unknown column type '" + name + "' (float64, int64, bool or string)");
    }

    /** True for int64 and float64. */
    public boolean isNumeric() {
        return this == FLOAT64 || this == INT64;
    }
}
