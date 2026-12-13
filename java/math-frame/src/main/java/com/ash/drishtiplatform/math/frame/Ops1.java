/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.model.DataType;

/** Element-wise operations: arithmetic, comparison, logic, null handling, casts. Length-1 columns broadcast. */
final class Ops1 {
    private Ops1() {
    }

    private static int length(Column a, Column b) {
        if (a.length() == b.length()) {
            return a.length();
        }
        if (a.length() == 1) {
            return b.length();
        }
        if (b.length() == 1) {
            return a.length();
        }
        throw new MathException("columns of " + a.length() + " and " + b.length() + " rows cannot be combined");
    }

    private static int at(Column c, int i) {
        return c.length() == 1 ? 0 : i;
    }

    static Column unary(String op, Column a) {
        int n = a.length();
        if (!a.type().isNumeric()) {
            throw new MathException("'" + op + "' needs numbers, not " + a.type().jsonName());
        }
        boolean keepInt = a.type() == DataType.INT64 && (op.equals("neg") || op.equals("abs"));
        Out o = new Out(a.name(), keepInt ? DataType.INT64 : DataType.FLOAT64, n);
        for (int i = 0; i < n; i++) {
            if (a.isNull(i)) {
                continue;
            }
            if (keepInt) {
                long v = a.getLong(i);
                if (v == Long.MIN_VALUE) {
                    throw new MathException("integer overflow in " + op);
                }
                o.set(i, op.equals("neg") ? -v : Math.abs(v));
            } else {
                double v = a.getDouble(i);
                o.set(i, switch (op) {
                    case "neg" -> -v;
                    case "abs" -> Math.abs(v);
                    case "sqrt" -> Math.sqrt(v);
                    case "ln" -> Math.log(v);
                    default -> Math.exp(v);
                });
            }
        }
        return o.build();
    }

    static Column not(Column a) {
        if (a.type() != DataType.BOOL) {
            throw new MathException("'not' needs bool, not " + a.type().jsonName());
        }
        Out o = new Out(a.name(), DataType.BOOL, a.length());
        for (int i = 0; i < a.length(); i++) {
            if (!a.isNull(i)) {
                o.set(i, !a.getBool(i));
            }
        }
        return o.build();
    }

    static Column isNull(Column a, boolean wantNull) {
        Out o = new Out(a.name(), DataType.BOOL, a.length());
        for (int i = 0; i < a.length(); i++) {
            o.set(i, a.isNull(i) == wantNull);
        }
        return o.build();
    }

    static Column cast(Column a, DataType t) {
        if (a.type() == t) {
            return a;
        }
        int n = a.length();
        Out o = new Out(a.name(), t, n);
        for (int i = 0; i < n; i++) {
            if (a.isNull(i)) {
                continue;
            }
            switch (t) {
                case FLOAT64 -> o.set(i, a.type() == DataType.BOOL ? (a.getBool(i) ? 1.0 : 0.0) : a.getDouble(i));
                case INT64 -> {
                    if (a.type() == DataType.BOOL) {
                        o.set(i, a.getBool(i) ? 1L : 0L);
                    } else if (a.type() == DataType.FLOAT64) {
                        double d = a.getDouble(i);
                        if (Double.isNaN(d) || Double.isInfinite(d) || d >= 9.223372036854775807E18 || d < -9.223372036854775808E18) {
                            throw new MathException("cannot cast " + d + " to int64");
                        }
                        o.set(i, (long) d);
                    } else {
                        throw new MathException("cannot cast " + a.type().jsonName() + " to int64");
                    }
                }
                case STRING -> o.set(i, String.valueOf(a.get(i)));
                default -> throw new MathException("casting to bool is not in the contract; compare instead");
            }
        }
        return o.build();
    }

    static int compareStrings(String x, String y) {
        int i = 0;
        int j = 0;
        while (i < x.length() && j < y.length()) {
            int a = x.codePointAt(i);
            int b = y.codePointAt(j);
            if (a != b) {
                return Integer.compare(a, b);
            }
            i += Character.charCount(a);
            j += Character.charCount(b);
        }
        return Integer.compare(x.length() - i, y.length() - j);
    }

    static Column binary(String op, Column a, Column b) {
        int n = length(a, b);
        switch (op) {
            case "and":
            case "or":
                return logic(op, a, b, n);
            case "fill_null":
                return fill(a, b, n);
            case "eq":
            case "ne":
            case "lt":
            case "le":
            case "gt":
            case "ge":
                return compare(op, a, b, n);
            default:
                return arith(op, a, b, n);
        }
    }

    private static Column arith(String op, Column a, Column b, int n) {
        if (!a.type().isNumeric() || !b.type().isNumeric()) {
            throw new MathException("'" + op + "' needs numbers, not " + a.type().jsonName() + " and " + b.type().jsonName());
        }
        boolean ints = a.type() == DataType.INT64 && b.type() == DataType.INT64 && !op.equals("div");
        Out o = new Out(a.name(), ints ? DataType.INT64 : DataType.FLOAT64, n);
        for (int i = 0; i < n; i++) {
            int ia = at(a, i);
            int ib = at(b, i);
            if (a.isNull(ia) || b.isNull(ib)) {
                continue;
            }
            if (ints) {
                long x = a.getLong(ia);
                long y = b.getLong(ib);
                try {
                    o.set(i, switch (op) {
                        case "add" -> Math.addExact(x, y);
                        case "sub" -> Math.subtractExact(x, y);
                        default -> Math.multiplyExact(x, y);
                    });
                } catch (ArithmeticException ex) {
                    throw new MathException("integer overflow in " + op + " of " + x + " and " + y);
                }
            } else {
                double x = a.getDouble(ia);
                double y = b.getDouble(ib);
                o.set(i, switch (op) {
                    case "add" -> x + y;
                    case "sub" -> x - y;
                    case "mul" -> x * y;
                    default -> x / y;
                });
            }
        }
        return o.build();
    }

    private static Column compare(String op, Column a, Column b, int n) {
        boolean numeric = a.type().isNumeric() && b.type().isNumeric();
        if (!numeric && a.type() != b.type()) {
            throw new MathException("'" + op + "' compares " + a.type().jsonName() + " with " + b.type().jsonName());
        }
        boolean ints = a.type() == DataType.INT64 && b.type() == DataType.INT64;
        Out o = new Out(a.name(), DataType.BOOL, n);
        for (int i = 0; i < n; i++) {
            int ia = at(a, i);
            int ib = at(b, i);
            if (a.isNull(ia) || b.isNull(ib)) {
                continue;
            }
            if (numeric && !ints) {
                double x = a.getDouble(ia);
                double y = b.getDouble(ib);
                o.set(i, switch (op) {
                    case "eq" -> x == y;
                    case "ne" -> x != y;
                    case "lt" -> x < y;
                    case "le" -> x <= y;
                    case "gt" -> x > y;
                    default -> x >= y;
                });
            } else {
                int c = ints ? Long.compare(a.getLong(ia), b.getLong(ib))
                        : a.type() == DataType.BOOL ? Boolean.compare(a.getBool(ia), b.getBool(ib)) : compareStrings(a.getString(ia), b.getString(ib));
                o.set(i, switch (op) {
                    case "eq" -> c == 0;
                    case "ne" -> c != 0;
                    case "lt" -> c < 0;
                    case "le" -> c <= 0;
                    case "gt" -> c > 0;
                    default -> c >= 0;
                });
            }
        }
        return o.build();
    }

    private static Column logic(String op, Column a, Column b, int n) {
        if (a.type() != DataType.BOOL || b.type() != DataType.BOOL) {
            throw new MathException("'" + op + "' needs bool on both sides, not " + a.type().jsonName() + " and " + b.type().jsonName());
        }
        boolean and = op.equals("and");
        Out o = new Out(a.name(), DataType.BOOL, n);
        for (int i = 0; i < n; i++) {
            int ia = at(a, i);
            int ib = at(b, i);
            boolean na = a.isNull(ia);
            boolean nb = b.isNull(ib);
            boolean x = !na && a.getBool(ia);
            boolean y = !nb && b.getBool(ib);
            if (and) {
                if (!na && !x || !nb && !y) {
                    o.set(i, false);
                } else if (!na && !nb) {
                    o.set(i, true);
                }
            } else {
                if (!na && x || !nb && y) {
                    o.set(i, true);
                } else if (!na && !nb) {
                    o.set(i, false);
                }
            }
        }
        return o.build();
    }

    private static Column fill(Column a, Column b, int n) {
        DataType t;
        if (a.type().isNumeric() && b.type().isNumeric()) {
            t = a.type() == DataType.INT64 && b.type() == DataType.INT64 ? DataType.INT64 : DataType.FLOAT64;
        } else if (a.type() == b.type()) {
            t = a.type();
        } else {
            throw new MathException("fill_null cannot put " + b.type().jsonName() + " into " + a.type().jsonName());
        }
        Column x = cast(a, t);
        Column y = cast(b, t);
        Out o = new Out(a.name(), t, n);
        for (int i = 0; i < n; i++) {
            if (!x.isNull(at(x, i))) {
                o.copy(i, x, at(x, i));
            } else {
                o.copy(i, y, at(y, i));
            }
        }
        return o.build();
    }
}
