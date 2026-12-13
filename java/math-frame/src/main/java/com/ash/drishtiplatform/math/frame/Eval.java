/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.model.DataType;
import java.util.Map;
import java.util.Set;

/** Evaluates an expression over a frame to a column: the vectorised operations of the contract, nulls handled by its rules. */
final class Eval {
    private Eval() {
    }

    /** The groups of a group-by: the row numbers of each group in row order, and the key column names. */
    record Groups(int[][] rows, Set<String> keys) {
        int count() {
            return rows.length;
        }
    }

    /**
     * The column the expression gives over the frame. With {@code g} null the whole frame is one group: an aggregate gives a column of length 1.
     * With groups, an aggregate gives one row per group and a key column gives the key of each group.
     */
    static Column eval(Expr e, Frame f, Groups g) {
        String op = e.op();
        switch (op) {
            case "col": {
                Column c = f.column(e.str("name"));
                if (g == null) {
                    return c;
                }
                int[] first = new int[g.count()];
                for (int i = 0; i < first.length; i++) {
                    first[i] = g.rows()[i][0];
                }
                return c.take(first);
            }
            case "lit":
                return literal(e);
            case "len": {
                int k = g == null ? 1 : g.count();
                long[] v = new long[k];
                for (int i = 0; i < k; i++) {
                    v[i] = g == null ? f.rows() : g.rows()[i].length;
                }
                return Column.longs("len", v);
            }
            default:
                break;
        }
        if (e.isAggregate()) {
            Column arg = eval(e.arg(0), f, null);
            if (arg.length() == 1 && f.rows() != 1) {
                arg = arg.repeat(0, f.rows());
            }
            int[][] rows = g != null ? g.rows() : new int[][] {allRows(f.rows())};
            return Agg.aggregate(e, arg, rows);
        }
        if (e.isWindow()) {
            if (g != null) {
                throw new MathException("'" + op + "' is a window function and cannot be used inside group_by");
            }
            return Windows.apply(e, eval(e.arg(0), f, null));
        }
        Column a = eval(e.arg(0), f, g);
        switch (op) {
            case "alias":
                return a.rename(e.str("name"));
            case "neg":
            case "abs":
            case "sqrt":
            case "ln":
            case "exp":
                return Ops1.unary(op, a);
            case "not":
                return Ops1.not(a);
            case "is_null":
            case "is_not_null":
                return Ops1.isNull(a, op.equals("is_null"));
            case "cast":
                return Ops1.cast(a, DataType.ofName(e.str("type")));
            default:
                break;
        }
        Column b = eval(e.arg(1), f, g);
        return Ops1.binary(op, a, b);
    }

    static int[] allRows(int n) {
        int[] r = new int[n];
        for (int i = 0; i < n; i++) {
            r[i] = i;
        }
        return r;
    }

    private static Column literal(Expr e) {
        Object v = e.attr("value");
        return switch (DataType.ofName(e.str("type"))) {
            case FLOAT64 -> Column.doubles("literal", ((Number) v).doubleValue());
            case INT64 -> Column.longs("literal", ((Number) v).longValue());
            case BOOL -> Column.bools("literal", (Boolean) v);
            case STRING -> Column.strings("literal", (String) v);
        };
    }

    /** The columns of the expressions, with a length-1 column repeated to the common length; names from the expressions. */
    static java.util.List<Column> columns(java.util.List<Expr> exprs, Frame f, Groups g) {
        java.util.List<Column> cols = new java.util.ArrayList<>();
        int n = -1;
        for (Expr e : exprs) {
            Column c = eval(e, f, g).rename(e.outputName());
            cols.add(c);
            if (c.length() != 1) {
                if (n >= 0 && n != c.length()) {
                    throw new MathException("the columns have different lengths (" + n + " and " + c.length() + "); aggregates and plain columns cannot mix in one step except by broadcast");
                }
                n = c.length();
            }
        }
        if (n < 0) {
            return cols;
        }
        if (n == 1) {
            return cols;
        }
        for (int i = 0; i < cols.size(); i++) {
            if (cols.get(i).length() == 1) {
                cols.set(i, cols.get(i).repeat(0, n));
            }
        }
        return cols;
    }

    static Map<String, DataType> schema(Frame f) {
        return Schemas.ofFrame(f);
    }
}
