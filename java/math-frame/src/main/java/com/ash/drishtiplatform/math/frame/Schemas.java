/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.model.DataType;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Column names and types of a plan's result, worked out without running it: the build-time checks of the contract (unknown column, wrong
 * type, an expression that cannot work there). After a pivot the columns depend on the data: the schema is then null (unknown) and the
 * later steps are checked when the plan runs.
 */
final class Schemas {
    private Schemas() {
    }

    static Map<String, DataType> ofFrame(Frame f) {
        Map<String, DataType> m = new LinkedHashMap<>();
        for (Column c : f.columns()) {
            m.put(c.name(), c.type());
        }
        return m;
    }

    /** The schema of the plan's result, or null when unknown. */
    static Map<String, DataType> infer(Plan p, Map<String, Map<String, DataType>> sources) {
        if (p.op().equals("scan")) {
            Map<String, DataType> s = sources.get(p.str("source"));
            if (s == null) {
                throw new MathException("the plan reads the source '" + p.str("source") + "', which was not given");
            }
            return s;
        }
        if (p.op().equals("concat")) {
            Map<String, DataType> first = infer(p.inputs().get(0), sources);
            for (Plan q : p.inputs()) {
                Map<String, DataType> s = infer(q, sources);
                if (first != null && s != null && !s.equals(first) || first != null && s != null && !List.copyOf(s.keySet()).equals(List.copyOf(first.keySet()))) {
                    throw new MathException("concat needs the same column names, types and order in every input: " + first + " against " + s);
                }
            }
            return first;
        }
        Map<String, DataType> in = infer(p.input(), sources);
        switch (p.op()) {
            case "select": {
                if (in == null) {
                    return null;
                }
                Map<String, DataType> out = new LinkedHashMap<>();
                for (Expr e : p.exprs()) {
                    put(out, e.outputName(), typeOf(e, in, null, false));
                }
                return out;
            }
            case "filter": {
                if (in != null && typeOf(p.exprs().get(0), in, null, false) != DataType.BOOL) {
                    throw new MathException("a filter predicate must be bool, not " + typeOf(p.exprs().get(0), in, null, false).jsonName());
                }
                return in;
            }
            case "with_columns": {
                if (in == null) {
                    return null;
                }
                Map<String, DataType> out = new LinkedHashMap<>(in);
                for (Expr e : p.exprs()) {
                    out.put(e.outputName(), typeOf(e, in, null, false));
                }
                return out;
            }
            case "group_by": {
                if (in == null) {
                    return null;
                }
                Map<String, DataType> out = new LinkedHashMap<>();
                for (String k : p.strs("keys")) {
                    put(out, k, need(in, k));
                }
                Set<String> keys = Set.copyOf(p.strs("keys"));
                for (Expr e : p.exprs()) {
                    put(out, e.outputName(), typeOf(e, in, keys, false));
                }
                return out;
            }
            case "join":
            case "join_asof": {
                Map<String, DataType> right = infer(p.inputs().get(1), sources);
                if (in == null || right == null) {
                    return null;
                }
                boolean asof = p.op().equals("join_asof");
                if (!asof && !(p.str("how").equals("inner") || p.str("how").equals("left"))) {
                    throw new MathException("join type '" + p.str("how") + "' is not supported (inner or left)");
                }
                List<String> keys = new java.util.ArrayList<>(asof ? p.strs("by") : p.strs("on"));
                if (!asof && keys.isEmpty()) {
                    throw new MathException("a join needs at least one key column");
                }
                if (asof) {
                    String on = p.str("on");
                    if (!need(in, on).isNumeric() || need(in, on) != need(right, on)) {
                        throw new MathException("join_asof 'on' column '" + on + "' must be a number of the same type on both sides");
                    }
                }
                for (String k : keys) {
                    if (need(in, k) != need(right, k)) {
                        throw new MathException("join key '" + k + "' is " + need(in, k).jsonName() + " on the left and " + need(right, k).jsonName() + " on the right");
                    }
                }
                if (asof) {
                    keys.add(p.str("on"));
                }
                Map<String, DataType> out = new LinkedHashMap<>(in);
                for (Map.Entry<String, DataType> e : right.entrySet()) {
                    if (!keys.contains(e.getKey())) {
                        put(out, out.containsKey(e.getKey()) ? e.getKey() + "_right" : e.getKey(), e.getValue());
                    }
                }
                return out;
            }
            case "sort": {
                if (in != null) {
                    for (String k : p.strs("by")) {
                        need(in, k);
                    }
                }
                return in;
            }
            case "limit": {
                if (p.lng("n") < 0) {
                    throw new MathException("limit must not be negative: " + p.lng("n"));
                }
                return in;
            }
            case "unpivot": {
                if (in == null) {
                    return null;
                }
                Map<String, DataType> out = new LinkedHashMap<>();
                for (String k : p.strs("index")) {
                    put(out, k, need(in, k));
                }
                DataType t = null;
                if (p.strs("on").isEmpty()) {
                    throw new MathException("unpivot needs at least one column in 'on'");
                }
                for (String k : p.strs("on")) {
                    DataType kt = need(in, k);
                    if (t != null && t != kt) {
                        throw new MathException("unpivot columns must share a type: " + t.jsonName() + " and " + kt.jsonName());
                    }
                    t = kt;
                }
                put(out, p.str("variable"), DataType.STRING);
                put(out, p.str("value"), t);
                return out;
            }
            case "pivot": {
                if (in != null) {
                    for (String k : p.strs("index")) {
                        need(in, k);
                    }
                    need(in, p.str("on"));
                    DataType vt = need(in, p.str("values"));
                    String agg = p.str("agg");
                    if (!List.of("sum", "mean", "min", "max", "first", "last", "count").contains(agg)) {
                        throw new MathException("pivot aggregate '" + agg + "' is not supported (sum, mean, min, max, first, last, count)");
                    }
                    if (List.of("sum", "mean").contains(agg) && !vt.isNumeric()) {
                        throw new MathException("pivot '" + agg + "' needs numbers, '" + p.str("values") + "' is " + vt.jsonName());
                    }
                }
                return null;
            }
            default:
                throw new MathException("no schema rule for '" + p.op() + "'");
        }
    }

    private static void put(Map<String, DataType> m, String name, DataType t) {
        if (m.put(name, t) != null) {
            throw new MathException("the result would hold the column name '" + name + "' twice; rename one with alias");
        }
    }

    static DataType need(Map<String, DataType> s, String name) {
        DataType t = s.get(name);
        if (t == null) {
            throw new MathException("unknown column '" + name + "'; the columns are " + s.keySet());
        }
        return t;
    }

    /**
     * The type of an expression. {@code keys} is non-null inside a group-by: a column outside an aggregate must then be a key.
     * {@code inAgg} is true inside an aggregate.
     */
    static DataType typeOf(Expr e, Map<String, DataType> s, Set<String> keys, boolean inAgg) {
        String op = e.op();
        if (keys != null && !inAgg && e.isWindow()) {
            throw new MathException("'" + op + "' is a window function and cannot be used inside group_by; compute it first with with_columns");
        }
        if (inAgg && e.isAggregate()) {
            throw new MathException("an aggregate cannot be inside another aggregate: '" + op + "'");
        }
        switch (op) {
            case "col": {
                String n = e.str("name");
                DataType t = need(s, n);
                if (keys != null && !inAgg && !keys.contains(n)) {
                    throw new MathException("column '" + n + "' is neither a group key nor inside an aggregate");
                }
                return t;
            }
            case "lit":
                return DataType.ofName(e.str("type"));
            case "len":
                return DataType.INT64;
            default:
                break;
        }
        boolean agg = e.isAggregate();
        boolean childAgg = inAgg || agg;
        DataType a = typeOf(e.arg(0), s, keys, childAgg);
        DataType b = e.args().size() > 1 ? typeOf(e.arg(1), s, keys, childAgg) : null;
        switch (op) {
            case "add":
            case "sub":
            case "mul":
                num(op, a);
                num(op, b);
                return a == DataType.INT64 && b == DataType.INT64 ? DataType.INT64 : DataType.FLOAT64;
            case "div":
                num(op, a);
                num(op, b);
                return DataType.FLOAT64;
            case "sqrt":
            case "ln":
            case "exp":
                num(op, a);
                return DataType.FLOAT64;
            case "neg":
            case "abs":
                num(op, a);
                return a;
            case "eq":
            case "ne":
            case "lt":
            case "le":
            case "gt":
            case "ge":
                if (!(a.isNumeric() && b.isNumeric()) && a != b) {
                    throw new MathException("'" + op + "' compares " + a.jsonName() + " with " + b.jsonName());
                }
                return DataType.BOOL;
            case "and":
            case "or":
                if (a != DataType.BOOL || b != DataType.BOOL) {
                    throw new MathException("'" + op + "' needs bool on both sides, not " + a.jsonName() + " and " + b.jsonName());
                }
                return DataType.BOOL;
            case "not":
                if (a != DataType.BOOL) {
                    throw new MathException("'not' needs bool, not " + a.jsonName());
                }
                return DataType.BOOL;
            case "is_null":
            case "is_not_null":
                return DataType.BOOL;
            case "fill_null":
                if (a.isNumeric() && b.isNumeric()) {
                    return a == DataType.INT64 && b == DataType.INT64 ? DataType.INT64 : DataType.FLOAT64;
                }
                if (a != b) {
                    throw new MathException("fill_null cannot put " + b.jsonName() + " into " + a.jsonName());
                }
                return a;
            case "cast": {
                DataType t = DataType.ofName(e.str("type"));
                if (a == DataType.STRING && t != DataType.STRING) {
                    throw new MathException("casting text to " + t.jsonName() + " is not in the contract");
                }
                if (t == DataType.BOOL && a != DataType.BOOL) {
                    throw new MathException("casting " + a.jsonName() + " to bool is not in the contract; compare it instead");
                }
                return t;
            }
            case "alias":
                return a;
            case "sum":
                num(op, a);
                return a;
            case "mean":
            case "median":
            case "std":
            case "var":
            case "quantile":
                num(op, a);
                if (op.equals("std") || op.equals("var")) {
                    if (e.lng("ddof") < 0) {
                        throw new MathException("ddof must not be negative: " + e.lng("ddof"));
                    }
                }
                if (op.equals("quantile") && !(e.dbl("p") >= 0 && e.dbl("p") <= 1)) {
                    throw new MathException("quantile p must be between 0 and 1: " + e.dbl("p"));
                }
                return DataType.FLOAT64;
            case "min":
            case "max":
                if (a == DataType.BOOL) {
                    throw new MathException("'" + op + "' needs numbers or text, not bool");
                }
                return a;
            case "first":
            case "last":
                return a;
            case "count":
            case "n_unique":
                return DataType.INT64;
            case "rolling_sum":
            case "rolling_min":
            case "rolling_max":
            case "rolling_mean":
            case "rolling_std":
                num(op, a);
                if (e.lng("window") < 1) {
                    throw new MathException("the window of '" + op + "' must be at least 1: " + e.lng("window"));
                }
                return op.equals("rolling_mean") || op.equals("rolling_std") ? DataType.FLOAT64 : a;
            case "cum_sum":
                num(op, a);
                return a;
            case "shift":
                return a;
            default:
                throw new MathException("no type rule for '" + op + "'");
        }
    }

    private static void num(String op, DataType t) {
        if (t == null || !t.isNumeric()) {
            throw new MathException("'" + op + "' needs numbers, not " + (t == null ? "nothing" : t.jsonName()));
        }
    }
}
