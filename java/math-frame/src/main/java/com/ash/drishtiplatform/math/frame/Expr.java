/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.model.DataType;
import com.ash.drishtiplatform.math.stats.descriptive.QuantileRule;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * An expression: a tree of an operation, argument expressions and attributes, evaluated over the rows of a frame. The operations and their
 * meaning are in {@code docs/FRAME-CONTRACT.md}; the same tree is the plan format's expression, so it writes and reads as JSON.
 */
public final class Expr {
    private static final Map<String, int[]> ARITY = new TreeMap<>();
    private static final Map<String, String[]> ATTRS = new TreeMap<>();

    static {
        for (String o : new String[] {"add", "sub", "mul", "div", "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "fill_null"}) {
            def(o, 2);
        }
        for (String o : new String[] {"neg", "abs", "sqrt", "ln", "exp", "not", "is_null", "is_not_null", "sum", "mean", "min", "max", "count", "median",
            "first", "last", "n_unique", "cum_sum"}) {
            def(o, 1);
        }
        def("col", 0, "name");
        def("lit", 0, "type", "value");
        def("len", 0);
        def("cast", 1, "type");
        def("alias", 1, "name");
        def("std", 1, "ddof");
        def("var", 1, "ddof");
        def("quantile", 1, "p", "rule");
        def("shift", 1, "n");
        for (String o : new String[] {"rolling_sum", "rolling_mean", "rolling_min", "rolling_max", "rolling_std"}) {
            def(o, 1, "window");
        }
    }

    private static void def(String op, int args, String... attrs) {
        ARITY.put(op, new int[] {args});
        ATTRS.put(op, attrs);
    }

    private final String op;
    private final List<Expr> args;
    private final Map<String, Object> attrs;

    private Expr(String op, List<Expr> args, Map<String, Object> attrs) {
        int[] a = ARITY.get(op);
        if (a == null) {
            throw new MathException("unknown expression operation '" + op + "'");
        }
        if (a[0] != args.size()) {
            throw new MathException("'" + op + "' takes " + a[0] + " argument(s), not " + args.size());
        }
        for (String k : ATTRS.get(op)) {
            if (!attrs.containsKey(k)) {
                throw new MathException("'" + op + "' needs the attribute '" + k + "'");
            }
        }
        this.op = op;
        this.args = List.copyOf(args);
        this.attrs = new TreeMap<>(attrs);
    }

    private static Expr of(String op, Expr... args) {
        return new Expr(op, List.of(args), Map.of());
    }

    private static Expr of(String op, Expr arg, String key, Object value) {
        return new Expr(op, List.of(arg), Map.of(key, value));
    }

    // ---- leaves

    /** The column of that name. */
    public static Expr col(String name) {
        return new Expr("col", List.of(), Map.of("name", name));
    }

    /** A float64 literal. */
    public static Expr lit(double v) {
        return new Expr("lit", List.of(), Map.of("type", "float64", "value", v));
    }

    /** An int64 literal. */
    public static Expr lit(long v) {
        return new Expr("lit", List.of(), Map.of("type", "int64", "value", v));
    }

    /** A bool literal. */
    public static Expr lit(boolean v) {
        return new Expr("lit", List.of(), Map.of("type", "bool", "value", v));
    }

    /** A string literal. */
    public static Expr lit(String v) {
        return new Expr("lit", List.of(), Map.of("type", "string", "value", v));
    }

    /** The number of rows (of the group, inside a group-by). */
    public static Expr len() {
        return new Expr("len", List.of(), Map.of());
    }

    // ---- arithmetic, comparison, logic

    /** This plus the other. */
    public Expr add(Expr o) {
        return of("add", this, o);
    }

    /** This plus a number. */
    public Expr add(double o) {
        return add(lit(o));
    }

    /** This minus the other. */
    public Expr sub(Expr o) {
        return of("sub", this, o);
    }

    /** This minus a number. */
    public Expr sub(double o) {
        return sub(lit(o));
    }

    /** This times the other. */
    public Expr mul(Expr o) {
        return of("mul", this, o);
    }

    /** This times a number. */
    public Expr mul(double o) {
        return mul(lit(o));
    }

    /** True division: always float64. */
    public Expr div(Expr o) {
        return of("div", this, o);
    }

    /** True division by a number. */
    public Expr div(double o) {
        return div(lit(o));
    }

    /** The negative. */
    public Expr neg() {
        return of("neg", this);
    }

    /** The absolute value. */
    public Expr abs() {
        return of("abs", this);
    }

    /** The square root (float64; NaN below zero). */
    public Expr sqrt() {
        return of("sqrt", this);
    }

    /** The natural logarithm (float64). */
    public Expr ln() {
        return of("ln", this);
    }

    /** The exponential (float64). */
    public Expr exp() {
        return of("exp", this);
    }

    /** True where equal; null where either is null. */
    public Expr eq(Expr o) {
        return of("eq", this, o);
    }

    /** True where equal to a number. */
    public Expr eq(double o) {
        return eq(lit(o));
    }

    /** True where not equal. */
    public Expr ne(Expr o) {
        return of("ne", this, o);
    }

    /** True where less than. */
    public Expr lt(Expr o) {
        return of("lt", this, o);
    }

    /** True where less than a number. */
    public Expr lt(double o) {
        return lt(lit(o));
    }

    /** True where less than or equal. */
    public Expr le(Expr o) {
        return of("le", this, o);
    }

    /** True where less than or equal to a number. */
    public Expr le(double o) {
        return le(lit(o));
    }

    /** True where greater than. */
    public Expr gt(Expr o) {
        return of("gt", this, o);
    }

    /** True where greater than a number. */
    public Expr gt(double o) {
        return gt(lit(o));
    }

    /** True where greater than or equal. */
    public Expr ge(Expr o) {
        return of("ge", this, o);
    }

    /** True where greater than or equal to a number. */
    public Expr ge(double o) {
        return ge(lit(o));
    }

    /** Three-valued conjunction. */
    public Expr and(Expr o) {
        return of("and", this, o);
    }

    /** Three-valued disjunction. */
    public Expr or(Expr o) {
        return of("or", this, o);
    }

    /** Negation of a bool. */
    public Expr not() {
        return of("not", this);
    }

    /** True where null. */
    public Expr isNull() {
        return of("is_null", this);
    }

    /** True where not null. */
    public Expr isNotNull() {
        return of("is_not_null", this);
    }

    /** This, with the other where this is null. */
    public Expr fillNull(Expr other) {
        return of("fill_null", this, other);
    }

    /** This converted to the type (int64 to float64 exact within 2^53; float64 to int64 truncates toward zero and refuses NaN and out of range). */
    public Expr cast(DataType type) {
        return of("cast", this, "type", type.jsonName());
    }

    /** This under the name. */
    public Expr alias(String name) {
        return of("alias", this, "name", name);
    }

    // ---- aggregates

    /** The sum of the non-null values (0 for none); int64 stays int64 and overflow is refused. */
    public Expr sum() {
        return of("sum", this);
    }

    /** The mean of the non-null values. */
    public Expr mean() {
        return of("mean", this);
    }

    /** The smallest non-null value. */
    public Expr min() {
        return of("min", this);
    }

    /** The largest non-null value. */
    public Expr max() {
        return of("max", this);
    }

    /** The number of non-null values. */
    public Expr count() {
        return of("count", this);
    }

    /** The median (quantile 0.5 under R7). */
    public Expr median() {
        return of("median", this);
    }

    /** The first value (null if the first is null). */
    public Expr first() {
        return of("first", this);
    }

    /** The last value. */
    public Expr last() {
        return of("last", this);
    }

    /** The number of distinct non-null values. */
    public Expr nUnique() {
        return of("n_unique", this);
    }

    /** The standard deviation with divisor n - ddof. */
    public Expr std(int ddof) {
        return of("std", this, "ddof", (long) ddof);
    }

    /** The variance with divisor n - ddof. */
    public Expr var(int ddof) {
        return of("var", this, "ddof", (long) ddof);
    }

    /** The quantile of p (0..1) under the rule. */
    public Expr quantile(double p, QuantileRule rule) {
        return new Expr("quantile", List.of(this), Map.of("p", p, "rule", rule.name()));
    }

    // ---- windows

    /** The sum of the last {@code window} rows, null until a full window. */
    public Expr rollingSum(int window) {
        return of("rolling_sum", this, "window", (long) window);
    }

    /** The mean of the last {@code window} rows, null until a full window. */
    public Expr rollingMean(int window) {
        return of("rolling_mean", this, "window", (long) window);
    }

    /** The minimum of the last {@code window} rows. */
    public Expr rollingMin(int window) {
        return of("rolling_min", this, "window", (long) window);
    }

    /** The maximum of the last {@code window} rows. */
    public Expr rollingMax(int window) {
        return of("rolling_max", this, "window", (long) window);
    }

    /** The sample standard deviation (ddof 1) of the last {@code window} rows. */
    public Expr rollingStd(int window) {
        return of("rolling_std", this, "window", (long) window);
    }

    /** The running sum. */
    public Expr cumSum() {
        return of("cum_sum", this);
    }

    /** The values moved down by n rows (up if negative), null where nothing moves in. */
    public Expr shift(int n) {
        return of("shift", this, "n", (long) n);
    }

    // ---- structure

    String op() {
        return op;
    }

    List<Expr> args() {
        return args;
    }

    Expr arg(int i) {
        return args.get(i);
    }

    String str(String key) {
        return (String) attrs.get(key);
    }

    long lng(String key) {
        return ((Number) attrs.get(key)).longValue();
    }

    double dbl(String key) {
        return ((Number) attrs.get(key)).doubleValue();
    }

    Object attr(String key) {
        return attrs.get(key);
    }

    boolean isAggregate() {
        return switch (op) {
            case "sum", "mean", "min", "max", "count", "len", "median", "first", "last", "n_unique", "std", "var", "quantile" -> true;
            default -> false;
        };
    }

    boolean isWindow() {
        return op.startsWith("rolling_") || op.equals("cum_sum") || op.equals("shift");
    }

    /** The name this expression gives its column: an alias, a column name, or the name of its first argument; otherwise it needs an alias. */
    public String outputName() {
        if (op.equals("alias") || op.equals("col")) {
            return str("name");
        }
        if (!args.isEmpty()) {
            return args.get(0).outputName();
        }
        throw new MathException("the expression '" + this + "' has no name: give it one with alias");
    }

    /** Every column name this expression reads. */
    void collectColumns(java.util.Set<String> into) {
        if (op.equals("col")) {
            into.add(str("name"));
        }
        for (Expr a : args) {
            a.collectColumns(into);
        }
    }

    /** The expression as plain maps and lists (the plan format). */
    Map<String, Object> toMap() {
        Map<String, Object> m = new TreeMap<>();
        m.put("op", op);
        List<Object> a = new ArrayList<>();
        for (Expr e : args) {
            a.add(e.toMap());
        }
        m.put("args", a);
        Map<String, Object> at = new TreeMap<>(attrs);
        if (op.equals("lit") && at.get("value") instanceof Double d && (d.isNaN() || d.isInfinite())) {
            at.put("value", d.isNaN() ? "NaN" : d > 0 ? "Infinity" : "-Infinity");
        }
        m.put("attrs", at);
        return m;
    }

    @SuppressWarnings("unchecked")
    static Expr fromMap(Object o) {
        if (!(o instanceof Map<?, ?>)) {
            throw new MathException("an expression must be a JSON object");
        }
        Map<String, Object> m = (Map<String, Object>) o;
        String op = (String) m.get("op");
        if (op == null) {
            throw new MathException("an expression has no 'op'");
        }
        List<Expr> a = new ArrayList<>();
        for (Object x : (List<Object>) m.getOrDefault("args", List.of())) {
            a.add(fromMap(x));
        }
        Map<String, Object> at = new TreeMap<>((Map<String, Object>) m.getOrDefault("attrs", Map.of()));
        if (op.equals("lit")) {
            DataType t = DataType.ofName((String) at.get("type"));
            Object v = at.get("value");
            if (t == DataType.FLOAT64) {
                at.put("value", v instanceof String s ? Double.valueOf(s.equals("NaN") ? Double.NaN : s.equals("Infinity") ? Double.POSITIVE_INFINITY : s.equals("-Infinity") ? Double.NEGATIVE_INFINITY : Double.NaN) : ((Number) v).doubleValue());
            } else if (t == DataType.INT64) {
                at.put("value", ((Number) v).longValue());
            }
        }
        if (op.equals("quantile")) {
            QuantileRule.valueOf((String) at.get("rule"));
        }
        return new Expr(op, a, at);
    }

    @Override
    public String toString() {
        return switch (op) {
            case "col" -> "col(" + str("name") + ")";
            case "lit" -> attrs.get("type").equals("string") ? "'" + attrs.get("value") + "'" : String.valueOf(attrs.get("value"));
            default -> {
                StringBuilder sb = new StringBuilder(op).append('(');
                for (int i = 0; i < args.size(); i++) {
                    sb.append(i > 0 ? ", " : "").append(args.get(i));
                }
                for (Map.Entry<String, Object> e : attrs.entrySet()) {
                    sb.append(args.isEmpty() && sb.charAt(sb.length() - 1) == '(' ? "" : ", ").append(e.getKey()).append('=').append(e.getValue());
                }
                yield sb.append(')').toString();
            }
        };
    }
}
