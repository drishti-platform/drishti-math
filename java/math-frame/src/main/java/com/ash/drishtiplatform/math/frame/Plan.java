/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * A plan: a tree of operations over named sources, immutable, written as the canonical JSON of the plan format (version 1) in
 * {@code docs/FRAME-CONTRACT.md}. A plan names its sources; the frames are given when it runs.
 */
public final class Plan {
    /** The plan format version this library writes and reads. */
    public static final int VERSION = 1;

    // op -> {inputs min, inputs max, exprs min, exprs max}; then the required attribute names
    private static final Map<String, int[]> SHAPE = new TreeMap<>();
    private static final Map<String, String[]> NEEDS = new TreeMap<>();

    static {
        def("scan", new int[] {0, 0, 0, 0}, "source");
        def("select", new int[] {1, 1, 1, 10_000});
        def("filter", new int[] {1, 1, 1, 1});
        def("with_columns", new int[] {1, 1, 1, 10_000});
        def("group_by", new int[] {1, 1, 1, 10_000}, "keys");
        def("join", new int[] {2, 2, 0, 0}, "how", "on");
        def("join_asof", new int[] {2, 2, 0, 0}, "on", "by");
        def("sort", new int[] {1, 1, 0, 0}, "by", "descending", "nulls_last");
        def("limit", new int[] {1, 1, 0, 0}, "n");
        def("concat", new int[] {1, 10_000, 0, 0});
        def("unpivot", new int[] {1, 1, 0, 0}, "index", "on", "variable", "value");
        def("pivot", new int[] {1, 1, 0, 0}, "index", "on", "values", "agg");
    }

    private static void def(String op, int[] shape, String... needs) {
        SHAPE.put(op, shape);
        NEEDS.put(op, needs);
    }

    private final String op;
    private final List<Plan> inputs;
    private final List<Expr> exprs;
    private final Map<String, Object> attrs;

    Plan(String op, List<Plan> inputs, List<Expr> exprs, Map<String, Object> attrs) {
        int[] s = SHAPE.get(op);
        if (s == null) {
            throw new MathException("unknown plan operation '" + op + "'");
        }
        if (inputs.size() < s[0] || inputs.size() > s[1]) {
            throw new MathException("'" + op + "' takes " + (s[0] == s[1] ? String.valueOf(s[0]) : "at least " + s[0]) + " input(s), not " + inputs.size());
        }
        if (exprs.size() < s[2] || exprs.size() > s[3]) {
            throw new MathException("'" + op + "' takes " + (s[2] == s[3] ? String.valueOf(s[2]) : "at least " + s[2]) + " expression(s), not " + exprs.size());
        }
        for (String k : NEEDS.get(op)) {
            if (!attrs.containsKey(k)) {
                throw new MathException("'" + op + "' needs the attribute '" + k + "'");
            }
        }
        this.op = op;
        this.inputs = List.copyOf(inputs);
        this.exprs = List.copyOf(exprs);
        this.attrs = new TreeMap<>(attrs);
    }

    String op() {
        return op;
    }

    List<Plan> inputs() {
        return inputs;
    }

    List<Expr> exprs() {
        return exprs;
    }

    Plan input() {
        return inputs.get(0);
    }

    String str(String k) {
        return (String) attrs.get(k);
    }

    long lng(String k) {
        return ((Number) attrs.get(k)).longValue();
    }

    boolean bool(String k) {
        return (Boolean) attrs.get(k);
    }

    Object attr(String k) {
        return attrs.get(k);
    }

    @SuppressWarnings("unchecked")
    List<String> strs(String k) {
        return (List<String>) attrs.get(k);
    }

    Plan with(List<Plan> newInputs, List<Expr> newExprs) {
        return new Plan(op, newInputs, newExprs, attrs);
    }

    /** The names of the sources the plan reads, in order of first use. */
    public Set<String> sources() {
        Set<String> out = new LinkedHashSet<>();
        collectSources(out);
        return out;
    }

    private void collectSources(Set<String> out) {
        if (op.equals("scan")) {
            out.add(str("source"));
        }
        for (Plan p : inputs) {
            p.collectSources(out);
        }
    }

    /**
     * Checks the plan against the given source frames without running it, as every frame engine must before any data moves: a source the plan
     * reads but was not given, an unknown column, a wrong type and every other build-time rule of the contract are refused in words.
     *
     * @return the names and types of the result's columns, or null when they depend on the data (after a pivot)
     */
    public Map<String, com.ash.drishtiplatform.math.frame.model.DataType> check(Map<String, Frame> sources) {
        Map<String, Map<String, com.ash.drishtiplatform.math.frame.model.DataType>> schemas = new java.util.LinkedHashMap<>();
        for (String s : sources()) {
            Frame f = sources.get(s);
            if (f == null) {
                throw new MathException("the plan reads the source '" + s + "', which was not given");
            }
            schemas.put(s, Schemas.ofFrame(f));
        }
        return Schemas.infer(this, schemas);
    }

    // ---- JSON

    /** The canonical JSON text of the plan: equal plans give equal text. */
    public String toJson() {
        Map<String, Object> m = new TreeMap<>();
        m.put("v", (long) VERSION);
        m.put("root", toMap());
        return Json.write(m);
    }

    Map<String, Object> toMap() {
        Map<String, Object> m = new TreeMap<>();
        m.put("op", op);
        List<Object> in = new ArrayList<>();
        for (Plan p : inputs) {
            in.add(p.toMap());
        }
        m.put("inputs", in);
        List<Object> ex = new ArrayList<>();
        for (Expr e : exprs) {
            ex.add(e.toMap());
        }
        m.put("exprs", ex);
        m.put("attrs", new TreeMap<>(attrs));
        return m;
    }

    /** Reads the canonical JSON; refuses another version, an unknown operation, a wrong number of inputs or arguments, a missing attribute. */
    public static Plan fromJson(String json) {
        return fromParsed(Json.parse(json));
    }

    @SuppressWarnings("unchecked")
    static Plan fromParsed(Object parsed) {
        if (!(parsed instanceof Map<?, ?>)) {
            throw new MathException("a plan must be a JSON object");
        }
        Map<String, Object> m = (Map<String, Object>) parsed;
        Object v = m.get("v");
        if (!(v instanceof Number n) || n.longValue() != VERSION) {
            throw new MathException("plan format version " + v + " is not supported (this library reads version " + VERSION + ")");
        }
        return node(m.get("root"));
    }

    @SuppressWarnings("unchecked")
    private static Plan node(Object o) {
        if (!(o instanceof Map<?, ?>)) {
            throw new MathException("a plan node must be a JSON object");
        }
        Map<String, Object> m = (Map<String, Object>) o;
        String op = (String) m.get("op");
        if (op == null) {
            throw new MathException("a plan node has no 'op'");
        }
        List<Plan> in = new ArrayList<>();
        for (Object x : (List<Object>) m.getOrDefault("inputs", List.of())) {
            in.add(node(x));
        }
        List<Expr> ex = new ArrayList<>();
        for (Object x : (List<Object>) m.getOrDefault("exprs", List.of())) {
            ex.add(Expr.fromMap(x));
        }
        return new Plan(op, in, ex, (Map<String, Object>) m.getOrDefault("attrs", Map.of()));
    }

    // ---- explain

    /** The plan as an indented tree, one operation per line, the source at the bottom. */
    public String explain() {
        StringBuilder sb = new StringBuilder();
        explain(sb, 0);
        return sb.toString().stripTrailing();
    }

    private void explain(StringBuilder sb, int depth) {
        sb.append("  ".repeat(depth)).append(op.toUpperCase(java.util.Locale.ROOT));
        StringBuilder d = new StringBuilder();
        for (Map.Entry<String, Object> e : attrs.entrySet()) {
            d.append(d.length() > 0 ? ", " : "").append(e.getKey()).append('=').append(e.getValue());
        }
        for (Expr e : exprs) {
            d.append(d.length() > 0 ? ", " : "").append(e);
        }
        if (d.length() > 0) {
            sb.append(' ').append(d);
        }
        sb.append('\n');
        for (Plan p : inputs) {
            p.explain(sb, depth + 1);
        }
    }

    @Override
    public String toString() {
        return explain();
    }

    // ---- optimiser

    /**
     * The plan after the optimiser: adjacent filters merge into one conjunction and a filter moves below a sort. The result of the plan does
     * not change, only its cost.
     */
    public Plan optimise() {
        List<Plan> in = new ArrayList<>();
        for (Plan p : inputs) {
            in.add(p.optimise());
        }
        Plan self = with(in, exprs);
        if (op.equals("filter")) {
            Plan below = in.get(0);
            if (below.op.equals("filter")) {
                Expr both = below.exprs.get(0).and(exprs.get(0));
                return new Plan("filter", below.inputs, List.of(both), Map.of()).optimise();
            }
            if (below.op.equals("sort")) {
                Plan moved = new Plan("filter", below.inputs, exprs, Map.of()).optimise();
                return new Plan("sort", List.of(moved), List.of(), below.attrs);
            }
        }
        return self;
    }
}
