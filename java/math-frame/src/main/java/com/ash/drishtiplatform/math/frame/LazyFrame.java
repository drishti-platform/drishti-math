/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.model.Aggregation;
import com.ash.drishtiplatform.math.frame.model.DataType;
import com.ash.drishtiplatform.math.frame.model.JoinKind;
import com.ash.drishtiplatform.math.frame.model.SortKey;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * A lazy frame: a plan and the frames of its sources. Every method adds one operation, checks it against the columns and types (unknown
 * column, wrong type) and returns a new lazy frame; nothing runs until {@link #collect()}.
 */
public final class LazyFrame {
    private final Plan plan;
    private final Map<String, Frame> sources;
    private final Map<String, DataType> schema;

    private LazyFrame(Plan plan, Map<String, Frame> sources) {
        this.plan = plan;
        this.sources = sources;
        Map<String, Map<String, DataType>> s = new LinkedHashMap<>();
        sources.forEach((k, f) -> s.put(k, Schemas.ofFrame(f)));
        this.schema = Schemas.infer(plan, s);
    }

    /** A plan that reads the frame under the source name. */
    public static LazyFrame scan(String name, Frame frame) {
        return new LazyFrame(new Plan("scan", List.of(), List.of(), Map.of("source", name)), Map.of(name, frame));
    }

    private LazyFrame next(String op, List<Expr> exprs, Map<String, Object> attrs) {
        return new LazyFrame(new Plan(op, List.of(plan), exprs, attrs), sources);
    }

    private LazyFrame combine(String op, List<LazyFrame> others, Map<String, Object> attrs) {
        Map<String, Frame> all = new LinkedHashMap<>(sources);
        List<Plan> in = new ArrayList<>(List.of(plan));
        for (LazyFrame o : others) {
            o.sources.forEach((k, f) -> {
                Frame old = all.putIfAbsent(k, f);
                if (old != null && old != f) {
                    throw new MathException("the source name '" + k + "' is used for two different frames; scan them under different names");
                }
            });
            in.add(o.plan);
        }
        return new LazyFrame(new Plan(op, in, List.of(), attrs), all);
    }

    /** Keeps exactly these columns, each named by its expression (use alias for a computed one). */
    public LazyFrame select(Expr... exprs) {
        return next("select", List.of(exprs), Map.of());
    }

    /** Keeps the rows where the predicate is true (null counts as false). */
    public LazyFrame filter(Expr predicate) {
        return next("filter", List.of(predicate), Map.of());
    }

    /** Adds columns, or replaces columns of the same name. */
    public LazyFrame withColumns(Expr... exprs) {
        return next("with_columns", List.of(exprs), Map.of());
    }

    /** Groups by the key columns; call {@link Grouped#agg} for the aggregates. */
    public Grouped groupBy(String... keys) {
        if (keys.length == 0) {
            throw new MathException("group_by needs at least one key; use select with aggregates for the whole frame");
        }
        return new Grouped(this, List.of(keys));
    }

    /** The result of {@link #groupBy}. */
    public static final class Grouped {
        private final LazyFrame in;
        private final List<String> keys;

        private Grouped(LazyFrame in, List<String> keys) {
            this.in = in;
            this.keys = keys;
        }

        /** One row per distinct key, in order of first appearance: the keys, then the aggregates. */
        public LazyFrame agg(Expr... aggregates) {
            return in.next("group_by", List.of(aggregates), Map.of("keys", keys));
        }
    }

    /** Joins on equal key columns of the same names; the output order is the left rows' order. */
    public LazyFrame join(LazyFrame other, JoinKind how, String... on) {
        return combine("join", List.of(other), Map.of("how", how.name().toLowerCase(java.util.Locale.ROOT), "on", List.of(on)));
    }

    /** Each left row takes the last right row at or before its {@code on} value, among rows with equal {@code by} keys; both sides sorted by {@code on}. */
    public LazyFrame joinAsof(LazyFrame other, String on, String... by) {
        return combine("join_asof", List.of(other), Map.of("on", on, "by", List.of(by)));
    }

    /** As {@link #joinAsof} but a match further back than {@code tolerance} (in the units of {@code on}) counts as none. */
    public LazyFrame joinAsofWithin(LazyFrame other, double tolerance, String on, String... by) {
        return combine("join_asof", List.of(other), Map.of("on", on, "by", List.of(by), "tolerance", tolerance));
    }

    /** A stable sort by the keys, nulls last. */
    public LazyFrame sort(SortKey... keys) {
        return sort(true, keys);
    }

    /** A stable sort by the keys; nulls last or first. */
    public LazyFrame sort(boolean nullsLast, SortKey... keys) {
        List<String> by = new ArrayList<>();
        List<String> desc = new ArrayList<>();
        for (SortKey k : keys) {
            by.add(k.column());
            if (k.descending()) {
                desc.add(k.column());
            }
        }
        if (by.isEmpty()) {
            throw new MathException("sort needs at least one key");
        }
        return next("sort", List.of(), Map.of("by", by, "descending", desc, "nulls_last", nullsLast));
    }

    /** The first n rows. */
    public LazyFrame limit(int n) {
        return next("limit", List.of(), Map.of("n", (long) n));
    }

    /** This frame's rows followed by the others' rows; names, types and order of columns must match. */
    public LazyFrame concat(LazyFrame... others) {
        return combine("concat", List.of(others), Map.of());
    }

    /** Wide to long: for each row and each column of {@code on}, one row of the index columns, the column's name and its value. */
    public LazyFrame unpivot(List<String> index, List<String> on, String variable, String value) {
        return next("unpivot", List.of(), Map.of("index", index, "on", on, "variable", variable, "value", value));
    }

    /** Long to wide: one row per distinct index, one column per distinct value of {@code on}, cells from the aggregate of {@code values}. */
    public LazyFrame pivot(List<String> index, String on, String values, Aggregation agg) {
        return next("pivot", List.of(), Map.of("index", index, "on", on, "values", values, "agg", agg.name().toLowerCase(java.util.Locale.ROOT)));
    }

    /** The column names and types the result will have, or null after a pivot (its columns depend on the data). */
    public Map<String, DataType> schema() {
        return schema == null ? null : new LinkedHashMap<>(schema);
    }

    /** The plan as built (without optimisation). */
    public Plan plan() {
        return plan;
    }

    /** The frames of the sources, by name. */
    public Map<String, Frame> sources() {
        return new TreeMap<>(sources);
    }

    /** The optimised plan as an indented tree. */
    public String explain() {
        return plan.optimise().explain();
    }

    /** Runs the plan on the Java engine. */
    public Frame collect() {
        return collect(JavaFrameEngine.INSTANCE);
    }

    /** Runs the plan on the engine. */
    public Frame collect(FrameEngine engine) {
        List<String> no = engine.unsupported(plan);
        if (!no.isEmpty()) {
            throw new MathException(engine.name() + " cannot run this plan: " + String.join("; ", no));
        }
        return engine.execute(plan.optimise(), sources);
    }
}
