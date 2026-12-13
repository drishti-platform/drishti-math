/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.model.DataType;
import com.ash.drishtiplatform.math.spi.MathHealth;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The Java frame engine: always present, runs every plan of the contract. Aggregates and windows call the maths families, so a frame result and
 * the same maths call on the column's vector agree to the bit. Sorting and grouping are in memory; the streaming forms wait for slice F3.
 */
public final class JavaFrameEngine implements FrameEngine {
    /** The one instance. */
    public static final JavaFrameEngine INSTANCE = new JavaFrameEngine();

    private JavaFrameEngine() {
    }

    @Override
    public String name() {
        return "java";
    }

    @Override
    public List<String> unsupported(Plan plan) {
        return List.of();
    }

    @Override
    public MathHealth health() {
        return MathHealth.up();
    }

    @Override
    public Frame execute(Plan plan, Map<String, Frame> sources) {
        Map<String, Map<String, DataType>> schemas = new LinkedHashMap<>();
        for (String s : plan.sources()) {
            Frame f = sources.get(s);
            if (f == null) {
                throw new MathException("the plan reads the source '" + s + "', which was not given");
            }
            schemas.put(s, Schemas.ofFrame(f));
        }
        Schemas.infer(plan, schemas); // refuses a plan that cannot work before any data moves
        return run(plan, sources);
    }

    private Frame run(Plan p, Map<String, Frame> sources) {
        if (p.op().equals("scan")) {
            return sources.get(p.str("source"));
        }
        List<Frame> in = new ArrayList<>();
        for (Plan q : p.inputs()) {
            in.add(run(q, sources));
        }
        check(p, in); // the checks of the schema rules, on the real columns (a pivot's columns are known only now)
        switch (p.op()) {
            case "select":
                return Frame.of(Eval.columns(p.exprs(), in.get(0), null));
            case "filter": {
                Column m = Eval.eval(p.exprs().get(0), in.get(0), null);
                Frame f = in.get(0);
                List<Integer> keep = new ArrayList<>();
                for (int i = 0; i < f.rows(); i++) {
                    if (!m.isNull(m.length() == 1 ? 0 : i) && m.getBool(m.length() == 1 ? 0 : i)) {
                        keep.add(i);
                    }
                }
                int[] idx = new int[keep.size()];
                for (int i = 0; i < idx.length; i++) {
                    idx[i] = keep.get(i);
                }
                return f.take(idx);
            }
            case "with_columns": {
                Frame f = in.get(0);
                Map<String, Column> out = new LinkedHashMap<>();
                for (Column c : f.columns()) {
                    out.put(c.name(), c);
                }
                for (Column c : Eval.columns(p.exprs(), f, null)) {
                    out.put(c.name(), c.length() == 1 && f.rows() != 1 ? c.repeat(0, f.rows()) : c);
                }
                return Frame.of(new ArrayList<>(out.values()));
            }
            case "group_by":
                return Tables.groupBy(p, in.get(0));
            case "join":
                return Tables.join(p, in.get(0), in.get(1));
            case "join_asof":
                return Tables.joinAsof(p, in.get(0), in.get(1));
            case "sort":
                return Tables.sort(p, in.get(0));
            case "limit":
                return Tables.limit(p, in.get(0));
            case "concat":
                return Tables.concat(in);
            case "unpivot":
                return Tables.unpivot(p, in.get(0));
            case "pivot":
                return Tables.pivot(p, in.get(0));
            default:
                throw new MathException("the Java engine has no rule for '" + p.op() + "'");
        }
    }

    /** Runs the schema rules of this one node against the frames it received. */
    private static void check(Plan p, List<Frame> in) {
        Map<String, Map<String, DataType>> s = new LinkedHashMap<>();
        List<Plan> scans = new ArrayList<>();
        for (int i = 0; i < in.size(); i++) {
            s.put("$" + i, Schemas.ofFrame(in.get(i)));
            scans.add(new Plan("scan", List.of(), List.of(), Map.of("source", "$" + i)));
        }
        Schemas.infer(p.with(scans, p.exprs()), s);
    }
}
