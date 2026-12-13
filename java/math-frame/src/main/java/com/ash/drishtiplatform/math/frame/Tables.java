/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.model.Aggregation;
import com.ash.drishtiplatform.math.frame.model.DataType;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** The table operations of the Java engine: group-by, joins, sort, concat, unpivot, pivot. */
final class Tables {
    private Tables() {
    }

    private static List<Column> cols(Frame f, List<String> names) {
        List<Column> c = new ArrayList<>();
        for (String n : names) {
            c.add(f.column(n));
        }
        return c;
    }

    private static int[] ints(List<Integer> l) {
        int[] a = new int[l.size()];
        for (int i = 0; i < a.length; i++) {
            a[i] = l.get(i);
        }
        return a;
    }

    /** Row numbers of each distinct key in order of first appearance. */
    private static List<int[]> groupRows(List<Column> keys, int rows) {
        Map<List<Object>, List<Integer>> m = new LinkedHashMap<>();
        for (int r = 0; r < rows; r++) {
            m.computeIfAbsent(Keys.row(keys, r), k -> new ArrayList<>()).add(r);
        }
        List<int[]> out = new ArrayList<>();
        for (List<Integer> l : m.values()) {
            out.add(ints(l));
        }
        return out;
    }

    static Frame groupBy(Plan p, Frame f) {
        List<String> keyNames = p.strs("keys");
        List<int[]> rows = groupRows(cols(f, keyNames), f.rows());
        Eval.Groups g = new Eval.Groups(rows.toArray(new int[0][]), java.util.Set.copyOf(keyNames));
        List<Column> out = new ArrayList<>();
        int[] first = new int[rows.size()];
        for (int i = 0; i < first.length; i++) {
            first[i] = rows.get(i)[0];
        }
        for (String k : keyNames) {
            out.add(f.column(k).take(first));
        }
        out.addAll(Eval.columns(p.exprs(), f, g));
        return Frame.of(out);
    }

    static Frame join(Plan p, Frame l, Frame r) {
        boolean left = p.str("how").equals("left");
        List<String> on = p.strs("on");
        List<Column> lk = cols(l, on);
        List<Column> rk = cols(r, on);
        Map<List<Object>, List<Integer>> idx = new HashMap<>();
        for (int i = 0; i < r.rows(); i++) {
            if (!Keys.anyNull(rk, i)) {
                idx.computeIfAbsent(Keys.row(rk, i), k -> new ArrayList<>()).add(i);
            }
        }
        List<Integer> li = new ArrayList<>();
        List<Integer> ri = new ArrayList<>();
        for (int i = 0; i < l.rows(); i++) {
            List<Integer> m = Keys.anyNull(lk, i) ? null : idx.get(Keys.row(lk, i));
            if (m == null) {
                if (left) {
                    li.add(i);
                    ri.add(-1);
                }
            } else {
                for (int j : m) {
                    li.add(i);
                    ri.add(j);
                }
            }
        }
        return assemble(l, r, on, ints(li), ints(ri));
    }

    private static Frame assemble(Frame l, Frame r, List<String> rightKeys, int[] li, int[] ri) {
        List<Column> out = new ArrayList<>();
        for (Column c : l.columns()) {
            out.add(c.take(li));
        }
        for (Column c : r.columns()) {
            if (!rightKeys.contains(c.name())) {
                out.add(c.take(ri).rename(l.has(c.name()) ? c.name() + "_right" : c.name()));
            }
        }
        return Frame.of(out);
    }

    static Frame joinAsof(Plan p, Frame l, Frame r) {
        String on = p.str("on");
        List<String> by = p.strs("by");
        double tol = p.attr("tolerance") == null ? Double.POSITIVE_INFINITY : ((Number) p.attr("tolerance")).doubleValue();
        Column lo = l.column(on);
        Column ro = r.column(on);
        checkSorted(lo, "left");
        checkSorted(ro, "right");
        List<Column> lk = cols(l, by);
        List<Column> rk = cols(r, by);
        Map<List<Object>, List<Integer>> idx = new HashMap<>();
        for (int i = 0; i < r.rows(); i++) {
            if (!Keys.anyNull(rk, i)) {
                idx.computeIfAbsent(Keys.row(rk, i), k -> new ArrayList<>()).add(i);
            }
        }
        int[] ri = new int[l.rows()];
        for (int i = 0; i < l.rows(); i++) {
            ri[i] = -1;
            List<Integer> cand = Keys.anyNull(lk, i) ? null : idx.get(Keys.row(lk, i));
            if (cand == null) {
                continue;
            }
            double x = lo.getDouble(i);
            int a = 0;
            int b = cand.size() - 1;
            int best = -1;
            while (a <= b) {
                int mid = (a + b) >>> 1;
                if (ro.getDouble(cand.get(mid)) <= x) {
                    best = cand.get(mid);
                    a = mid + 1;
                } else {
                    b = mid - 1;
                }
            }
            if (best >= 0 && x - ro.getDouble(best) <= tol) {
                ri[i] = best;
            }
        }
        List<String> rightKeys = new ArrayList<>(by);
        rightKeys.add(on);
        return assemble(l, r, rightKeys, Eval.allRows(l.rows()), ri);
    }

    private static void checkSorted(Column c, String side) {
        for (int i = 0; i < c.length(); i++) {
            if (c.isNull(i) || Double.isNaN(c.getDouble(i))) {
                throw new MathException("join_asof needs a value in every row of '" + c.name() + "' on the " + side + " side (null or NaN at row " + i + ")");
            }
            if (i > 0 && c.getDouble(i) < c.getDouble(i - 1)) {
                throw new MathException("join_asof needs the " + side + " side sorted ascending by '" + c.name() + "' (row " + i + " is lower than the row before)");
            }
        }
    }

    static Frame sort(Plan p, Frame f) {
        List<Column> keys = cols(f, p.strs("by"));
        boolean[] desc = new boolean[keys.size()];
        for (int i = 0; i < desc.length; i++) {
            desc[i] = p.strs("descending").contains(p.strs("by").get(i));
        }
        boolean nullsLast = p.bool("nulls_last");
        Integer[] order = new Integer[f.rows()];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> {
            for (int k = 0; k < desc.length; k++) {
                Column c = keys.get(k);
                boolean na = c.isNull(a);
                boolean nb = c.isNull(b);
                if (na || nb) {
                    if (na && nb) {
                        continue;
                    }
                    return na == nullsLast ? 1 : -1;
                }
                int cmp = Keys.compareValues(c, a, b);
                if (cmp != 0) {
                    return desc[k] ? -cmp : cmp;
                }
            }
            return 0;
        });
        int[] idx = new int[order.length];
        for (int i = 0; i < idx.length; i++) {
            idx[i] = order[i];
        }
        return f.take(idx);
    }

    static Frame limit(Plan p, Frame f) {
        int n = (int) Math.min(p.lng("n"), f.rows());
        return f.take(Eval.allRows(n));
    }

    /** Picks, for each output row k, row {@code rows[k]} of {@code srcs[which[k]]} (all of one type). */
    private static Column gather(String name, DataType t, Column[] srcs, int[] which, int[] rows) {
        Out o = new Out(name, t, rows.length);
        for (int k = 0; k < rows.length; k++) {
            o.copy(k, srcs[which[k]], rows[k]);
        }
        return o.build();
    }

    static Frame concat(List<Frame> in) {
        Frame first = in.get(0);
        int total = 0;
        for (Frame f : in) {
            if (!f.names().equals(first.names())) {
                throw new MathException("concat needs the same column names in the same order: " + first.names() + " against " + f.names());
            }
            total += f.rows();
        }
        int[] which = new int[total];
        int[] rows = new int[total];
        int k = 0;
        for (int fi = 0; fi < in.size(); fi++) {
            for (int r = 0; r < in.get(fi).rows(); r++) {
                which[k] = fi;
                rows[k++] = r;
            }
        }
        List<Column> out = new ArrayList<>();
        for (Column c0 : first.columns()) {
            Column[] srcs = new Column[in.size()];
            for (int fi = 0; fi < srcs.length; fi++) {
                srcs[fi] = in.get(fi).column(c0.name());
                if (srcs[fi].type() != c0.type()) {
                    throw new MathException("concat: column '" + c0.name() + "' is " + c0.type().jsonName() + " in one input and " + srcs[fi].type().jsonName() + " in another");
                }
            }
            out.add(gather(c0.name(), c0.type(), srcs, which, rows));
        }
        return Frame.of(out);
    }

    static Frame unpivot(Plan p, Frame f) {
        List<String> index = p.strs("index");
        List<String> on = p.strs("on");
        int n = f.rows() * on.size();
        int[] rows = new int[n];
        int[] which = new int[n];
        int k = 0;
        for (int r = 0; r < f.rows(); r++) {
            for (int j = 0; j < on.size(); j++) {
                rows[k] = r;
                which[k++] = j;
            }
        }
        List<Column> out = new ArrayList<>();
        for (String c : index) {
            out.add(f.column(c).take(rows));
        }
        Out var = new Out(p.str("variable"), DataType.STRING, n);
        for (int i = 0; i < n; i++) {
            var.set(i, on.get(which[i]));
        }
        out.add(var.build());
        Column[] srcs = new Column[on.size()];
        for (int j = 0; j < srcs.length; j++) {
            srcs[j] = f.column(on.get(j));
        }
        out.add(gather(p.str("value"), srcs[0].type(), srcs, which, rows));
        return Frame.of(out);
    }

    static Frame pivot(Plan p, Frame f) {
        List<String> index = p.strs("index");
        Column on = f.column(p.str("on"));
        Column values = f.column(p.str("values"));
        Aggregation agg = Aggregation.valueOf(p.str("agg").toUpperCase(java.util.Locale.ROOT));
        Map<List<Object>, Integer> rowId = new LinkedHashMap<>();
        Map<Object, Integer> colId = new LinkedHashMap<>();
        Map<Object, String> label = new LinkedHashMap<>();
        List<Column> idx = cols(f, index);
        int[] r = new int[f.rows()];
        int[] c = new int[f.rows()];
        List<Integer> firstRow = new ArrayList<>();
        for (int i = 0; i < f.rows(); i++) {
            List<Object> key = Keys.row(idx, i);
            Integer id = rowId.get(key);
            if (id == null) {
                id = rowId.size();
                rowId.put(key, id);
                firstRow.add(i);
            }
            r[i] = id;
            Object ck = Keys.normal(on, i);
            Integer cid = colId.get(ck);
            if (cid == null) {
                cid = colId.size();
                colId.put(ck, cid);
                label.put(ck, on.isNull(i) ? "null" : String.valueOf(on.get(i)));
            }
            c[i] = cid;
        }
        int nr = rowId.size();
        int nc = colId.size();
        List<List<Integer>> cells = new ArrayList<>();
        for (int i = 0; i < nr * nc; i++) {
            cells.add(new ArrayList<>());
        }
        for (int i = 0; i < f.rows(); i++) {
            cells.get(c[i] * nr + r[i]).add(i);
        }
        List<Column> out = new ArrayList<>();
        int[] first = ints(firstRow);
        for (String name : index) {
            out.add(f.column(name).take(first));
        }
        String op = agg.name().toLowerCase(java.util.Locale.ROOT);
        Expr e = Expr.col(values.name());
        Expr aggExpr = switch (agg) {
            case SUM -> e.sum();
            case MEAN -> e.mean();
            case MIN -> e.min();
            case MAX -> e.max();
            case FIRST -> e.first();
            case LAST -> e.last();
            case COUNT -> e.count();
        };
        int j = 0;
        for (Map.Entry<Object, String> en : label.entrySet()) {
            int[][] groups = new int[nr][];
            boolean[] present = new boolean[nr];
            for (int i = 0; i < nr; i++) {
                groups[i] = ints(cells.get(j * nr + i));
                present[i] = groups[i].length > 0;
            }
            out.add(Agg.aggregate(aggExpr, values, groups).withValidity(present).rename(en.getValue()));
            j++;
        }
        return Frame.of(out);
    }
}
