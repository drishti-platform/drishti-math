/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.frame.model.DataType;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.descriptive.QuantileRule;
import com.ash.drishtiplatform.math.stats.descriptive.Quantiles;
import java.util.HashSet;
import java.util.Set;

/** Aggregates of a column over groups of rows, computed by the maths families so a frame aggregate and the same call on the vector agree to the bit. */
final class Agg {
    private Agg() {
    }

    /** One row per group. A group with no non-null value gives 0 for sum and count, else null. */
    static Column aggregate(Expr e, Column arg, int[][] groups) {
        String op = e.op();
        int g = groups.length;
        DataType rt = resultType(op, arg.type());
        Out o = new Out(e.outputName(), rt, g);
        for (int k = 0; k < g; k++) {
            int[] rows = groups[k];
            if (op.equals("first") || op.equals("last")) {
                if (rows.length > 0) {
                    o.copy(k, arg, op.equals("first") ? rows[0] : rows[rows.length - 1]);
                }
                continue;
            }
            int[] ok = nonNull(arg, rows);
            switch (op) {
                case "count" -> o.set(k, (long) ok.length);
                case "n_unique" -> o.set(k, (long) distinct(arg, ok));
                case "sum" -> {
                    if (arg.type() == DataType.INT64) {
                        long s = 0;
                        for (int r : ok) {
                            try {
                                s = Math.addExact(s, arg.getLong(r));
                            } catch (ArithmeticException ex) {
                                throw new MathException("integer overflow in sum");
                            }
                        }
                        o.set(k, s);
                    } else {
                        o.set(k, ok.length == 0 ? 0.0 : Reduce.sum(vec(arg, ok)));
                    }
                }
                case "min", "max" -> minMax(op.equals("min"), arg, ok, o, k);
                default -> {
                    if (ok.length == 0) {
                        continue;
                    }
                    Vec v = vec(arg, ok);
                    switch (op) {
                        case "mean" -> o.set(k, Moments.mean(v));
                        case "median" -> o.set(k, Quantiles.median(v));
                        case "quantile" -> o.set(k, Quantiles.quantile(v, e.dbl("p"), QuantileRule.valueOf(e.str("rule"))));
                        default -> {
                            int ddof = (int) e.lng("ddof");
                            if (ok.length > ddof) {
                                o.set(k, op.equals("std") ? Moments.stdDev(v, ddof) : Moments.variance(v, ddof));
                            }
                        }
                    }
                }
            }
        }
        return o.build();
    }

    static DataType resultType(String op, DataType in) {
        return switch (op) {
            case "count", "n_unique", "len" -> DataType.INT64;
            case "mean", "median", "quantile", "std", "var" -> DataType.FLOAT64;
            default -> in;
        };
    }

    private static int[] nonNull(Column c, int[] rows) {
        int k = 0;
        int[] t = new int[rows.length];
        for (int r : rows) {
            if (!c.isNull(r)) {
                t[k++] = r;
            }
        }
        return java.util.Arrays.copyOf(t, k);
    }

    private static Vec vec(Column c, int[] rows) {
        double[] v = new double[rows.length];
        for (int i = 0; i < v.length; i++) {
            v[i] = c.getDouble(rows[i]);
        }
        return Vec.of(v);
    }

    private static int distinct(Column c, int[] rows) {
        Set<Object> s = new HashSet<>();
        for (int r : rows) {
            s.add(Keys.normal(c, r));
        }
        return s.size();
    }

    private static void minMax(boolean min, Column c, int[] rows, Out o, int k) {
        if (rows.length == 0) {
            return;
        }
        int best = rows[0];
        for (int i = 1; i < rows.length; i++) {
            int cmp = Keys.compareValues(c, rows[i], best);
            if (min ? cmp < 0 : cmp > 0) {
                best = rows[i];
            }
        }
        o.copy(k, c, best);
    }
}
