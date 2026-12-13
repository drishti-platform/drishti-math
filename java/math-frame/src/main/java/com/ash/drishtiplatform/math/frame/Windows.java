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

/** Window expressions: rolling statistics over the last rows, the running sum, the shift. They work down the rows in frame order. */
final class Windows {
    private Windows() {
    }

    static Column apply(Expr e, Column a) {
        String op = e.op();
        int n = a.length();
        if (op.equals("shift")) {
            int k = (int) e.lng("n");
            Out o = new Out(a.name(), a.type(), n);
            for (int i = 0; i < n; i++) {
                int src = i - k;
                if (src >= 0 && src < n) {
                    o.copy(i, a, src);
                }
            }
            return o.build();
        }
        if (!a.type().isNumeric()) {
            throw new MathException("'" + op + "' needs numbers, not " + a.type().jsonName());
        }
        if (op.equals("cum_sum")) {
            return cumSum(a);
        }
        int w = (int) e.lng("window");
        boolean ints = a.type() == DataType.INT64 && (op.equals("rolling_sum") || op.equals("rolling_min") || op.equals("rolling_max"));
        Out o = new Out(a.name(), ints ? DataType.INT64 : DataType.FLOAT64, n);
        double[] buf = new double[w];
        for (int i = w - 1; i < n; i++) {
            boolean nulls = false;
            for (int j = 0; j < w; j++) {
                nulls |= a.isNull(i - w + 1 + j);
                buf[j] = nulls ? 0 : a.getDouble(i - w + 1 + j);
            }
            if (nulls) {
                continue;
            }
            if (ints) {
                long r = a.getLong(i - w + 1);
                for (int j = 1; j < w; j++) {
                    long x = a.getLong(i - w + 1 + j);
                    try {
                        r = switch (op) {
                            case "rolling_sum" -> Math.addExact(r, x);
                            case "rolling_min" -> Math.min(r, x);
                            default -> Math.max(r, x);
                        };
                    } catch (ArithmeticException ex) {
                        throw new MathException("integer overflow in rolling_sum");
                    }
                }
                o.set(i, r);
                continue;
            }
            Vec v = Vec.of(buf.clone());
            switch (op) {
                case "rolling_sum" -> o.set(i, Reduce.sum(v));
                case "rolling_mean" -> o.set(i, Moments.mean(v));
                case "rolling_min" -> o.set(i, extreme(buf, true));
                case "rolling_max" -> o.set(i, extreme(buf, false));
                default -> {
                    if (w > 1) {
                        o.set(i, Moments.stdDev(v, 1));
                    }
                }
            }
        }
        return o.build();
    }

    private static double extreme(double[] v, boolean min) {
        double r = v[0];
        for (int i = 1; i < v.length; i++) {
            int c = Double.compare(v[i], r);
            if (min ? c < 0 : c > 0) {
                r = v[i];
            }
        }
        return r;
    }

    private static Column cumSum(Column a) {
        int n = a.length();
        Out o = new Out(a.name(), a.type(), n);
        long ls = 0;
        double ds = 0;
        for (int i = 0; i < n; i++) {
            if (a.isNull(i)) {
                continue;
            }
            if (a.type() == DataType.INT64) {
                try {
                    ls = Math.addExact(ls, a.getLong(i));
                } catch (ArithmeticException ex) {
                    throw new MathException("integer overflow in cum_sum");
                }
                o.set(i, ls);
            } else {
                ds += a.getDouble(i);
                o.set(i, ds);
            }
        }
        return o.build();
    }
}
