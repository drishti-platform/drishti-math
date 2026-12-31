/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.testsupport;

import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Sorting;
import com.ash.drishtiplatform.math.core.TotalOrder;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.descriptive.Ranks;
import com.ash.drishtiplatform.math.stats.descriptive.Summary;
import com.ash.drishtiplatform.math.stats.descriptive.TieRule;
import com.ash.drishtiplatform.math.stats.series.Series;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * The writer of the analytics kernel vectors of the Rust crate ({@code rust/vectors/kernel/*.jsonl} and their {@code SHA256SUMS}).
 * Every expected value comes from the drishti-math functions: moments and minmax from {@code Moments.summary}; one-key orders from
 * {@code Sorting.argsort} / {@code Sorting.topK}; ranks from {@code Ranks.rank} per partition; rolling extremes from
 * {@code Series.rollingMin} / {@code rollingMax}; differences from {@code Series.difference}; every sum (group, pivot, block, prefix,
 * window) as {@code Reduce.sum} of the terms the definition keeps. Where a kernel goes past its Java twin (missing values, masks,
 * descending orders, several keys, dense ranks, NaN, partitions, partial windows) the row follows the stated definition, and the writer
 * proves that definition equal to the twin on every input the twin accepts. Each row names its source. Doubles are 16 hex digits of
 * their IEEE bits (NaN canonical); bitmaps are hex bytes, least significant bit first; a long input may be {@code {"seed": s, "n": n}},
 * the shared generator. Run by {@code KernelVectorsTest}; {@code -Dkernel.vectors.write=true} writes the files.
 */
public final class KernelVectors {
    private static final HexFormat HEX = HexFormat.of();

    private KernelVectors() {
    }

    /** Writes every file into the folder. */
    public static void main(String[] args) throws IOException {
        write(Path.of(args[0]));
    }

    /** Writes every file into the folder. */
    public static void write(Path dir) throws IOException {
        Files.createDirectories(dir);
        for (Map.Entry<String, String> e : files().entrySet()) {
            Files.writeString(dir.resolve(e.getKey()), e.getValue(), StandardCharsets.UTF_8);
        }
    }

    /** The content of every file by name, {@code SHA256SUMS} included. */
    public static Map<String, String> files() {
        Map<String, String> f = new TreeMap<>();
        f.put("moments.bits.jsonl", moments());
        f.put("group.bits.jsonl", groups());
        f.put("order.bits.jsonl", orders());
        f.put("rank.bits.jsonl", ranks());
        f.put("keys.jsonl", keys());
        f.put("window.bits.jsonl", windows());
        f.put("refusals.jsonl", refusals());
        StringBuilder sums = new StringBuilder("# SHA-256 of the analytics kernel vector files (sha256sum format; lines starting with # are comments)\n");
        for (Map.Entry<String, String> e : f.entrySet()) {
            sums.append(sha256(e.getValue())).append("  ").append(e.getKey()).append('\n');
        }
        Map<String, String> all = new LinkedHashMap<>(f);
        all.put("SHA256SUMS", sums.toString());
        return all;
    }

    // ---------------------------------------------------------------- the shared generator and the JSON words

    /** The shared input generator: SplitMix64, then {@code (u - 0.4) * 2^((z & 63) - 32)} with {@code u} the top 53 bits. */
    static double[] gen(long seed, int n) {
        double[] out = new double[n];
        long s = seed;
        for (int i = 0; i < n; i++) {
            s += 0x9E3779B97F4A7C15L;
            long z = s;
            z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
            z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
            z ^= z >>> 31;
            double u = (z >>> 11) * (1.0 / (1L << 53));
            long e = (z & 63) - 32;
            out[i] = (u - 0.4) * Double.longBitsToDouble((e + 1023) << 52);
        }
        return out;
    }

    /** A column: values, the JSON that gives them, and the present flags ({@code null}: every row present). */
    record Col(double[] x, String json, boolean[] valid) {
        int n() {
            return x.length;
        }

        boolean ok(int i) {
            return valid == null || valid[i];
        }

        Col with(boolean[] v) {
            return new Col(x, json, v);
        }
    }

    static Col explicit(double... x) {
        return new Col(x, ds(x), null);
    }

    static Col seeded(long seed, int n) {
        return new Col(gen(seed, n), "{\"seed\":" + seed + ",\"n\":" + n + "}", null);
    }

    /** Flags with row {@code i} cleared when {@code i % k == phase}. */
    static boolean[] every(int n, int k, int phase) {
        boolean[] f = new boolean[n];
        for (int i = 0; i < n; i++) {
            f[i] = i % k != phase;
        }
        return f;
    }

    static boolean[] flags(int n, boolean on) {
        boolean[] f = new boolean[n];
        Arrays.fill(f, on);
        return f;
    }

    static String hex(double v) {
        return Double.isNaN(v) ? "7ff8000000000000" : String.format("%016x", Double.doubleToRawLongBits(v));
    }

    static String d(double v) {
        return "\"" + hex(v) + "\"";
    }

    static String ds(double[] a) {
        StringBuilder b = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            b.append(i == 0 ? "" : ",").append(d(a[i]));
        }
        return b.append(']').toString();
    }

    static String ns(long[] a) {
        StringBuilder b = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            b.append(i == 0 ? "" : ",").append(a[i]);
        }
        return b.append(']').toString();
    }

    static String ns(int[] a) {
        return ns(Arrays.stream(a).asLongStream().toArray());
    }

    static String q(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    /** A bitmap as hex bytes, or {@code null} for no bitmap. */
    static String bm(boolean[] f) {
        if (f == null) {
            return null;
        }
        byte[] b = new byte[(f.length + 7) / 8];
        for (int i = 0; i < f.length; i++) {
            if (f[i]) {
                b[i >> 3] |= (byte) (1 << (i & 7));
            }
        }
        return q(HEX.formatHex(b));
    }

    /** An ordered JSON object; a {@code null} value leaves its key out. */
    static final class O {
        private final StringBuilder b = new StringBuilder("{");
        private boolean first = true;

        O put(String k, String raw) {
            if (raw != null) {
                b.append(first ? "" : ",").append(q(k)).append(':').append(raw);
                first = false;
            }
            return this;
        }

        O put(String k, long v) {
            return put(k, Long.toString(v));
        }

        O put(String k, boolean v) {
            return put(k, Boolean.toString(v));
        }

        String done() {
            return b.append('}').toString();
        }
    }

    static String row(String fn, String name, String source, O in, O expect) {
        return new O().put("fn", q(fn)).put("name", q(name)).put("source", q(source)).put("in", in.done()).put("expect", expect.done()).done() + "\n";
    }

    static double sum(List<Double> terms) {
        double[] a = new double[terms.size()];
        for (int i = 0; i < a.length; i++) {
            a[i] = terms.get(i);
        }
        return Reduce.sum(Vec.of(a));
    }

    static String sha256(String text) {
        try {
            return HEX.formatHex(MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    static void check(boolean same, String what) {
        if (!same) {
            throw new IllegalStateException("the stated definition differs from its Java twin: " + what);
        }
    }

    static boolean sameBits(double a, double b) {
        return Double.isNaN(a) ? Double.isNaN(b) : Double.doubleToRawLongBits(a) == Double.doubleToRawLongBits(b);
    }

    // ---------------------------------------------------------------- moments and minmax

    private static String moments() {
        List<Object[]> sets = new ArrayList<>();
        sets.add(new Object[] {"empty", explicit()});
        sets.add(new Object[] {"one value", explicit(2.5)});
        sets.add(new Object[] {"signed zeros among values", explicit(1, -0.0, 0.0, -3.25, 7)});
        sets.add(new Object[] {"a NaN", explicit(1, Double.NaN, 2)});
        sets.add(new Object[] {"both infinities", explicit(1, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 2)});
        sets.add(new Object[] {"infinity first", explicit(Double.POSITIVE_INFINITY, 1)});
        sets.add(new Object[] {"signed zeros only", explicit(-0.0, 0.0, -0.0)});
        sets.add(new Object[] {"127 values", seeded(11, 127)});
        sets.add(new Object[] {"128 values", seeded(12, 128)});
        sets.add(new Object[] {"129 values", seeded(13, 129)});
        sets.add(new Object[] {"1000 values", seeded(14, 1000)});
        double[] big = gen(15, 300);
        for (int i = 0; i < big.length; i++) {
            big[i] = 1e9 + big[i] % 1.0;
        }
        sets.add(new Object[] {"300 values near 1e9", explicit(big)});
        StringBuilder out = new StringBuilder();
        for (String fn : new String[] {"moments", "minmax"}) {
            for (Object[] s : sets) {
                Col c = (Col) s[1];
                int n = c.n();
                for (int variant = 0; variant < 3; variant++) {
                    Col col = variant == 0 ? c : c.with(every(n, 3, 1));
                    boolean[] mask = variant == 2 ? every(n, 4, 0) : null;
                    List<Double> kept = new ArrayList<>();
                    for (int i = 0; i < n; i++) {
                        if ((mask == null || mask[i]) && col.ok(i)) {
                            kept.add(col.x()[i]);
                        }
                    }
                    Summary sm = Moments.summary(Vec.of(kept.stream().mapToDouble(Double::doubleValue).toArray()));
                    String name = s[0] + (variant == 0 ? "" : variant == 1 ? ", every third row missing" : ", every third row missing, mask");
                    O in = new O().put("x", col.json()).put("validity", bm(col.valid())).put("mask", bm(mask));
                    O e = new O();
                    if (fn.equals("moments")) {
                        e.put("count", sm.count()).put("mean", d(sm.mean())).put("min", d(sm.min())).put("max", d(sm.max()))
                                .put("var_sample", d(sm.sampleVariance())).put("var_population", d(sm.populationVariance()));
                        out.append(row(fn, name, "Moments.summary of the present values the mask keeps", in, e));
                    } else {
                        e.put("min", d(sm.min())).put("max", d(sm.max())).put("count", sm.count());
                        out.append(row(fn, name, "Moments.summary (count, min, max) of the present values the mask keeps", in, e));
                    }
                }
            }
        }
        return out.toString();
    }

    // ---------------------------------------------------------------- group aggregates, pivots, block sums

    /** One data set of group aggregates. */
    record GroupSet(String name, Col x, long[] keys, boolean[] keyValid, int groups, Col w, boolean[] mask) {
    }

    private static String groups() {
        List<GroupSet> sets = new ArrayList<>();
        double inf = Double.POSITIVE_INFINITY;
        sets.add(new GroupSet("small: signed zeros, NaN, infinity, missing keys and values, mask",
                explicit(1, -0.0, 3, Double.NaN, 0.0, inf, 2.5, -1, 4, 9, 1e300, -2).with(every(12, 5, 4)),
                new long[] {0, 1, 0, 2, 1, 1, 0, 2, 0, 1, 2, 0}, every(12, 7, 6), 4,
                explicit(2, 0.5, -1, 3, 1, 2, 0.25, 4, -0.5, 1, 1, 2).with(every(12, 6, 2)), every(12, 9, 8)));
        int[] sizes = {0, 1, 128, 129, 1000};
        int n1 = Arrays.stream(sizes).sum();
        long[] k1 = new long[n1];
        int at = 0;
        for (int g = 0; g < sizes.length; g++) {
            for (int t = 0; t < sizes[g]; t++) {
                k1[at++] = g;
            }
        }
        for (int i = n1 - 1; i > 0; i--) { // a fixed shuffle (Fisher-Yates over a linear congruence)
            int j = (int) ((i * 2654435761L + 12345) % (i + 1));
            long t = k1[i];
            k1[i] = k1[j];
            k1[j] = t;
        }
        sets.add(new GroupSet("groups of 0, 1, 128, 129, 1000 terms", seeded(21, n1), k1, null, 5, seeded(22, n1), null));
        sets.add(new GroupSet("every value missing", explicit(1, 2, 3, 4, 5).with(flags(5, false)), new long[] {0, 1, 0, 1, 0}, null, 2,
                explicit(1, 1, 1, 1, 1), null));
        long[] k3 = new long[300];
        sets.add(new GroupSet("one group of 300 rows, missing values and weights, mask", seeded(23, 300).with(every(300, 7, 3)), k3, null, 1,
                seeded(24, 300).with(every(300, 11, 5)), every(300, 5, 0)));
        sets.add(new GroupSet("cancellation", explicit(1e16, 1, -1e16, 1, 3, 1e16, -1e16, 0.5, 1, -0.0),
                new long[] {0, 0, 0, 0, 1, 1, 1, 1, 0, 1}, null, 2, explicit(1, 1, 1, 1, 2, 2, 2, 2, 1, 1), null));
        String[] aggs = {"count", "sum", "min", "max", "mean", "var", "wsum"};
        StringBuilder out = new StringBuilder();
        for (GroupSet s : sets) {
            for (int config = 0; config < 13; config++) {
                int agg = config < 6 ? config : config < 12 ? config - 6 : 6;
                boolean weights = config >= 6;
                O in = new O().put("x", s.x().json()).put("validity", bm(s.x().valid())).put("keys", ns(s.keys()))
                        .put("key_validity", bm(s.keyValid())).put("groups", s.groups()).put("agg", agg).put("mask", bm(s.mask()));
                if (weights) {
                    in.put("w", s.w().json()).put("w_validity", bm(s.w().valid()));
                }
                double[][] r = groupAgg(s, agg, weights);
                long[] counts = new long[s.groups()];
                for (int g = 0; g < counts.length; g++) {
                    counts[g] = (long) r[1][g];
                }
                String name = s.name() + ": " + aggs[agg] + (weights && agg != 6 ? ", rows without a weight left out" : "");
                String source = switch (agg) {
                    case 0 -> "term counts";
                    case 2, 3 -> "Math.min / Math.max fold of each group's terms in row order";
                    case 5 -> "Reduce.sum of (v - Reduce.sum / count)^2 over each group's terms, over count - 1";
                    case 6 -> "Reduce.sum of w * v over each group's terms";
                    default -> "Reduce.sum of each group's terms in row order";
                };
                out.append(row("group_agg", name, source, in, new O().put("values", ds(r[0])).put("counts", ns(counts))));
            }
        }
        pivots(out);
        blocks(out);
        return out.toString();
    }

    /** The aggregate and the term count of each group, by the definition. */
    private static double[][] groupAgg(GroupSet s, int agg, boolean weights) {
        int g = s.groups();
        List<List<Double>> terms = new ArrayList<>();
        for (int k = 0; k < g; k++) {
            terms.add(new ArrayList<>());
        }
        for (int i = 0; i < s.x().n(); i++) {
            if (s.mask() != null && !s.mask()[i]) {
                continue;
            }
            if (s.keyValid() != null && !s.keyValid()[i]) {
                continue;
            }
            if (!s.x().ok(i) || (weights && !s.w().ok(i))) {
                continue;
            }
            double v = s.x().x()[i];
            terms.get((int) s.keys()[i]).add(agg == 6 ? s.w().x()[i] * v : v);
        }
        double[] vals = new double[g];
        double[] counts = new double[g];
        for (int k = 0; k < g; k++) {
            List<Double> t = terms.get(k);
            int c = t.size();
            counts[k] = c;
            double sm = sum(t);
            vals[k] = switch (agg) {
                case 0 -> c;
                case 2, 3 -> {
                    double best = Double.NaN;
                    for (int j = 0; j < c; j++) {
                        best = j == 0 ? t.get(j) : agg == 2 ? Math.min(best, t.get(j)) : Math.max(best, t.get(j));
                    }
                    yield best;
                }
                case 4 -> c == 0 ? Double.NaN : sm / c;
                case 5 -> {
                    double m = c == 0 ? 0.0 : sm / c;
                    List<Double> sq = new ArrayList<>();
                    for (double v : t) {
                        double dv = v - m;
                        sq.add(dv * dv);
                    }
                    yield c < 2 ? Double.NaN : sum(sq) / (c - 1);
                }
                default -> sm;
            };
        }
        return new double[][] {vals, counts};
    }

    private static void pivots(StringBuilder out) {
        record P(String name, Col x, long[] rk, boolean[] rv, long[] ck, int rows, int cols, boolean[] mask) {
        }
        List<P> ps = new ArrayList<>();
        ps.add(new P("3 by 2 with an empty cell, missing row codes and values, mask", explicit(1, 2, -0.0, 4, 5, 6, 7, 8, 0.0).with(every(9, 4, 2)),
                new long[] {0, 1, 0, 2, 1, 0, 2, 0, 1}, every(9, 5, 3), new long[] {0, 1, 0, 0, 1, 1, 0, 0, 1}, 3, 2, every(9, 8, 7)));
        long[] rk = new long[500];
        long[] ck = new long[500];
        for (int i = 0; i < 500; i++) {
            rk[i] = (i * 7L) % 4;
            ck[i] = (i * 5L) % 3;
        }
        ps.add(new P("500 rows into 4 by 3", seeded(31, 500), rk, null, ck, 4, 3, null));
        ps.add(new P("every value missing", explicit(1, 2, 3).with(flags(3, false)), new long[] {0, 1, 0}, null, new long[] {0, 0, 1}, 2, 2, null));
        ps.add(new P("one cell", explicit(3, 1e16, -1e16, 1), new long[] {0, 0, 0, 0}, null, new long[] {0, 0, 0, 0}, 1, 1, null));
        ps.add(new P("NaN and infinities", explicit(Double.NaN, 1, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 2, -0.0),
                new long[] {0, 0, 1, 1, 1, 0}, null, new long[] {0, 1, 0, 0, 1, 1}, 2, 2, null));
        for (P p : ps) {
            int cells = p.rows() * p.cols();
            List<List<Double>> t = new ArrayList<>();
            for (int c = 0; c < cells; c++) {
                t.add(new ArrayList<>());
            }
            for (int i = 0; i < p.x().n(); i++) {
                if ((p.mask() != null && !p.mask()[i]) || (p.rv() != null && !p.rv()[i]) || !p.x().ok(i)) {
                    continue;
                }
                t.get((int) (p.rk()[i] * p.cols() + p.ck()[i])).add(p.x().x()[i]);
            }
            double[] sums = new double[cells];
            long[] counts = new long[cells];
            for (int c = 0; c < cells; c++) {
                sums[c] = sum(t.get(c));
                counts[c] = t.get(c).size();
            }
            O in = new O().put("x", p.x().json()).put("validity", bm(p.x().valid())).put("row_keys", ns(p.rk())).put("row_validity", bm(p.rv()))
                    .put("column_keys", ns(p.ck())).put("rows", p.rows()).put("columns", p.cols()).put("mask", bm(p.mask()));
            out.append(row("group_pivot", p.name(), "Reduce.sum of each cell's values in row order", in, new O().put("sums", ds(sums)).put("counts", ns(counts))));
        }
    }

    private static void blocks(StringBuilder out) {
        record B(String name, double[] block, int positions, int scenarios, long[] codes, boolean[] cv, int groups) {
        }
        List<B> bs = new ArrayList<>();
        bs.add(new B("3 positions, 4 scenarios, an empty group", new double[] {1, 2, 3, 4, 10, 20, 30, 40, -0.5, 0.25, 1e16, -0.0}, 3, 4,
                new long[] {1, 0, 1}, null, 3));
        double[] g = gen(41, 129 * 3);
        long[] codes = new long[129];
        for (int j = 0; j < 129; j++) {
            codes[j] = j % 4;
        }
        bs.add(new B("129 positions, 3 scenarios, a missing code", g, 129, 3, codes, every(129, 50, 17), 4));
        bs.add(new B("no scenarios", new double[0], 1, 0, new long[] {1}, null, 2));
        bs.add(new B("NaN, infinities and signed zeros", new double[] {Double.NaN, 1, Double.POSITIVE_INFINITY, -0.0, Double.NEGATIVE_INFINITY, -0.0, 2, 3},
                4, 2, new long[] {0, 1, 1, 0}, null, 2));
        for (B b : bs) {
            double[] vals = new double[b.groups() * b.scenarios()];
            for (int k = 0; k < b.groups(); k++) {
                for (int s = 0; s < b.scenarios(); s++) {
                    List<Double> t = new ArrayList<>();
                    for (int j = 0; j < b.positions(); j++) {
                        if ((b.cv() == null || b.cv()[j]) && b.codes()[j] == k) {
                            t.add(b.block()[j * b.scenarios() + s]);
                        }
                    }
                    vals[k * b.scenarios() + s] = sum(t);
                }
            }
            O in = new O().put("block", new O().put("values", ds(b.block())).put("rows", b.positions()).put("width", b.scenarios()).done())
                    .put("codes", ns(b.codes())).put("code_validity", bm(b.cv())).put("groups", b.groups());
            out.append(row("matrix_group_sum", b.name(), "Reduce.sum of each group's positions in position order, per scenario", in,
                    new O().put("values", ds(vals))));
        }
    }

    // ---------------------------------------------------------------- orders

    /** One key of an order: kind {@code f64}, {@code i64} or {@code u32} (u32 codes held as longs). */
    record Key(String kind, double[] f, long[] l, boolean[] valid, boolean desc, boolean nullsFirst, String json) {
        int cmp(int a, int b) {
            boolean pa = valid == null || valid[a];
            boolean pb = valid == null || valid[b];
            if (!pa || !pb) {
                return pa == pb ? 0 : !pa ? (nullsFirst ? -1 : 1) : (nullsFirst ? 1 : -1);
            }
            int o = kind.equals("f64") ? Long.compare(TotalOrder.key(f[a]), TotalOrder.key(f[b])) : Long.compare(l[a], l[b]);
            return desc ? -o : o;
        }

        String describe() {
            return kind + (desc ? " desc" : " asc") + (valid == null ? "" : nullsFirst ? " nulls first" : " nulls last");
        }

        O jsonOf() {
            return new O().put("kind", q(kind)).put("values", json).put("validity", bm(valid)).put("descending", desc).put("nulls_first", nullsFirst);
        }
    }

    static int[] argsort(List<Key> keys, int n, boolean[] mask) {
        List<Integer> rows = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            if (mask == null || mask[i]) {
                rows.add(i);
            }
        }
        Comparator<Integer> c = (a, b) -> {
            for (Key k : keys) {
                int o = k.cmp(a, b);
                if (o != 0) {
                    return o;
                }
            }
            return Integer.compare(a, b);
        };
        rows.sort(c);
        return rows.stream().mapToInt(Integer::intValue).toArray();
    }

    private static String orders() {
        int[] sizes = {0, 1, 3, 64, 128, 129, 300, 1000};
        StringBuilder sorts = new StringBuilder();
        StringBuilder tops = new StringBuilder();
        for (int n : sizes) {
            double[] f = gen(1000 + n, n);
            String fj;
            if (n <= 300) {
                for (int i = 1; i < n; i++) {
                    if (i % 7 == 0) {
                        f[i] = f[i - 1];
                    }
                    if (i % 11 == 0) {
                        f[i] = 0.0;
                    }
                    if (i % 13 == 0) {
                        f[i] = -0.0;
                    }
                    if (i % 17 == 0) {
                        f[i] = Double.NaN;
                    }
                    if (i % 19 == 0) {
                        f[i] = Double.POSITIVE_INFINITY;
                    }
                    if (i % 23 == 0) {
                        f[i] = Double.NEGATIVE_INFINITY;
                    }
                }
                fj = ds(f);
            } else {
                fj = "{\"seed\":" + (1000 + n) + ",\"n\":" + n + "}";
            }
            long[] l = new long[n];
            long[] u = new long[n];
            for (int i = 0; i < n; i++) {
                l[i] = ((i * 7919L) % 41 - 20) * 123456789L;
                u[i] = (i * 31L) % 9;
            }
            boolean[] fv = every(n, 5, 4);
            boolean[] lv = every(n, 6, 1);
            boolean[] uv = every(n, 8, 3);
            boolean[] mask = every(n, 3, 2);
            String lj = ns(l);
            String uj = ns(u);
            List<Object[]> sets = new ArrayList<>();
            sets.add(new Object[] {List.of(new Key("f64", f, null, null, false, false, fj)), null});
            sets.add(new Object[] {List.of(new Key("f64", f, null, null, true, false, fj)), null});
            sets.add(new Object[] {List.of(new Key("f64", f, null, fv, false, true, fj)), null});
            sets.add(new Object[] {List.of(new Key("f64", f, null, fv, true, true, fj)), mask});
            sets.add(new Object[] {List.of(new Key("i64", null, l, lv, false, false, lj)), null});
            sets.add(new Object[] {List.of(new Key("u32", null, u, uv, true, true, uj)), null});
            sets.add(new Object[] {List.of(new Key("u32", null, u, null, false, false, uj), new Key("f64", f, null, null, true, false, fj)), null});
            sets.add(new Object[] {List.of(new Key("i64", null, l, lv, true, true, lj), new Key("u32", null, u, uv, false, false, uj),
                    new Key("f64", f, null, fv, false, false, fj)), mask});
            for (int ks = 0; ks < sets.size(); ks++) {
                @SuppressWarnings("unchecked")
                List<Key> keys = (List<Key>) sets.get(ks)[0];
                boolean[] m = (boolean[]) sets.get(ks)[1];
                int[] order = argsort(keys, n, m);
                StringBuilder kj = new StringBuilder("[");
                StringBuilder desc = new StringBuilder();
                for (Key k : keys) {
                    kj.append(kj.length() == 1 ? "" : ",").append(k.jsonOf().done());
                    desc.append(desc.length() == 0 ? "" : ", ").append(k.describe());
                }
                kj.append(']');
                String name = n + " rows, " + desc + (m == null ? "" : ", mask");
                String source = "the stated order (TotalOrder for numbers, missing values by nulls_first, then row)";
                if (ks == 0) {
                    check(Arrays.equals(order, Sorting.argsort(Vec.of(f))), "argsort " + name);
                    source = "Sorting.argsort";
                }
                O in = new O().put("keys", kj.toString()).put("mask", bm(m));
                sorts.append(row("argsort", name, source, in, new O().put("index", ns(order))));
                for (int k : new int[] {0, 1, 5, 128, 129, n}) {
                    if (k > n) {
                        continue;
                    }
                    int[] top = Arrays.copyOf(order, Math.min(k, order.length));
                    String ts = "the first k rows of the stated order";
                    if (ks <= 1) {
                        check(Arrays.equals(top, Sorting.topK(Vec.of(f), k, ks == 1)), "topk " + name + " k=" + k);
                        ts = ks == 0 ? "Sorting.topK, smallest" : "Sorting.topK, largest";
                    }
                    O tin = new O().put("keys", kj.toString()).put("mask", bm(m)).put("k", k);
                    tops.append(row("topk", name + ", k = " + k, ts, tin, new O().put("index", ns(top))));
                }
            }
        }
        return sorts.append(tops).toString();
    }

    // ---------------------------------------------------------------- ranks

    private static final TieRule[] RULES = {TieRule.MIN, TieRule.MAX, null, TieRule.ORDINAL, TieRule.AVERAGE};

    private static String ranks() {
        record R(String name, Col x, long[] part) {
        }
        List<R> rs = new ArrayList<>();
        double nan = Double.NaN;
        double inf = Double.POSITIVE_INFINITY;
        rs.add(new R("no rows", explicit(), null));
        rs.add(new R("one row", explicit(2.5), null));
        rs.add(new R("ties", explicit(3, 1, 3, 2, 1, 3), null));
        rs.add(new R("signed zeros tie", explicit(0.0, -0.0, 0.0, 1, -1, -0.0), null));
        rs.add(new R("NaN values tie", explicit(2, nan, 1, nan, 2), null));
        rs.add(new R("infinities", explicit(inf, -inf, 1, inf, -inf, 0), null));
        rs.add(new R("missing values", explicit(5, 1e300, 5, nan, 4).with(every(5, 2, 1)), null));
        rs.add(new R("partitions", explicit(1, 2, 3, 1, 2, 3, 1), new long[] {0, 1, 0, 1, 0, 1, 2}));
        rs.add(new R("partitions, NaN, signed zeros, a missing value", explicit(nan, 1, 1, nan, 2, -0.0, 0.0, 3).with(every(8, 7, 6)),
                new long[] {1, 1, 0, 0, 1, 0, 0, 1}));
        rs.add(new R("129 rows of 11 tied values", explicit(fill(129, i -> (i * 37 % 11) - 5.0)), null));
        double[] r10 = fill(300, i -> ((i * 53 % 17) - 8) * 0.25);
        for (int i = 0; i < 300; i += 29) {
            r10[i] = -0.0;
        }
        rs.add(new R("300 rows, ties and signed zeros", explicit(r10), null));
        rs.add(new R("1000 distinct rows", seeded(77, 1000), null));
        rs.add(new R("300 rows in 5 partitions, missing values", explicit(fill(300, i -> i * 13 % 23)).with(every(300, 10, 9)),
                lfill(300, i -> i * 7L % 5)));
        rs.add(new R("every value missing", explicit(1, 2, 3, 4).with(flags(4, false)), null));
        rs.add(new R("all equal", explicit(7, 7, 7, 7), null));
        rs.add(new R("partition codes 0 and 2 only", explicit(4, 4, 1, 2, 1, 4), new long[] {0, 2, 0, 2, 0, 2}));
        rs.add(new R("1000 rows in 7 partitions, ties, missing values", explicit(fill(1000, i -> i * 101 % 37)).with(every(1000, 13, 12)),
                lfill(1000, i -> i % 7)));
        rs.add(new R("NaN and infinities in partitions", explicit(nan, inf, -inf, nan, 0.0, -0.0), new long[] {0, 0, 0, 1, 1, 1}));
        rs.add(new R("two equal", explicit(1, 1), null));
        double[] r19 = gen(5, 129);
        for (int i = 0; i < 129; i += 9) {
            r19[i] = nan;
        }
        rs.add(new R("129 rows, NaN every ninth, 2 partitions", explicit(r19), lfill(129, i -> i % 2)));
        String[] methods = {"min", "max", "dense", "ordinal", "average"};
        StringBuilder out = new StringBuilder();
        for (R r : rs) {
            for (int method = 0; method < 5; method++) {
                for (boolean desc : new boolean[] {false, true}) {
                    int n = r.x().n();
                    double[] vals = new double[n];
                    boolean[] present = new boolean[n];
                    boolean twin = rank(r.x(), r.part(), desc, method, vals, present);
                    O in = new O().put("x", r.x().json()).put("validity", bm(r.x().valid())).put("descending", desc).put("method", method)
                            .put("partition", r.part() == null ? null : ns(r.part()));
                    String name = r.name() + ", " + methods[method] + (desc ? ", descending" : "");
                    String source = twin ? "Ranks.rank of each partition" + (desc ? " of the negated values" : "")
                            : "the stated ranks (TotalOrder, ties by == or both NaN, per partition)";
                    out.append(row("rank", name, source, in, new O().put("values", ds(vals)).put("present", bm(present))));
                }
            }
        }
        return out.toString();
    }

    interface IntToDouble {
        double at(int i);
    }

    interface IntToLong {
        long at(int i);
    }

    static double[] fill(int n, IntToDouble f) {
        double[] a = new double[n];
        for (int i = 0; i < n; i++) {
            a[i] = f.at(i);
        }
        return a;
    }

    static long[] lfill(int n, IntToLong f) {
        long[] a = new long[n];
        for (int i = 0; i < n; i++) {
            a[i] = f.at(i);
        }
        return a;
    }

    /** The stated ranks into vals/present; answers whether {@code Ranks.rank} gave the same on every partition. */
    private static boolean rank(Col x, long[] part, boolean desc, int method, double[] vals, boolean[] present) {
        int n = x.n();
        Key key = new Key("f64", x.x(), null, x.valid(), desc, false, null);
        List<Integer> idx = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            if (x.ok(i)) {
                idx.add(i);
            }
        }
        idx.sort((a, b) -> {
            int o = part == null ? 0 : Long.compare(part[a], part[b]);
            if (o == 0) {
                o = key.cmp(a, b);
            }
            return o != 0 ? o : Integer.compare(a, b);
        });
        boolean twin = RULES[method] != null;
        int start = 0;
        while (start < idx.size()) {
            long p = part == null ? 0 : part[idx.get(start)];
            int end = start;
            while (end < idx.size() && (part == null ? 0 : part[idx.get(end)]) == p) {
                end++;
            }
            double dense = 0;
            int t = start;
            while (t < end) {
                int u = t + 1;
                while (u < end && tied(x.x()[idx.get(t)], x.x()[idx.get(u)])) {
                    u++;
                }
                dense += 1;
                double lo = t - start + 1;
                double hi = u - start;
                for (int j = t; j < u; j++) {
                    int rowAt = idx.get(j);
                    vals[rowAt] = switch (method) {
                        case 0 -> lo;
                        case 1 -> hi;
                        case 2 -> dense;
                        case 3 -> lo + (j - t);
                        default -> (lo + hi) / 2.0;
                    };
                    present[rowAt] = true;
                }
                t = u;
            }
            if (twin) {
                List<Integer> rows = new ArrayList<>(idx.subList(start, end));
                rows.sort(Integer::compare);
                double[] v = new double[rows.size()];
                boolean hasNaN = false;
                for (int j = 0; j < v.length; j++) {
                    v[j] = desc ? -x.x()[rows.get(j)] : x.x()[rows.get(j)];
                    hasNaN |= Double.isNaN(v[j]);
                }
                if (hasNaN) {
                    twin = false;
                } else {
                    double[] java = Ranks.rank(Vec.of(v), RULES[method]);
                    for (int j = 0; j < v.length; j++) {
                        check(java[j] == vals[rows.get(j)], "rank row " + rows.get(j));
                    }
                }
            }
            start = end;
        }
        return twin;
    }

    static boolean tied(double a, double b) {
        return a == b || (Double.isNaN(a) && Double.isNaN(b));
    }

    // ---------------------------------------------------------------- keys and gathers

    private static String keys() {
        StringBuilder out = new StringBuilder();
        Object[][] combos = {
            {"one column", new long[][] {{0, 4, 2, 4}}, new boolean[][] {null}, new long[] {5}},
            {"two columns, missing codes in the second", new long[][] {{0, 2, 1, 2, 0}, {3, 0, 1, 2, 3}}, new boolean[][] {null, every(5, 3, 1)},
                new long[] {3, 4}},
            {"three columns, missing codes", new long[][] {{1, 0, 1, 1}, {2, 2, 0, 1}, {0, 1, 1, 0}}, new boolean[][] {every(4, 4, 3), null, every(4, 2, 0)},
                new long[] {2, 3, 2}},
            {"four columns, sizes multiplying to 2^32", new long[][] {{65535, 0, 1}, {65535, 0, 65534}, {0, 0, 0}, {0, 0, 0}},
                new boolean[][] {null, null, null, null}, new long[] {65536, 65536, 1, 1}},
            {"no rows", new long[][] {{}, {}}, new boolean[][] {null, null}, new long[] {2, 2}},
            {"every row missing", new long[][] {{0, 1}, {1, 0}}, new boolean[][] {flags(2, false), null}, new long[] {2, 2}},
            {"size one", new long[][] {{0, 0, 0}}, new boolean[][] {null}, new long[] {1}},
            {"300 rows, three columns", new long[][] {lfill(300, i -> i * 3L % 7), lfill(300, i -> i * 5L % 11), lfill(300, i -> i * 7L % 13)},
                new boolean[][] {every(300, 17, 4), null, every(300, 23, 9)}, new long[] {7, 11, 13}},
        };
        for (Object[] c : combos) {
            long[][] cols = (long[][]) c[1];
            boolean[][] vs = (boolean[][]) c[2];
            long[] sizes = (long[]) c[3];
            int n = cols[0].length;
            long[] codes = new long[n];
            boolean[] present = new boolean[n];
            rows:
            for (int i = 0; i < n; i++) {
                long code = 0;
                for (int j = 0; j < cols.length; j++) {
                    if (vs[j] != null && !vs[j][i]) {
                        continue rows;
                    }
                    code = code * sizes[j] + cols[j][i];
                }
                codes[i] = code;
                present[i] = true;
            }
            StringBuilder cj = new StringBuilder("[");
            StringBuilder vj = new StringBuilder("[");
            for (int j = 0; j < cols.length; j++) {
                cj.append(j == 0 ? "" : ",").append(ns(cols[j]));
                vj.append(j == 0 ? "" : ",").append(vs[j] == null ? "null" : bm(vs[j]));
            }
            O in = new O().put("columns", cj.append(']').toString()).put("validity", vj.append(']').toString()).put("sizes", ns(sizes));
            out.append(row("key_combine", (String) c[0], "the stated mixed-radix code ((c0 s1 + c1) s2 + c2) ...", in,
                    new O().put("codes", ns(codes)).put("present", bm(present))));
        }
        Object[][] compacts = {
            {"no rows", new long[] {}, null},
            {"codes seen again", new long[] {5, 3, 5, 9, 3}, null},
            {"missing codes", new long[] {7, 7, 2, 0, 2, 7}, every(6, 3, 0)},
            {"every code missing", new long[] {1, 2}, flags(2, false)},
            {"one code", new long[] {4, 4, 4}, null},
            {"the largest codes", new long[] {4294967295L, 0, 4294967294L, 4294967295L}, null},
            {"300 rows, 17 codes, missing codes", lfill(300, i -> (i * 11L + 5) % 17 * 1000), every(300, 19, 7)},
            {"already dense", new long[] {0, 1, 2, 1, 0}, null},
        };
        for (Object[] c : compacts) {
            long[] in = (long[]) c[1];
            boolean[] v = (boolean[]) c[2];
            Map<Long, Integer> dense = new LinkedHashMap<>();
            List<Long> firsts = new ArrayList<>();
            long[] codes = new long[in.length];
            boolean[] present = new boolean[in.length];
            for (int i = 0; i < in.length; i++) {
                if (v != null && !v[i]) {
                    continue;
                }
                if (!dense.containsKey(in[i])) {
                    dense.put(in[i], dense.size());
                    firsts.add((long) i);
                }
                codes[i] = dense.get(in[i]);
                present[i] = true;
            }
            out.append(row("key_compact", (String) c[0], "the stated dense codes in first-seen order", new O().put("codes", ns(in)).put("validity", bm(v)),
                    new O().put("codes", ns(codes)).put("present", bm(present)).put("first_rows", ns(firsts.stream().mapToLong(Long::longValue).toArray()))));
        }
        gathers(out);
        return out.toString();
    }

    private static void gathers(StringBuilder out) {
        double[] f = {1.5, -0.0, Double.NaN, Double.POSITIVE_INFINITY, 0.0, -2.25, 1e300, Double.NEGATIVE_INFINITY};
        long[] l = {0, -1, 9007199254740991L, -9007199254740991L, 42, 7, -123456789, 1};
        long[] u = {0, 1, 4294967295L, 17, 3, 3, 65536, 9};
        int[][] idx = {{}, {0}, {7, 6, 5, 4, 3, 2, 1, 0}, {2, 2, 2}, {0, 1, 2, 3, 4, 5, 6, 7}, {1, 3, 5, 7, 1}, {4}, {6, 0, 6, 0, 3}};
        boolean[][] vs = {null, null, every(8, 3, 1), null, every(8, 2, 0), flags(8, false), every(8, 5, 4), every(8, 4, 2)};
        String[] names = {"an empty index", "one row", "reversed, missing values", "a row repeated", "every row, every other missing",
            "every value missing", "one row, missing values elsewhere", "rows repeated, missing values"};
        for (String fn : new String[] {"gather_f64", "gather_i64", "gather_u32"}) {
            for (int c = 0; c < idx.length; c++) {
                int[] ix = idx[c];
                boolean[] v = vs[c];
                boolean[] present = new boolean[ix.length];
                double[] fv = new double[ix.length];
                long[] lv = new long[ix.length];
                for (int j = 0; j < ix.length; j++) {
                    present[j] = v == null || v[ix[j]];
                    fv[j] = present[j] ? f[ix[j]] : 0.0;
                    lv[j] = present[j] ? (fn.equals("gather_i64") ? l[ix[j]] : u[ix[j]]) : 0;
                }
                String xs = fn.equals("gather_f64") ? ds(f) : ns(fn.equals("gather_i64") ? l : u);
                O in = new O().put("x", xs).put("validity", bm(v)).put("index", ns(ix));
                O e = new O().put("values", fn.equals("gather_f64") ? ds(fv) : ns(lv)).put("present", bm(present));
                out.append(row(fn, names[c], "the stated gather (the value at each index; missing: 0, flag cleared)", in, e));
            }
        }
    }

    // ---------------------------------------------------------------- running figures

    /** The rows of every sequence, one sequence after the other. */
    static List<int[]> sequences(int n, long[] part, int[] order) {
        List<Integer> seq = new ArrayList<>();
        for (int j = 0; j < n; j++) {
            seq.add(order == null ? j : order[j]);
        }
        List<int[]> runs = new ArrayList<>();
        if (part == null) {
            if (n > 0) {
                runs.add(seq.stream().mapToInt(Integer::intValue).toArray());
            }
            return runs;
        }
        seq.sort(Comparator.comparingLong(r -> part[r])); // stable: the sequence order within a partition
        int s = 0;
        for (int t = 1; t <= seq.size(); t++) {
            if (t == seq.size() || part[seq.get(t)] != part[seq.get(t - 1)]) {
                runs.add(seq.subList(s, t).stream().mapToInt(Integer::intValue).toArray());
                s = t;
            }
        }
        return runs;
    }

    static int[] permutation(int n) {
        int p = 7;
        while (n > 1 && gcd(p, n) != 1) {
            p += 2;
        }
        int[] o = new int[n];
        for (int j = 0; j < n; j++) {
            o[j] = (int) ((long) j * p % n);
        }
        return o;
    }

    static int gcd(int a, int b) {
        return b == 0 ? a : gcd(b, a % b);
    }

    private static String windows() {
        double nan = Double.NaN;
        double inf = Double.POSITIVE_INFINITY;
        List<Object[]> cum = new ArrayList<>();
        cum.add(new Object[] {"one row", explicit(4.0)});
        cum.add(new Object[] {"NaN, signed zeros, infinities, cancellation, a missing value",
            explicit(1, nan, -0.0, 0.0, inf, 2, -inf, 3, 1e16, -1e16).with(every(10, 10, 5))});
        cum.add(new Object[] {"129 rows, missing values", seeded(51, 129).with(every(129, 8, 3))});
        cum.add(new Object[] {"300 rows", seeded(52, 300)});
        double[] d3 = gen(40, 40);
        d3[7] = nan;
        d3[13] = inf;
        d3[20] = -0.0;
        d3[21] = 0.0;
        List<Object[]> roll = new ArrayList<>();
        roll.add(new Object[] {"one row", explicit(3.5), new int[] {1}});
        roll.add(new Object[] {"two rows, a signed zero", explicit(1, -0.0), new int[] {1, 2}});
        roll.add(new Object[] {"three rows, the middle missing", explicit(2, 1e300, -1).with(every(3, 3, 1)), new int[] {1, 2, 3}});
        roll.add(new Object[] {"40 rows: NaN, infinity, signed zeros, missing values", explicit(d3).with(every(40, 6, 5)), new int[] {1, 2, 3, 7, 40}});
        roll.add(new Object[] {"300 rows", seeded(53, 300), new int[] {1, 5, 128, 129, 300}});
        String[] seqNames = {"", ", in a given order", ", in partitions and a given order"};
        String[] ops = {"sum", "min", "max", "mean"};
        StringBuilder c = new StringBuilder();
        StringBuilder r = new StringBuilder();
        StringBuilder l = new StringBuilder();
        for (Object[] s : cum) {
            Col x = (Col) s[1];
            for (int kind = 0; kind < 3; kind++) {
                long[] part = kind == 2 ? lfill(x.n(), i -> i % 3) : null;
                int[] order = kind >= 1 ? permutation(x.n()) : null;
                for (int op = 0; op < 3; op++) {
                    double[] vals = new double[x.n()];
                    boolean[] present = new boolean[x.n()];
                    for (int[] run : sequences(x.n(), part, order)) {
                        List<Double> terms = new ArrayList<>();
                        double best = nan;
                        for (int row : run) {
                            if (!x.ok(row)) {
                                continue;
                            }
                            double v = x.x()[row];
                            best = terms.isEmpty() ? v : op == 1 ? Math.min(best, v) : Math.max(best, v);
                            terms.add(v);
                            vals[row] = op == 0 ? sum(terms) : best;
                            present[row] = true;
                        }
                    }
                    O in = windowIn(x, part, order).put("op", op);
                    c.append(row("cumulate", s[0] + seqNames[kind] + ": " + ops[op],
                            op == 0 ? "Reduce.sum of the present values so far" : "Math.min / Math.max fold of the present values so far", in,
                            new O().put("values", ds(vals)).put("present", bm(present))));
                }
                for (int lag : new int[] {1, 2, 5}) {
                    for (boolean diff : new boolean[] {false, true}) {
                        double[] vals = new double[x.n()];
                        boolean[] present = new boolean[x.n()];
                        for (int[] run : sequences(x.n(), part, order)) {
                            for (int t = lag; t < run.length; t++) {
                                int before = run[t - lag];
                                if (!x.ok(before) || (diff && !x.ok(run[t]))) {
                                    continue;
                                }
                                vals[run[t]] = diff ? x.x()[run[t]] - x.x()[before] : x.x()[before];
                                present[run[t]] = true;
                            }
                        }
                        String source = "the stated lag (the value lag places earlier in the sequence)";
                        if (diff) {
                            source = "the stated difference (the value minus the one lag places earlier)";
                            if (kind == 0 && x.valid() == null) {
                                double[] java = Series.difference(Vec.of(x.x()), lag, 1);
                                for (int t = lag; t < x.n(); t++) {
                                    check(sameBits(java[t - lag], vals[t]), "difference " + s[0] + " lag " + lag);
                                }
                                source = "Series.difference";
                            }
                        }
                        O in = windowIn(x, part, order).put("lag", lag).put("diff", diff);
                        l.append(row("lag_diff", s[0] + seqNames[kind] + ": " + (diff ? "difference" : "lag") + " " + lag, source, in,
                                new O().put("values", ds(vals)).put("present", bm(present))));
                    }
                }
            }
        }
        for (Object[] s : roll) {
            Col x = (Col) s[1];
            for (int kind = 0; kind < 3; kind++) {
                long[] part = kind == 2 ? lfill(x.n(), i -> i % 3) : null;
                int[] order = kind >= 1 ? permutation(x.n()) : null;
                for (int op = 0; op < 4; op++) {
                    for (int w : (int[]) s[2]) {
                        double[] vals = new double[x.n()];
                        boolean[] present = new boolean[x.n()];
                        for (int[] run : sequences(x.n(), part, order)) {
                            for (int t = 0; t < run.length; t++) {
                                List<Double> terms = new ArrayList<>();
                                double best = nan;
                                for (int j = Math.max(0, t + 1 - w); j <= t; j++) {
                                    if (!x.ok(run[j])) {
                                        continue;
                                    }
                                    double v = x.x()[run[j]];
                                    best = terms.isEmpty() ? v : op == 1 ? Math.min(best, v) : Math.max(best, v);
                                    terms.add(v);
                                }
                                if (terms.isEmpty()) {
                                    continue;
                                }
                                vals[run[t]] = switch (op) {
                                    case 0 -> sum(terms);
                                    case 3 -> sum(terms) / terms.size();
                                    default -> best;
                                };
                                present[run[t]] = true;
                            }
                        }
                        String source = op == 0 ? "Reduce.sum of the present values of the window" : op == 3
                                ? "Reduce.sum of the present values of the window over their count" : "Math.min / Math.max fold of the present values of the window";
                        if ((op == 1 || op == 2) && kind == 0 && x.valid() == null && x.n() > 2) {
                            double[] java = op == 1 ? Series.rollingMin(Vec.of(x.x()), w) : Series.rollingMax(Vec.of(x.x()), w);
                            for (int t = w - 1; t < x.n(); t++) {
                                check(sameBits(java[t - w + 1], vals[t]), "rolling " + s[0] + " window " + w);
                            }
                            source = (op == 1 ? "Series.rollingMin" : "Series.rollingMax") + " (full windows); the fold for the first window - 1 rows";
                        }
                        O in = windowIn(x, part, order).put("op", op).put("window", w);
                        r.append(row("rolling", s[0] + seqNames[kind] + ": " + ops[op] + " over " + w, source, in,
                                new O().put("values", ds(vals)).put("present", bm(present))));
                    }
                }
            }
        }
        return c.append(r).append(l).toString();
    }

    private static O windowIn(Col x, long[] part, int[] order) {
        return new O().put("x", x.json()).put("validity", bm(x.valid())).put("partition", part == null ? null : ns(part))
                .put("order", order == null ? null : ns(order));
    }

    // ---------------------------------------------------------------- refusals

    private static String refusals() {
        StringBuilder out = new StringBuilder();
        String x3 = ds(new double[] {1, 2, 3});
        refusal(out, "group_agg", "a code at the number of groups", new O().put("x", x3).put("keys", "[0,3,1]").put("groups", 3).put("agg", 1),
                "the group code 3 at row 1 is not below the number of groups 3");
        refusal(out, "group_agg", "too many groups", new O().put("x", "[]").put("keys", "[]").put("groups", 1048577).put("agg", 1),
                "groups must be at most 1048576: 1048577");
        refusal(out, "group_agg", "wsum without weights", new O().put("x", ds(new double[] {1})).put("keys", "[0]").put("groups", 1).put("agg", 6),
                "wsum needs weights");
        refusal(out, "group_pivot", "too many cells",
                new O().put("x", "[]").put("row_keys", "[]").put("column_keys", "[]").put("rows", 2048).put("columns", 1024),
                "2048 rows by 1024 columns are more than 1048576 cells");
        refusal(out, "group_pivot", "a column code at the number of columns",
                new O().put("x", ds(new double[] {1, 2})).put("row_keys", "[0,0]").put("column_keys", "[0,2]").put("rows", 1).put("columns", 2),
                "the column code 2 at row 1 is not below the number of columns 2");
        refusal(out, "key_combine", "sizes multiplying past 2^32", new O().put("columns", "[[0],[0]]").put("sizes", "[65536,65537]"),
                "the product of the sizes is 4295032832, above 2^32");
        refusal(out, "key_combine", "a code at its size", new O().put("columns", "[[0,1],[1,2]]").put("sizes", "[2,2]"),
                "the code 2 of column 1 at row 1 is not below its size 2");
        refusal(out, "gather_f64", "an index past the rows", new O().put("x", x3).put("index", "[0,3]"),
                "the index 3 at position 1 is not below the number of rows 3");
        refusal(out, "rolling", "a window of 0", new O().put("x", x3).put("window", 0).put("op", 0), "the window must be 1 to the number of rows 3: 0");
        refusal(out, "rolling", "a window longer than the rows", new O().put("x", x3).put("window", 4).put("op", 0),
                "the window must be 1 to the number of rows 3: 4");
        refusal(out, "lag_diff", "a lag of 0", new O().put("x", ds(new double[] {1, 2})).put("lag", 0), "the lag must be at least 1");
        refusal(out, "cumulate", "mean", new O().put("x", x3).put("op", 3), "cumulate takes sum, min or max");
        refusal(out, "cumulate", "an order that is not a permutation", new O().put("x", x3).put("op", 0).put("order", "[0,1,1]"),
                "the order is not a permutation of the rows: 1 at position 2");
        refusal(out, "matrix_group_sum", "a code at the number of groups",
                new O().put("block", new O().put("values", ds(new double[] {1, 2, 3, 4})).put("rows", 2).put("width", 2).done())
                        .put("codes", "[0,2]").put("groups", 2),
                "the group code 2 of position 1 is not below the number of groups 2");
        refusal(out, "minmax", "a mask of another length", new O().put("x", x3).put("mask", q("03")).put("mask_rows", 2),
                "the mask has 2 rows, the column 3");
        refusal(out, "rank", "a partition of another length", new O().put("x", x3).put("partition", "[0,0]"), "the partition has 2 rows, the values 3");
        return out.toString();
    }

    private static void refusal(StringBuilder out, String fn, String name, O in, String words) {
        out.append(new O().put("fn", q(fn)).put("name", q(name)).put("source", q("stated")).put("in", in.done()).put("refused", q(words)).done())
                .append('\n');
    }
}
