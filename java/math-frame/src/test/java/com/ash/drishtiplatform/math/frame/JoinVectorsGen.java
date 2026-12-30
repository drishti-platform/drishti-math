/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.frame.model.JoinKind;
import java.io.IOException;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;

/**
 * Writes {@code rust/vectors/join/join.bits.jsonl} and its {@code SHA256SUMS}: the Java twin of the Rust join kernels (AN-J), from
 * {@link LazyFrame#join}, {@link LazyFrame#joinAsof} and {@link LazyFrame#joinAsofWithin} run on {@link JavaFrameEngine}. Not a test
 * (no JUnit, never run by the build); run by hand after {@code test-compile}:
 *
 * <pre>
 *   java -cp java/math-core/target/classes:java/math-frame/target/classes:java/math-frame/target/test-classes \
 *        com.ash.drishtiplatform.math.frame.JoinVectorsGen rust/vectors/join
 * </pre>
 *
 * <p>Each table gets a row-number column ({@code li} on the left, {@code ri} on the right); the joined frame's {@code li} and
 * {@code ri} are the pairs ({@code ri} null where nothing matched). Keys: {@code u32} is written as an int64 column with values in
 * 0..2^32-1 (Java has no u32; the equality is the same), {@code i64} as int64, {@code f64} as float64 with the raw bits written
 * (odd NaN payloads kept). A missing row is a Java null; its value in the file is the one the generator drew, which the kernel must
 * never read. No column is all null (Column.of would make it float64 and the plan check would refuse the kinds).
 *
 * <p>Row layout: {@code {"fn":"join","name","source","how","kinds",left:{cols,valid,rows},right:{…},expect:{left,right,present}}};
 * {@code {"fn":"asof_join","name","source","on_name","tolerance"(hex or null),kinds,left:{on_kind,on,on_valid,cols,valid,rows},
 * right:{…},expect:{right,present} | refused}}. {@code u32} values are JSON numbers, {@code i64} values decimal strings, {@code f64}
 * values 16 hex digits of the raw bits; bitmaps hex bytes in the Arrow layout, or null when every row is present.
 */
public final class JoinVectorsGen {
    private JoinVectorsGen() {
    }

    /** SplitMix64. */
    private static final class Rng {
        private long s;

        Rng(long seed) {
            s = seed;
        }

        long next() {
            s += 0x9E3779B97F4A7C15L;
            long z = s;
            z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
            z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
            return z ^ (z >>> 31);
        }

        int below(int n) {
            return (int) Long.remainderUnsigned(next(), n);
        }
    }

    private static final double[] F64_POOL = {0.0, -0.0, Double.NaN, Double.longBitsToDouble(0xFFF8000000000001L), Double.POSITIVE_INFINITY,
        Double.NEGATIVE_INFINITY, 1.5, -2.25};
    private static final long[] I64_EDGE = {Long.MIN_VALUE, Long.MAX_VALUE, -1, 0};
    private static final long U32_TOP = 0xFFFF_FFFFL;

    /** One key column as drawn: the kind, the values (longs or doubles) and the present flags. */
    private record Key(String kind, long[] longs, double[] doubles, boolean[] present) {
        Object boxed(int i) {
            if (!present[i]) {
                return null;
            }
            return kind.equals("f64") ? (Object) doubles[i] : (Object) longs[i];
        }

        String values() {
            StringBuilder b = new StringBuilder("[");
            for (int i = 0; i < present.length; i++) {
                b.append(i > 0 ? "," : "");
                switch (kind) {
                    case "u32" -> b.append(longs[i]);
                    case "i64" -> b.append('"').append(longs[i]).append('"');
                    default -> b.append(hex(doubles[i]));
                }
            }
            return b.append(']').toString();
        }
    }

    private static Key draw(Rng g, String kind, int n, int distinct, int nullEvery) {
        long[] l = new long[n];
        double[] d = new double[n];
        boolean[] p = new boolean[n];
        boolean any = false;
        for (int i = 0; i < n; i++) {
            p[i] = nullEvery == 0 || g.below(nullEvery) != 0;
            any |= p[i];
            switch (kind) {
                case "u32" -> l[i] = g.below(distinct) == 0 ? U32_TOP : g.below(distinct);
                case "i64" -> l[i] = g.below(distinct) == 0 ? I64_EDGE[g.below(I64_EDGE.length)] : g.below(distinct) - distinct / 2;
                default -> d[i] = F64_POOL[g.below(Math.min(distinct, F64_POOL.length))];
            }
        }
        if (n > 0 && !any) {
            p[0] = true;
        }
        return new Key(kind, l, d, p);
    }

    private static String hex(double v) {
        return "\"" + String.format("%016x", Double.doubleToRawLongBits(v)) + "\"";
    }

    private static String bitmap(boolean[] f) {
        boolean all = true;
        for (boolean x : f) {
            all &= x;
        }
        if (all) {
            return "null";
        }
        byte[] b = new byte[(f.length + 7) / 8];
        for (int i = 0; i < f.length; i++) {
            if (f[i]) {
                b[i >> 3] |= (byte) (1 << (i & 7));
            }
        }
        return "\"" + HexFormat.of().formatHex(b) + "\"";
    }

    private static String str(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    private static String ints(List<Integer> a) {
        StringBuilder b = new StringBuilder("[");
        for (int i = 0; i < a.size(); i++) {
            b.append(i > 0 ? "," : "").append(a.get(i));
        }
        return b.append(']').toString();
    }

    private static String kinds(String[] k) {
        List<String> q = new ArrayList<>();
        for (String s : k) {
            q.add(str(s));
        }
        return "[" + String.join(",", q) + "]";
    }

    private static String side(List<Key> keys, int n, String extra) {
        List<String> cols = new ArrayList<>();
        List<String> valid = new ArrayList<>();
        for (Key k : keys) {
            cols.add(k.values());
            valid.add(bitmap(k.present()));
        }
        return "{" + extra + "\"rows\":" + n + ",\"cols\":[" + String.join(",", cols) + "],\"valid\":[" + String.join(",", valid) + "]}";
    }

    /** The frame of one side: k0..k{m-1}, the row numbers, and (as-of) the on column. */
    private static Frame frame(List<Key> keys, int n, String index, Column on) {
        List<Column> cols = new ArrayList<>();
        for (int j = 0; j < keys.size(); j++) {
            Object[] v = new Object[n];
            for (int i = 0; i < n; i++) {
                v[i] = keys.get(j).boxed(i);
            }
            boolean f64 = keys.get(j).kind().equals("f64");
            // an empty column keeps its kind (Column.of of nothing is float64)
            cols.add(n == 0 ? (f64 ? Column.doubles("k" + j) : Column.longs("k" + j)) : Column.of("k" + j, v));
        }
        long[] rows = new long[n];
        for (int i = 0; i < n; i++) {
            rows[i] = i;
        }
        cols.add(Column.longs(index, rows));
        if (on != null) {
            cols.add(on);
        }
        return Frame.of(cols);
    }

    private static String[] names(int m) {
        String[] s = new String[m];
        for (int j = 0; j < m; j++) {
            s[j] = "k" + j;
        }
        return s;
    }

    /** The pairs of a joined frame: li ascending as Java gives them, ri or null. */
    private static String expectPairs(Frame out) {
        Column li = out.column("li");
        Column ri = out.column("ri");
        List<Integer> l = new ArrayList<>();
        List<Integer> r = new ArrayList<>();
        boolean[] present = new boolean[out.rows()];
        for (int t = 0; t < out.rows(); t++) {
            l.add((int) li.getLong(t));
            present[t] = !ri.isNull(t);
            r.add(present[t] ? (int) ri.getLong(t) : 0);
        }
        return "{\"left\":" + ints(l) + ",\"right\":" + ints(r) + ",\"present\":" + presentBits(present) + "}";
    }

    /** Present flags always as hex (an empty mask is ""). */
    private static String presentBits(boolean[] f) {
        byte[] b = new byte[(f.length + 7) / 8];
        for (int i = 0; i < f.length; i++) {
            if (f[i]) {
                b[i >> 3] |= (byte) (1 << (i & 7));
            }
        }
        return "\"" + HexFormat.of().formatHex(b) + "\"";
    }

    private static void joins(PrintWriter w) {
        String[][] shapes = {{"u32"}, {"i64"}, {"f64"}, {"u32", "i64", "f64", "u32"}};
        int[] lefts = {0, 1, 2, 129, 257};
        int[] rights = {0, 1, 129};
        int[][] mixes = {{8, 5}, {60, 0}};
        Rng g = new Rng(0x5EED0101L);
        for (String[] kinds : shapes) {
            for (int nl : lefts) {
                for (int nr : rights) {
                    for (int[] mix : mixes) {
                        List<Key> lk = new ArrayList<>();
                        List<Key> rk = new ArrayList<>();
                        for (String k : kinds) {
                            lk.add(draw(g, k, nl, mix[0], mix[1]));
                            rk.add(draw(g, k, nr, mix[0], mix[1]));
                        }
                        Frame l = frame(lk, nl, "li", null);
                        Frame r = frame(rk, nr, "ri", null);
                        for (JoinKind how : JoinKind.values()) {
                            Frame out = l.lazy("l").join(r.lazy("r"), how, names(kinds.length)).collect();
                            String name = String.join("+", kinds) + " " + nl + "x" + nr + " distinct " + mix[0] + " nulls 1/" + mix[1];
                            w.println("{\"fn\":\"join\",\"name\":" + str(name) + ",\"source\":\"Java LazyFrame.join on JavaFrameEngine\",\"how\":"
                                    + str(how.name().toLowerCase(java.util.Locale.ROOT)) + ",\"kinds\":" + kinds(kinds) + ",\"left\":" + side(lk, nl, "")
                                    + ",\"right\":" + side(rk, nr, "") + ",\"expect\":" + expectPairs(out) + "}");
                        }
                    }
                }
            }
        }
    }

    /** Sorted times: steps of 0 to step-1 from -n, a -0.0 now and then where the time is 0. */
    private static double[] times(Rng g, int n, int step) {
        double[] v = new double[n];
        double t = -n;
        for (int i = 0; i < n; i++) {
            t += g.below(step);
            v[i] = t == 0.0 && g.below(2) == 0 ? -0.0 : t;
        }
        return v;
    }

    private static String doubles(double[] v) {
        StringBuilder b = new StringBuilder("[");
        for (int i = 0; i < v.length; i++) {
            b.append(i > 0 ? "," : "").append(hex(v[i]));
        }
        return b.append(']').toString();
    }

    private static String longs(long[] v) {
        StringBuilder b = new StringBuilder("[");
        for (int i = 0; i < v.length; i++) {
            b.append(i > 0 ? "," : "").append('"').append(v[i]).append('"');
        }
        return b.append(']').toString();
    }

    /** One as-of case: answered or refused, both written. */
    private static void asofRow(PrintWriter w, String name, String[] kinds, List<Key> lk, List<Key> rk, Column lon, Column ron, String lonJson,
            String ronJson, Double tol) {
        int nl = lon.length();
        int nr = ron.length();
        String head = "{\"fn\":\"asof_join\",\"name\":" + str(name) + ",\"source\":\"Java LazyFrame.joinAsof" + (tol == null ? "" : "Within")
                + " on JavaFrameEngine\",\"on_name\":\"ts\",\"tolerance\":" + (tol == null ? "null" : hex(tol)) + ",\"kinds\":" + kinds(kinds) + ",\"left\":"
                + side(lk, nl, "\"on_kind\":" + onKind(lon) + ",\"on\":" + lonJson + ",\"on_valid\":" + bitmap(validity(lon)) + ",") + ",\"right\":"
                + side(rk, nr, "\"on_kind\":" + onKind(ron) + ",\"on\":" + ronJson + ",\"on_valid\":" + bitmap(validity(ron)) + ",") + ",";
        Frame l = frame(lk, nl, "li", lon);
        Frame r = frame(rk, nr, "ri", ron);
        String[] by = names(kinds.length);
        try {
            LazyFrame j = tol == null ? l.lazy("l").joinAsof(r.lazy("r"), "ts", by) : l.lazy("l").joinAsofWithin(r.lazy("r"), tol, "ts", by);
            Frame out = j.collect();
            w.println(head + "\"expect\":" + expectPairs(out) + "}");
        } catch (RuntimeException e) {
            w.println(head + "\"refused\":" + str(e.getMessage()) + "}");
        }
    }

    private static String onKind(Column c) {
        return str(c.type().jsonName().equals("int64") ? "i64" : "f64");
    }

    private static boolean[] validity(Column c) {
        boolean[] f = new boolean[c.length()];
        for (int i = 0; i < f.length; i++) {
            f[i] = !c.isNull(i);
        }
        return f;
    }

    private static void asofs(PrintWriter w) {
        String[][] shapes = {{}, {"u32"}, {"i64", "f64"}};
        int[] lefts = {0, 1, 129, 257};
        int[] rights = {0, 1, 128, 257};
        int[][] mixes = {{3, 0, 3}, {8, 4, 2}};
        Double[] tols = {null, 0.0, 2.5};
        Rng g = new Rng(0x5EED0202L);
        for (String[] kinds : shapes) {
            for (int nl : lefts) {
                for (int nr : rights) {
                    for (int[] mix : mixes) {
                        List<Key> lk = new ArrayList<>();
                        List<Key> rk = new ArrayList<>();
                        for (String k : kinds) {
                            lk.add(draw(g, k, nl, mix[0], mix[1]));
                            rk.add(draw(g, k, nr, mix[0], mix[1]));
                        }
                        double[] lo = times(g, nl, mix[2]);
                        double[] ro = times(g, nr, mix[2]);
                        if (nr > 2) {
                            ro[0] = Double.NEGATIVE_INFINITY;
                            ro[nr - 1] = Double.POSITIVE_INFINITY;
                        }
                        for (Double tol : tols) {
                            String name = String.join("+", kinds) + " " + nl + "x" + nr + " step " + mix[2] + " tol " + tol;
                            asofRow(w, name, kinds, lk, rk, Column.doubles("ts", lo), Column.doubles("ts", ro), doubles(lo), doubles(ro), tol);
                        }
                    }
                }
            }
        }
        // int64 times above 2^53: neighbours round to one double (Column.getDouble), as the kernel reads them
        long big = 1L << 53;
        long[] li = {big - 2, big + 1, big + 2, big + 3, Long.MAX_VALUE};
        long[] ri = {big - 3, big, big + 1, big + 4, Long.MAX_VALUE - 1};
        for (Double tol : new Double[] {null, 0.0, 1.0}) {
            asofRow(w, "i64 on above 2^53 tol " + tol, new String[0], List.of(), List.of(), Column.longs("ts", li), Column.longs("ts", ri), longs(li),
                    longs(ri), tol);
        }
        // a NaN tolerance, written only when Java answers it (x - ro <= NaN is false: no match)
        double[] a = {1, 2, 3};
        try (java.io.StringWriter sw = new java.io.StringWriter(); PrintWriter pw = new PrintWriter(sw)) {
            asofRow(pw, "NaN tolerance", new String[0], List.of(), List.of(), Column.doubles("ts", a), Column.doubles("ts", a), doubles(a), doubles(a),
                    Double.NaN);
            pw.flush();
            if (!sw.toString().contains("\"refused\"")) {
                w.print(sw);
            }
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        // Java's refusals, with its words
        double[] up = {1, 2, 3};
        double[] down = {1, 3, 2};
        double[] hole = {1, Double.NaN, 3};
        asofRow(w, "NaN on the left", new String[0], List.of(), List.of(), Column.doubles("ts", hole), Column.doubles("ts", up), doubles(hole), doubles(up),
                null);
        asofRow(w, "a descent on the right", new String[0], List.of(), List.of(), Column.doubles("ts", up), Column.doubles("ts", down), doubles(up),
                doubles(down), null);
        asofRow(w, "a descent on the left", new String[0], List.of(), List.of(), Column.doubles("ts", down), Column.doubles("ts", up), doubles(down),
                doubles(up), null);
        Column withNull = Column.of("ts", 1.0, null, 3.0);
        asofRow(w, "a null on the right", new String[0], List.of(), List.of(), Column.doubles("ts", up), withNull, doubles(up), doubles(new double[] {1, 0, 3}),
                null);
        asofRow(w, "on of two kinds", new String[0], List.of(), List.of(), Column.doubles("ts", up), Column.longs("ts", 1, 2, 3), doubles(up),
                longs(new long[] {1, 2, 3}), null);
    }

    public static void main(String[] args) throws IOException, NoSuchAlgorithmException {
        Path dir = Path.of(args[0]);
        Files.createDirectories(dir);
        Path file = dir.resolve("join.bits.jsonl");
        try (PrintWriter w = new PrintWriter(Files.newBufferedWriter(file, StandardCharsets.UTF_8))) {
            joins(w);
            asofs(w);
        }
        byte[] digest = MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(file));
        Files.writeString(dir.resolve("SHA256SUMS"), HexFormat.of().formatHex(digest) + "  join.bits.jsonl\n", StandardCharsets.UTF_8);
    }
}
