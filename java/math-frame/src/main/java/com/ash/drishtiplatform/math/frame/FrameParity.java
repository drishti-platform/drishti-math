/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.model.DataType;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.Reader;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * The parity harness (section 3 of {@code docs/FRAME-CONTRACT.md}): runs every case of a JSONL fixture through an engine and reports the
 * cases whose result differs from the one worked out by hand. Every engine is held to the same fixture.
 */
public final class FrameParity {
    private FrameParity() {
    }

    /**
     * The outcome of a run.
     *
     * @param passed   cases whose result equals the expectation (or whose error contains the expected phrase)
     * @param skipped  cases the engine reported as unsupported
     * @param failures one line in words for each case that differs
     */
    public record Report(int passed, int skipped, List<String> failures) {
        /** True when no case failed. */
        public boolean ok() {
            return failures.isEmpty();
        }
    }

    /** Runs the fixture (one JSON case per line; blank lines and lines starting with {@code #} are skipped). */
    @SuppressWarnings("unchecked")
    public static Report run(FrameEngine engine, Reader fixture) throws IOException {
        int passed = 0;
        int skipped = 0;
        List<String> failures = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(fixture)) {
            String line;
            int no = 0;
            while ((line = r.readLine()) != null) {
                no++;
                if (line.isBlank() || line.startsWith("#")) {
                    continue;
                }
                Map<String, Object> c = (Map<String, Object>) Json.parse(line);
                String name = c.get("name") + " (line " + no + ")";
                Map<String, Frame> sources = new LinkedHashMap<>();
                for (Map.Entry<String, Object> e : ((Map<String, Object>) c.get("sources")).entrySet()) {
                    sources.put(e.getKey(), frameFromObject(e.getValue()));
                }
                Plan plan = Plan.fromParsed(c.get("plan"));
                if (!engine.unsupported(plan).isEmpty()) {
                    skipped++;
                    continue;
                }
                double tol = c.containsKey("tol") ? ((Number) c.get("tol")).doubleValue() : 1e-12;
                try {
                    Frame got = engine.execute(plan.optimise(), sources);
                    if (c.containsKey("error")) {
                        failures.add(name + ": expected the error '" + c.get("error") + "' but the plan ran and gave " + got.rows() + " rows");
                        continue;
                    }
                    String diff = difference(frameFromObject(c.get("expect")), got, tol);
                    if (diff == null) {
                        passed++;
                    } else {
                        failures.add(name + ": " + diff);
                    }
                } catch (MathException ex) {
                    if (c.containsKey("error") && String.valueOf(ex.getMessage()).contains((String) c.get("error"))) {
                        passed++;
                    } else {
                        failures.add(name + ": " + (c.containsKey("error") ? "expected the error '" + c.get("error") + "', got: " : "failed: ") + ex.getMessage());
                    }
                }
            }
        }
        return new Report(passed, skipped, failures);
    }

    /** What differs between the expected and the actual frame, in words; null when they agree (section 3.2 of the contract). */
    public static String difference(Frame expect, Frame got, double tol) {
        if (!expect.names().equals(got.names())) {
            return "columns " + got.names() + ", expected " + expect.names();
        }
        if (expect.rows() != got.rows()) {
            return got.rows() + " rows, expected " + expect.rows();
        }
        for (int c = 0; c < expect.width(); c++) {
            Column x = expect.columns().get(c);
            Column y = got.columns().get(c);
            if (x.type() != y.type()) {
                return "column '" + x.name() + "' is " + y.type().jsonName() + ", expected " + x.type().jsonName();
            }
            for (int i = 0; i < x.length(); i++) {
                if (x.isNull(i) != y.isNull(i)) {
                    return "column '" + x.name() + "' row " + i + ": " + (y.isNull(i) ? "null" : y.get(i)) + ", expected " + (x.isNull(i) ? "null" : x.get(i));
                }
                if (x.isNull(i)) {
                    continue;
                }
                boolean eq;
                if (x.type() == DataType.FLOAT64) {
                    double a = x.getDouble(i);
                    double b = y.getDouble(i);
                    eq = Double.isNaN(a) ? Double.isNaN(b) : a == b || Math.abs(a - b) <= tol * Math.max(1, Math.max(Math.abs(a), Math.abs(b)));
                } else {
                    eq = x.get(i).equals(y.get(i));
                }
                if (!eq) {
                    return "column '" + x.name() + "' row " + i + ": " + y.get(i) + ", expected " + x.get(i);
                }
            }
        }
        return null;
    }

    /** A frame of the fixture's JSON form: {@code {"columns":[{"name":..,"type":..,"values":[..]}]}}. */
    public static Frame parseFrame(String json) {
        return frameFromObject(Json.parse(json));
    }

    @SuppressWarnings("unchecked")
    private static Frame frameFromObject(Object o) {
        List<Column> cols = new ArrayList<>();
        for (Object co : (List<Object>) ((Map<String, Object>) o).get("columns")) {
            Map<String, Object> m = (Map<String, Object>) co;
            String name = (String) m.get("name");
            DataType t = DataType.ofName((String) m.get("type"));
            List<Object> vals = (List<Object>) m.get("values");
            Out out = new Out(name, t, vals.size());
            for (int i = 0; i < vals.size(); i++) {
                Object v = vals.get(i);
                if (v == null) {
                    continue;
                }
                switch (t) {
                    case FLOAT64 -> out.set(i, v instanceof String s ? Double.valueOf(s.equals("NaN") ? Double.NaN : s.equals("Infinity") ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY) : ((Number) v).doubleValue());
                    case INT64 -> out.set(i, ((Number) v).longValue());
                    case BOOL -> out.set(i, (Boolean) v);
                    default -> out.set(i, (String) v);
                }
            }
            cols.add(out.build());
        }
        return Frame.of(cols);
    }

    /** The fixture's JSON form of a frame (non-finite numbers as the strings NaN, Infinity, -Infinity). */
    public static String toJson(Frame f) {
        List<Object> cols = new ArrayList<>();
        for (Column c : f.columns()) {
            Map<String, Object> m = new TreeMap<>();
            m.put("name", c.name());
            m.put("type", c.type().jsonName());
            List<Object> vals = new ArrayList<>();
            for (int i = 0; i < c.length(); i++) {
                Object v = c.get(i);
                if (v instanceof Double d && (d.isNaN() || d.isInfinite())) {
                    v = d.isNaN() ? "NaN" : d > 0 ? "Infinity" : "-Infinity";
                }
                vals.add(v);
            }
            m.put("values", vals);
            cols.add(m);
        }
        Map<String, Object> top = new TreeMap<>();
        top.put("columns", cols);
        return Json.write(top);
    }
}
