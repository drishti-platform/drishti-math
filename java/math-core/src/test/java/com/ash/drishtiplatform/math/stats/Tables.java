/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Reads the JSONL reference tables of src/test/resources/tables (written by tools/math_tables.py): a minimal JSON reader, objects of strings, numbers and arrays. */
public final class Tables {
    private final String s;
    private int i;

    private Tables(String s) {
        this.s = s;
    }

    public static List<Map<String, Object>> read(String name) {
        List<Map<String, Object>> rows = new ArrayList<>();
        try (InputStream in = Tables.class.getResourceAsStream("/tables/" + name);
                BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
            for (String line = r.readLine(); line != null; line = r.readLine()) {
                if (!line.isBlank()) {
                    @SuppressWarnings("unchecked")
                    Map<String, Object> m = (Map<String, Object>) new Tables(line).value();
                    rows.add(m);
                }
            }
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        return rows;
    }

    private Object value() {
        char c = s.charAt(i);
        if (c == '{') {
            Map<String, Object> m = new LinkedHashMap<>();
            i++;
            while (s.charAt(i) != '}') {
                String k = (String) value();
                i++; // colon
                m.put(k, value());
                if (s.charAt(i) == ',') {
                    i++;
                }
            }
            i++;
            return m;
        }
        if (c == '[') {
            List<Object> l = new ArrayList<>();
            i++;
            while (s.charAt(i) != ']') {
                l.add(value());
                if (s.charAt(i) == ',') {
                    i++;
                }
            }
            i++;
            return l;
        }
        if (c == '"') {
            int j = s.indexOf('"', i + 1);
            String t = s.substring(i + 1, j);
            i = j + 1;
            return t;
        }
        int j = i;
        while (j < s.length() && ",]}".indexOf(s.charAt(j)) < 0) {
            j++;
        }
        double d = Double.parseDouble(s.substring(i, j));
        i = j;
        return d;
    }

    public static double num(Object o) {
        return (Double) o;
    }

    @SuppressWarnings("unchecked")
    public static double[] arr(Object o) {
        List<Object> l = (List<Object>) o;
        double[] a = new double[l.size()];
        for (int k = 0; k < a.length; k++) {
            a[k] = Double.parseDouble(String.valueOf(l.get(k)));
        }
        return a;
    }
}
