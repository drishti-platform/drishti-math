/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * A small strict JSON reader and canonical writer for plans and fixtures. Objects are {@code TreeMap}s (keys alphabetical), arrays
 * {@code List}s, integers {@code Long}, other numbers {@code Double}. The writer emits keys in alphabetical order without white space.
 */
final class Json {
    private final String t;
    private int p;

    private Json(String text) {
        this.t = text;
    }

    static Object parse(String text) {
        Json j = new Json(text);
        j.ws();
        Object v = j.value();
        j.ws();
        if (j.p != text.length()) {
            throw j.fail("text after the end of the value");
        }
        return v;
    }

    private MathException fail(String why) {
        return new MathException("invalid JSON at character " + p + ": " + why);
    }

    private void ws() {
        while (p < t.length() && Character.isWhitespace(t.charAt(p))) {
            p++;
        }
    }

    private Object value() {
        if (p >= t.length()) {
            throw fail("unexpected end");
        }
        char c = t.charAt(p);
        switch (c) {
            case '{': {
                p++;
                Map<String, Object> m = new TreeMap<>();
                ws();
                if (t.charAt(p) == '}') {
                    p++;
                    return m;
                }
                while (true) {
                    ws();
                    String k = string();
                    ws();
                    expect(':');
                    ws();
                    if (m.put(k, value()) != null) {
                        throw fail("duplicate key '" + k + "'");
                    }
                    ws();
                    if (t.charAt(p) == ',') {
                        p++;
                    } else {
                        expect('}');
                        return m;
                    }
                }
            }
            case '[': {
                p++;
                List<Object> a = new ArrayList<>();
                ws();
                if (t.charAt(p) == ']') {
                    p++;
                    return a;
                }
                while (true) {
                    ws();
                    a.add(value());
                    ws();
                    if (t.charAt(p) == ',') {
                        p++;
                    } else {
                        expect(']');
                        return a;
                    }
                }
            }
            case '"':
                return string();
            case 't':
                return lit("true", Boolean.TRUE);
            case 'f':
                return lit("false", Boolean.FALSE);
            case 'n':
                return lit("null", null);
            default:
                return number();
        }
    }

    private Object lit(String w, Object v) {
        if (!t.startsWith(w, p)) {
            throw fail("unexpected text");
        }
        p += w.length();
        return v;
    }

    private void expect(char c) {
        if (p >= t.length() || t.charAt(p) != c) {
            throw fail("expected '" + c + "'");
        }
        p++;
    }

    private Object number() {
        int s = p;
        while (p < t.length() && "+-0123456789.eE".indexOf(t.charAt(p)) >= 0) {
            p++;
        }
        String w = t.substring(s, p);
        if (w.isEmpty()) {
            throw fail("unexpected character '" + t.charAt(p) + "'");
        }
        try {
            if (w.indexOf('.') < 0 && w.indexOf('e') < 0 && w.indexOf('E') < 0) {
                return Long.parseLong(w);
            }
            return Double.parseDouble(w);
        } catch (NumberFormatException e) {
            p = s;
            throw fail("bad number '" + w + "'");
        }
    }

    private String string() {
        expect('"');
        StringBuilder sb = new StringBuilder();
        while (true) {
            if (p >= t.length()) {
                throw fail("unterminated string");
            }
            char c = t.charAt(p++);
            if (c == '"') {
                return sb.toString();
            }
            if (c != '\\') {
                sb.append(c);
                continue;
            }
            char e = t.charAt(p++);
            switch (e) {
                case 'n' -> sb.append('\n');
                case 't' -> sb.append('\t');
                case 'r' -> sb.append('\r');
                case 'b' -> sb.append('\b');
                case 'f' -> sb.append('\f');
                case 'u' -> {
                    sb.append((char) Integer.parseInt(t.substring(p, p + 4), 16));
                    p += 4;
                }
                default -> sb.append(e);
            }
        }
    }

    static String write(Object v) {
        StringBuilder sb = new StringBuilder();
        write(v, sb);
        return sb.toString();
    }

    @SuppressWarnings("unchecked")
    private static void write(Object v, StringBuilder sb) {
        if (v == null) {
            sb.append("null");
        } else if (v instanceof String s) {
            sb.append('"');
            for (int i = 0; i < s.length(); i++) {
                char c = s.charAt(i);
                switch (c) {
                    case '"' -> sb.append("\\\"");
                    case '\\' -> sb.append("\\\\");
                    case '\n' -> sb.append("\\n");
                    case '\r' -> sb.append("\\r");
                    case '\t' -> sb.append("\\t");
                    default -> {
                        if (c < 0x20) {
                            sb.append(String.format("\\u%04x", (int) c));
                        } else {
                            sb.append(c);
                        }
                    }
                }
            }
            sb.append('"');
        } else if (v instanceof Double d) {
            if (d.isNaN() || d.isInfinite()) {
                throw new MathException("a non-finite number cannot be written as a JSON number");
            }
            sb.append(d.toString());
        } else if (v instanceof Number || v instanceof Boolean) {
            sb.append(v);
        } else if (v instanceof Map<?, ?> m) {
            sb.append('{');
            boolean first = true;
            for (Map.Entry<String, Object> e : new TreeMap<>((Map<String, Object>) m).entrySet()) {
                sb.append(first ? "" : ",");
                first = false;
                write(e.getKey(), sb);
                sb.append(':');
                write(e.getValue(), sb);
            }
            sb.append('}');
        } else if (v instanceof List<?> a) {
            sb.append('[');
            for (int i = 0; i < a.size(); i++) {
                sb.append(i > 0 ? "," : "");
                write(a.get(i), sb);
            }
            sb.append(']');
        } else {
            throw new MathException("cannot write " + v.getClass().getSimpleName() + " as JSON");
        }
    }
}
