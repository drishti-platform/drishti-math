/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.testsupport;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Reads the shared vector files of src/test/resources/vectors (the files the browser maths is tested against too): one JSON document with
 * {@code tolerance} and {@code cases}; "NaN" and "Infinity" are strings. A minimal reader of that shape.
 */
public final class Vectors {
    private final String s;
    private int i;

    private Vectors(String s) {
        this.s = s;
    }

    /** The document of the named file. */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> read(String name) {
        try (InputStream in = Vectors.class.getResourceAsStream("/vectors/" + name)) {
            return (Map<String, Object>) new Vectors(new String(in.readAllBytes(), StandardCharsets.UTF_8)).value();
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }

    private char peek() {
        while (Character.isWhitespace(s.charAt(i))) {
            i++;
        }
        return s.charAt(i);
    }

    private void skip(char c) {
        if (peek() == c) {
            i++;
        }
    }

    private Object value() {
        char c = peek();
        if (c == '{') {
            Map<String, Object> m = new LinkedHashMap<>();
            i++;
            while (peek() != '}') {
                String k = (String) value();
                skip(':');
                m.put(k, value());
                skip(',');
            }
            i++;
            return m;
        }
        if (c == '[') {
            List<Object> l = new ArrayList<>();
            i++;
            while (peek() != ']') {
                l.add(value());
                skip(',');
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
        while (j < s.length() && ",]} \n\r\t".indexOf(s.charAt(j)) < 0) {
            j++;
        }
        String word = s.substring(i, j);
        i = j;
        return switch (word) {
            case "true" -> Boolean.TRUE;
            case "false" -> Boolean.FALSE;
            case "null" -> null;
            default -> Double.valueOf(word);
        };
    }
}
