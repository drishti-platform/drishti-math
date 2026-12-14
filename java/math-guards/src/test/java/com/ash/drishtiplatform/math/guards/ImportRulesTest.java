/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.guards;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;

/**
 * drishti-math imports no native binding outside the native modules, no Drishti product and no framework; and its packages keep their
 * layers: no cycle between packages, {@code core} depends on nothing, {@code spi} only on {@code core}, {@code memory} only on those two, and
 * no package segment is {@code quant}, {@code risk} or {@code finance} (finance is Drishti Quant's, in drishti-risk). Every package has a {@code package-info.java}.
 */
class ImportRulesTest {
    private static final String[] BANNED = {"org.bytedeco", "com.ash.engine", "com.ash.drishti.", "com.ash.drishtiplatform.rachana",
        "org.springframework", "com.fasterxml.jackson", "org.slf4j", "org.apache.commons.math", "org.hipparchus", "org.apache.arrow"};

    @Test
    void importsFollowTheRules() throws Exception {
        packagesKeepTheirLayersAndHaveNoCycles();
        List<String> bad = new ArrayList<>();
        for (Path f : Sources.files(".java")) {
            String rel = Sources.root().relativize(f).toString().replace('\\', '/');
            boolean nativeModule = rel.contains("/math-native-") && rel.endsWith("/OpenBlasKernels.java"); // one class per native library names the binding
            boolean arrowModule = rel.contains("/math-arrow/") || rel.contains("/math-frame-polars/") || rel.contains("/math-examples/");
            boolean testSource = rel.contains("/src/test/");
            if (rel.contains("/math-guards/")) {
                continue; // this file names the banned prefixes
            }
            for (String line : Files.readAllLines(f)) {
                String t = line.trim();
                if (!t.startsWith("import ")) {
                    continue;
                }
                for (String b : BANNED) {
                    boolean allowed = (nativeModule && b.equals("org.bytedeco")) || (arrowModule && b.equals("org.apache.arrow"))
                            || (testSource && b.equals("org.apache.commons.math")); // commons-math3: a test-scope cross-check reference only
                    if (t.contains(" " + b) && !allowed) {
                        bad.add(rel + ": " + t);
                    }
                }
            }
        }
        assertTrue(bad.isEmpty(), "banned imports: " + bad);
    }

    private static final String BASE = "com.ash.drishtiplatform.math.";
    private static final Pattern PACKAGE = Pattern.compile("^package ([\\w.]+);", Pattern.MULTILINE);
    private static final Pattern IMPORT = Pattern.compile("^import (?:static )?([\\w.]+?)\\.[A-Z]\\w*(?:\\.[\\w*]+)?;", Pattern.MULTILINE);

    /** The packages of the main sources and the packages each one imports, within drishti-math. */
    private static Map<String, Set<String>> graph(Set<String> withoutInfo) throws Exception {
        Map<String, Set<String>> g = new TreeMap<>();
        Set<String> infos = new HashSet<>();
        for (Path f : Sources.files(".java")) {
            String rel = Sources.root().relativize(f).toString().replace('\\', '/');
            if (!rel.contains("/src/main/java/")) {
                continue;
            }
            String text = Files.readString(f);
            Matcher p = PACKAGE.matcher(text);
            assertTrue(p.find(), rel + " has no package");
            String pkg = p.group(1);
            if (f.getFileName().toString().equals("package-info.java")) {
                infos.add(pkg);
                continue;
            }
            Set<String> deps = g.computeIfAbsent(pkg, k -> new TreeSet<>());
            Matcher m = IMPORT.matcher(text);
            while (m.find()) {
                String d = m.group(1);
                if (d.startsWith(BASE) && !d.equals(pkg)) {
                    deps.add(d);
                }
            }
        }
        for (String k : g.keySet()) {
            if (!infos.contains(k)) {
                withoutInfo.add(k);
            }
        }
        return g;
    }

    private static String sub(String pkg) {
        return pkg.startsWith(BASE) ? pkg.substring(BASE.length()) : pkg;
    }

    private static boolean under(String pkg, String root) {
        String s = sub(pkg);
        return s.equals(root) || s.startsWith(root + ".");
    }

    private void packagesKeepTheirLayersAndHaveNoCycles() throws Exception {
        Set<String> withoutInfo = new TreeSet<>();
        Map<String, Set<String>> g = graph(withoutInfo);
        assertTrue(withoutInfo.isEmpty(), "packages without package-info.java: " + withoutInfo);
        List<String> bad = new ArrayList<>();
        for (String pkg : g.keySet()) {
            for (String seg : List.of("quant", "risk", "finance")) {
                if (Arrays.asList(sub(pkg).split("\\.")).contains(seg)) {
                    bad.add("no package segment " + seg + " under the maths library (finance is Drishti Quant's): " + sub(pkg));
                }
            }
        }
        for (Map.Entry<String, Set<String>> e : g.entrySet()) {
            String from = sub(e.getKey());
            for (String d : e.getValue()) {
                String to = sub(d);
                if (from.equals("core")) {
                    bad.add("core must depend on nothing: imports " + to);
                }
                if (from.equals("spi") && !to.equals("core")) {
                    bad.add("spi may depend only on core: imports " + to);
                }
                if (from.equals("memory") && !(to.equals("core") || to.equals("spi"))) {
                    bad.add("memory may depend only on core and spi: imports " + to);
                }
                if (!(under(e.getKey(), "frame") || under(e.getKey(), "arrow") || under(e.getKey(), "examples"))
                        && (under(d, "frame") || under(d, "arrow") || under(d, "examples"))) {
                    bad.add(from + " (core module) must not use " + to);
                }
            }
        }
        assertTrue(bad.isEmpty(), "layer rules: " + bad);
        // cycles: repeatedly strip packages that nothing depends on until none is left, what remains lies on or behind a cycle
        Map<String, Set<String>> rest = new TreeMap<>();
        g.forEach((k, v) -> rest.put(k, new TreeSet<>(v)));
        boolean changed = true;
        while (changed) {
            changed = false;
            for (String k : new ArrayList<>(rest.keySet())) {
                boolean used = false;
                for (Map.Entry<String, Set<String>> o : rest.entrySet()) {
                    if (!o.getKey().equals(k) && o.getValue().contains(k)) {
                        used = true;
                        break;
                    }
                }
                if (!used) {
                    rest.remove(k);
                    changed = true;
                }
            }
        }
        assertTrue(rest.isEmpty(), "packages on or behind an import cycle: " + rest.keySet());
    }
}
