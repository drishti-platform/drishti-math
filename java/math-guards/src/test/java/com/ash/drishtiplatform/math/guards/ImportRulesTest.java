/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.guards;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/** drishti-math imports no native binding outside the native modules, no Drishti product and no framework. */
class ImportRulesTest {
    private static final String[] BANNED = {"org.bytedeco", "com.ash.engine", "com.ash.drishti.", "com.ash.drishtiplatform.rachana",
        "org.springframework", "com.fasterxml.jackson", "org.slf4j", "org.apache.commons.math", "org.hipparchus", "org.apache.arrow"};

    @Test
    void noBannedImports() throws Exception {
        List<String> bad = new ArrayList<>();
        for (Path f : Sources.files(".java")) {
            String rel = Sources.root().relativize(f).toString().replace('\\', '/');
            boolean nativeModule = rel.contains("/math-native-");
            boolean arrowModule = rel.contains("/math-arrow/") || rel.contains("/math-examples/");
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
}
