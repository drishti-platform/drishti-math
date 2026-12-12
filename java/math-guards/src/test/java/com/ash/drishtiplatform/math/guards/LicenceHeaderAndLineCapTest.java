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

/** Every file carries the legal header, and no code file passes the cap of 2,500 lines. */
class LicenceHeaderAndLineCapTest {
    static final int LINE_CAP = 2500;

    @Test
    void everyFileHasTheHeader() throws Exception {
        List<String> bad = new ArrayList<>();
        List<Path> all = new ArrayList<>(Sources.files(".java", ".xml", ".md", ".py", ".properties"));
        all.add(Sources.root().resolve("LICENSE"));
        for (Path f : all) {
            String s = Files.readString(f);
            String head = s.substring(0, Math.min(s.length(), 600));
            if (!head.contains("Copyright (c) 2026 Ashutosh Sinha")) {
                bad.add(Sources.root().relativize(f).toString());
            }
        }
        assertTrue(bad.isEmpty(), "files without the legal header: " + bad);
    }

    @Test
    void noCodeFileExceedsTheLineCap() throws Exception {
        List<String> bad = new ArrayList<>();
        for (Path f : Sources.files(".java", ".py", ".xml")) {
            long n = Files.readAllLines(f).size();
            if (n > LINE_CAP) {
                bad.add(f + " has " + n + " lines");
            }
        }
        assertTrue(bad.isEmpty(), "files over the cap: " + bad);
    }

    @Test
    void theGuardFindsFiles() throws Exception {
        assertTrue(Sources.files(".java").size() > 10, "root " + Sources.root());
    }
}
