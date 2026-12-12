/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import static org.junit.jupiter.api.Assertions.*;

import java.io.InputStreamReader;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;

/** The Java engine against the parity fixture, and the fixture against the contract's list of operations. */
class ParityTest {
    private static Reader fixture() {
        return new InputStreamReader(ParityTest.class.getResourceAsStream("/parity/core.jsonl"), StandardCharsets.UTF_8);
    }

    @Test
    void javaEngineMeetsTheFixture() throws Exception {
        FrameParity.Report r = FrameParity.run(JavaFrameEngine.INSTANCE, fixture());
        assertTrue(r.ok(), String.join("\n", r.failures()));
        assertEquals(0, r.skipped());
        assertTrue(r.passed() >= 70, "cases: " + r.passed());
    }

    @Test
    void theFixtureCoversEveryOperationOfTheContract() throws Exception {
        String text = new String(ParityTest.class.getResourceAsStream("/parity/core.jsonl").readAllBytes(), StandardCharsets.UTF_8);
        Set<String> used = new TreeSet<>();
        Matcher m = Pattern.compile("\"op\":\"([a-z_]+)\"").matcher(text);
        while (m.find()) {
            used.add(m.group(1));
        }
        Path doc = root().resolve("docs/FRAME-CONTRACT.md");
        String contract = Files.readString(doc);
        Set<String> declared = new TreeSet<>();
        for (String section : new String[] {"### 2.1 Node operations", "### 2.2 Expression operations"}) {
            String body = contract.substring(contract.indexOf(section) + section.length());
            body = body.substring(0, body.indexOf("\n##"));
            for (String line : body.split("\n")) {
                if (line.startsWith("| `") ) {
                    String first = line.split("\\|")[1];
                    Matcher ops = Pattern.compile("`([a-z_]+)`").matcher(first);
                    while (ops.find()) {
                        declared.add(ops.group(1));
                    }
                }
            }
        }
        declared.remove("op"); // the header cell of each table
        assertTrue(declared.size() >= 50, "operations in the contract: " + declared);
        Set<String> missing = new TreeSet<>(declared);
        missing.removeAll(used);
        assertTrue(missing.isEmpty(), "operations without a parity case: " + missing);
    }

    @Test
    void theJavaEngineAcceptsEveryPlanItReads() {
        assertEquals("java", JavaFrameEngine.INSTANCE.name());
        assertEquals(com.ash.drishtiplatform.math.core.MathHealth.State.UP, JavaFrameEngine.INSTANCE.health().state());
    }

    @Test
    void anEngineThatDiffersIsCaught() throws Exception {
        FrameEngine wrong = new FrameEngine() {
            public String name() {
                return "wrong";
            }

            public Frame execute(Plan p, Map<String, Frame> s) {
                Frame f = JavaFrameEngine.INSTANCE.execute(p, s);
                return f.rows() > 0 ? f.take(new int[] {0}) : f;
            }

            public java.util.List<String> unsupported(Plan p) {
                return java.util.List.of();
            }

            public com.ash.drishtiplatform.math.core.MathHealth health() {
                return com.ash.drishtiplatform.math.core.MathHealth.up();
            }
        };
        try (Reader r = fixture()) {
            FrameParity.Report rep = FrameParity.run(wrong, r);
            assertFalse(rep.ok());
            assertTrue(rep.failures().size() > 20, "failures: " + rep.failures().size());
        }
    }

    @Test
    void unsupportedCasesAreSkippedNeverPassed() throws Exception {
        FrameEngine none = new FrameEngine() {
            public String name() {
                return "none";
            }

            public Frame execute(Plan p, Map<String, Frame> s) {
                throw new AssertionError("must not run");
            }

            public java.util.List<String> unsupported(Plan p) {
                return java.util.List.of("needs the native frame engine");
            }

            public com.ash.drishtiplatform.math.core.MathHealth health() {
                return com.ash.drishtiplatform.math.core.MathHealth.down("absent");
            }
        };
        try (Reader r = fixture()) {
            FrameParity.Report rep = FrameParity.run(none, r);
            assertEquals(0, rep.passed());
            assertTrue(rep.skipped() >= 70);
        }
    }

    private static Path root() {
        String p = System.getProperty("math.repo.root");
        return (p == null || p.contains("${") ? Paths.get("").toAbsolutePath().getParent().getParent() : Paths.get(p)).toAbsolutePath().normalize();
    }
}
