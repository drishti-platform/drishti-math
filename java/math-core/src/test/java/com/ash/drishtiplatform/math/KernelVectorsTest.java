/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.ash.drishtiplatform.math.testsupport.KernelVectors;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;

/**
 * The analytics kernel vectors of the Rust crate ({@code rust/vectors/kernel/}) are exactly what the drishti-math functions write today:
 * a change of a Java function or of a vector file without the other is red. {@code -Dkernel.vectors.write=true} writes the files first.
 */
class KernelVectorsTest {
    @Test
    void theRustKernelVectorsAreWhatTheJavaFunctionsWrite() throws IOException {
        Path dir = repositoryRoot().resolve("rust/vectors/kernel");
        if (Boolean.getBoolean("kernel.vectors.write")) {
            KernelVectors.write(dir);
        }
        Map<String, String> want = KernelVectors.files();
        assertEquals(8, want.size(), "seven vector files and SHA256SUMS");
        Set<String> have;
        try (Stream<Path> s = Files.list(dir)) {
            have = s.map(p -> p.getFileName().toString()).collect(Collectors.toCollection(TreeSet::new));
        }
        assertEquals(new TreeSet<>(want.keySet()), have, "the files of " + dir);
        for (Map.Entry<String, String> e : want.entrySet()) {
            assertEquals(e.getValue(), Files.readString(dir.resolve(e.getKey()), StandardCharsets.UTF_8),
                    e.getKey() + " differs from what the Java functions write (run this test with -Dkernel.vectors.write=true)");
        }
    }

    private static Path repositoryRoot() {
        Path p = Path.of("").toAbsolutePath();
        while (p != null && !Files.isDirectory(p.resolve("rust/vectors"))) {
            p = p.getParent();
        }
        assertTrue(p != null, "the repository root (with rust/vectors) above the working folder");
        return p;
    }
}
