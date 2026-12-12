/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.guards;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.stream.Stream;

/** Finds the files of the repository the guards read. */
final class Sources {
    private Sources() {
    }

    /** The repository root: the {@code math.repo.root} system property of the test run, else one folder above the working directory. */
    static Path root() {
        String p = System.getProperty("math.repo.root");
        Path r = p == null || p.isBlank() || p.contains("${") ? Paths.get("").toAbsolutePath().getParent().getParent() : Paths.get(p);
        return r.toAbsolutePath().normalize();
    }

    /** Every file under the root with one of the suffixes, leaving out build output, version control and the Maven wrapper. */
    static List<Path> files(String... suffixes) throws IOException {
        Path root = root();
        try (Stream<Path> s = Files.walk(root)) {
            return s.filter(Files::isRegularFile).filter(f -> {
                String r = root.relativize(f).toString().replace('\\', '/');
                if (r.startsWith(".git/") || r.contains("/target/") || r.startsWith("java/.mvn/") || r.endsWith("/mvnw") || r.endsWith("/mvnw.cmd")) {
                    return false;
                }
                for (String x : suffixes) {
                    if (r.endsWith(x)) {
                        return true;
                    }
                }
                return false;
            }).sorted().toList();
        }
    }
}
