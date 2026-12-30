/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.io.InputStream;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * The vector files the browser maths is tested against are copies of these. Each copy is held by its SHA-256 (Drishti Elements:
 * tests/elements/math-vectors/MANIFEST.json); the same digests are pinned here, so a change of a file on one side only fails a test.
 */
class VectorCopiesTest {
    private static final Map<String, String> DIGESTS = Map.of(
            "additions.json", "19756b773038cac655a023f8bfd87e7cd5f3da6df0d5beb5f24c083aa35e81f0",
            "integrate.json", "51c9cdebddfc1cf9ee1046263c17d65b179c45f2fa306dd380d2834e838dad81");

    @Test
    void theSharedVectorFilesAreTheOnesTheCopiesPin() throws Exception {
        for (var e : DIGESTS.entrySet()) {
            try (InputStream in = getClass().getResourceAsStream("/vectors/" + e.getKey())) {
                String is = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(in.readAllBytes()));
                assertEquals(e.getValue(), is, e.getKey() + " changed: copy it to Drishti Elements, regenerate its MANIFEST.json and pin the digest here");
            }
        }
    }
}
