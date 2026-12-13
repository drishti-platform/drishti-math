/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

/**
 * What the native registry says about one native library: where it came from and whether it is serving. A library that is absent or that fell
 * back to Java is described here with the reason in words; it is never an error.
 *
 * @param name     the library, for example {@code openblas}
 * @param version  its version, or null when unknown
 * @param library  the file the loader unpacked and loaded, or null when none was loaded
 * @param platform the platform as the JVM names it, for example {@code linux-x86_64}
 * @param loaded   true when the library loaded and passed its start-up self-test
 * @param serving  true while calls are answered by the library (loaded, not tripped, not switched off)
 * @param reason   why it is not loaded or not serving, in words; empty while serving
 */
public record NativeInfo(String name, String version, String library, String platform, boolean loaded, boolean serving, String reason) {
}
