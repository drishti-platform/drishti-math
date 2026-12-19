/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

/**
 * Selection stays as before: with both providers on the class path, mode {@code auto} serves the JavaCPP provider and the FFM one stays a
 * preview that is not even loaded; only mode {@code ffm} serves it; the registry and the health say which one answers. The guards in front of
 * the FFM kernels are the JavaCPP provider's own.
 */
class FfmRegistryTest {
    private static final DrishtiMath.Mode START = DrishtiMath.mode();

    @AfterEach
    void restore() {
        DrishtiMath.setMode(START);
    }

    private static NativeInfo entry(String name) {
        return DrishtiMath.natives().stream().filter(i -> i.name().equals(name)).findFirst().orElseThrow(() -> new AssertionError("no registry entry " + name));
    }

    private static long serving() {
        return DrishtiMath.natives().stream().filter(NativeInfo::serving).count();
    }

    @Test
    void autoServesTheJniProviderAndTheFfmOneIsAPreview() {
        assertEquals(DrishtiMath.Mode.AUTO, START, "the default start-up mode");
        DrishtiMath.setMode(DrishtiMath.Mode.AUTO);
        List<String> names = DrishtiMath.providers().stream().map(MathProvider::name).toList();
        assertTrue(names.contains("openblas") && names.contains(FfmOpenBlasProvider.NAME), names.toString());
        assertEquals("openblas", DrishtiMath.arrayBlas().name());
        assertEquals("openblas", DrishtiMath.linearAlgebra().name());
        NativeInfo f = entry(FfmOpenBlasProvider.NAME);
        assertFalse(f.serving());
        assertFalse(f.reason().isBlank(), "a preview that does not serve says why");
        assertTrue(entry("openblas").serving());
        assertEquals(1, serving());
        assertEquals(MathHealth.State.UP, DrishtiMath.health().state(), () -> "a preview never lowers the health in auto: " + DrishtiMath.health().reasons());
    }

    @Test
    void modeFfmServesTheFfmProviderAndSaysSo() {
        MathHealth h = DrishtiMath.setMode(DrishtiMath.Mode.FFM);
        assertEquals(MathHealth.State.UP, h.state(), () -> h.reasons().toString());
        assertEquals(FfmOpenBlasProvider.NAME, DrishtiMath.arrayBlas().name());
        assertEquals(FfmOpenBlasProvider.NAME, DrishtiMath.linearAlgebra().name());
        assertTrue(DrishtiMath.arrayBlas().isNative());
        NativeInfo f = entry(FfmOpenBlasProvider.NAME);
        assertTrue(f.loaded() && f.serving(), f.toString());
        assertEquals("0.3.26", f.version());
        assertTrue(f.library().contains("drishti-math-ffm"), f.library());
        NativeInfo j = entry("openblas");
        assertFalse(j.serving());
        assertEquals("not selected (mode ffm)", j.reason());
        assertEquals(1, serving());
        double[] a = {1, 3, 2, 4};                                    // column-major [[1, 2], [3, 4]]
        double[] c = new double[4];
        DrishtiMath.arrayBlas().dgemm(false, false, 2, 2, 2, 1.0, a, 0, 2, a, 0, 2, 0.0, c, 0, 2);
        assertEquals(List.of(7.0, 15.0, 10.0, 22.0), List.of(c[0], c[1], c[2], c[3]));
        DrishtiMath.setMode(DrishtiMath.Mode.JAVA);
        assertEquals("java", DrishtiMath.arrayBlas().name());
        assertEquals(0, serving());
        assertEquals("switched off (mode java)", entry(FfmOpenBlasProvider.NAME).reason());
        DrishtiMath.setMode(DrishtiMath.Mode.AUTO);
        assertEquals("openblas", DrishtiMath.arrayBlas().name());
        assertEquals("preview: serves only in mode ffm", entry(FfmOpenBlasProvider.NAME).reason());
    }

    @Test
    void badArgumentsNeverReachTheFfmKernels() {
        DrishtiMath.setMode(DrishtiMath.Mode.FFM);
        ArrayBlas b = DrishtiMath.arrayBlas();
        assertEquals(FfmOpenBlasProvider.NAME, b.name());
        double[] small = new double[3];
        assertThrows(IllegalArgumentException.class, () -> b.dgemm(false, false, 2, 2, 2, 1, small, 0, 2, small, 0, 2, 0, small, 0, 2));
        assertThrows(IllegalArgumentException.class, () -> b.ddot(4, small, 0, small, 0));
        assertThrows(IllegalArgumentException.class, () -> b.daxpy(2, 1, small, 2, small, 0));
        assertThrows(IllegalArgumentException.class, () -> b.dgemv(false, 2, 1, 1, small, 0, 1, small, 0, 0, small, 0));
        assertThrows(IllegalArgumentException.class, () -> DrishtiMath.linearAlgebra().gemm(1, com.ash.drishtiplatform.math.core.Mat.rowMajor(small, 1, 3),
                com.ash.drishtiplatform.math.core.Mat.rowMajor(small, 1, 3), 0, com.ash.drishtiplatform.math.core.MutableMat.zeros(1, 3)));
        assertEquals(FfmOpenBlasProvider.NAME, b.name(), "a refused argument is the caller's error, not a trip");
    }

    @Test
    void theBreakerTripsToJavaAndARetestClosesIt() {
        FfmOpenBlasProvider p = new FfmOpenBlasProvider();
        assertNull(p.linearAlgebra(), "not loaded outside mode ffm");
        assertEquals(MathHealth.State.UP, p.retest().state(), () -> p.nativeInfo().reason());
        GuardedLinearAlgebra g = (GuardedLinearAlgebra) p.linearAlgebra();
        String[] heard = new String[1];
        p.onTrip(r -> heard[0] = r);
        g.trip("injected");
        assertEquals("injected", heard[0]);
        assertEquals("java", p.arrayBlas().name());
        assertEquals("java", p.linearAlgebra().name());
        assertEquals(MathHealth.State.DEGRADED, p.health().state());
        assertFalse(p.nativeInfo().serving());
        assertEquals(MathHealth.State.UP, p.retest().state());
        assertEquals(FfmOpenBlasProvider.NAME, p.arrayBlas().name());
    }

    @Test
    void withoutANamedUnpackFolderNothingLoadsAndJavaServes() {
        String old = System.getProperty("org.bytedeco.javacpp.cachedir");
        System.clearProperty("org.bytedeco.javacpp.cachedir");
        try {
            FfmOpenBlasProvider p = new FfmOpenBlasProvider();
            MathHealth h = p.retest();
            assertEquals(MathHealth.State.DEGRADED, h.state());
            assertTrue(h.reasons().get(0).contains("not named"), h.reasons().toString());
            assertNull(p.arrayBlas());
            assertFalse(p.nativeInfo().loaded());
        } finally {
            if (old != null) {
                System.setProperty("org.bytedeco.javacpp.cachedir", old);
            }
        }
    }

    @Test
    void theFilesOfEachPlatformAreNamed() {
        assertEquals("libopenblas.so.0", FfmKernels.files("linux-x86_64").get(0));
        assertEquals(List.of("libopenblas.dll"), FfmKernels.files("windows-x86_64"));
        assertTrue(FfmKernels.files("macosx-arm64").isEmpty());
        assertNotNull(OpenBlasProvider.bundledLibraryHash());
    }
}
