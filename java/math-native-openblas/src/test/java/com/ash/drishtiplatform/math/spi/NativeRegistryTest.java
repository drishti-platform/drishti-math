/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.MutableMat;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

/** The registry, the mode switch and the health with the native module on the class path, whether or not the library loads. */
class NativeRegistryTest {
    private static final DrishtiMath.Mode START = DrishtiMath.mode();

    @AfterEach
    void restore() {
        DrishtiMath.setMode(START);
    }

    @Test
    void theProviderIsListedAfterJavaAndAppearsInTheRegistry() {
        assertEquals("java", DrishtiMath.providers().get(0).name());
        assertTrue(DrishtiMath.providers().stream().anyMatch(p -> p.name().equals("openblas")));
        assertEquals(1, DrishtiMath.natives().size());
        NativeInfo i = DrishtiMath.natives().get(0);
        assertEquals("openblas", i.name());
        assertFalse(i.platform().isBlank());
        assertTrue(i.loaded() || !i.reason().isBlank(), "not loaded means a reason in words");
    }

    @Test
    void javaModeServesJavaWithoutAWarningAndAutoComesBack() {
        DrishtiMath.setMode(DrishtiMath.Mode.JAVA);
        assertEquals("java", DrishtiMath.linearAlgebra().name());
        assertEquals(MathHealth.State.UP, DrishtiMath.health().state());
        assertTrue(DrishtiMath.natives().stream().noneMatch(NativeInfo::serving));
        DrishtiMath.setMode(DrishtiMath.Mode.AUTO);
        NativeInfo i = DrishtiMath.natives().get(0);
        assertEquals(i.serving() ? "openblas" : "java", DrishtiMath.linearAlgebra().name());
        if (!i.loaded()) {
            assertEquals(MathHealth.State.DEGRADED, DrishtiMath.health().state());
        }
    }

    @Test
    void aReferenceKeptByTheCallerFollowsTheSwitch() {
        LinearAlgebra kept = DrishtiMath.linearAlgebra();
        DrishtiMath.setMode(DrishtiMath.Mode.JAVA);
        assertEquals("java", kept.name());
        MutableMat c = MutableMat.zeros(2, 2);
        Mat a = Mat.ofRows(new double[] {1, 2}, new double[] {3, 4});
        kept.gemm(1.0, a, a, 0.0, c);
        assertArrayEquals(new double[] {7, 10, 15, 22}, c.asMat().toRowMajorArray());
    }

    @Test
    void withoutANamedUnpackFolderNothingIsUnpackedAndJavaServes() {
        String old = System.getProperty("org.bytedeco.javacpp.cachedir");
        System.clearProperty("org.bytedeco.javacpp.cachedir");
        try {
            OpenBlasProvider p = new OpenBlasProvider();
            assertNull(p.linearAlgebra());
            assertEquals(MathHealth.State.DEGRADED, p.health().state());
            assertFalse(p.nativeInfo().loaded());
            assertFalse(p.nativeInfo().reason().isBlank());
        } finally {
            if (old != null) {
                System.setProperty("org.bytedeco.javacpp.cachedir", old);
            }
        }
    }

    @Test
    void thePlatformNameIsStable() {
        assertTrue(OpenBlasProvider.platform().matches("[a-z]+-[a-z0-9_]+"), OpenBlasProvider.platform());
    }

    @Test
    void retestOfALoadedProviderIsUp() {
        OpenBlasProvider p = new OpenBlasProvider();
        if (p.linearAlgebra() != null) {
            assertEquals(MathHealth.State.UP, p.retest().state());
            assertNull(((GuardedLinearAlgebra) p.linearAlgebra()).tripped());
        }
    }
}
