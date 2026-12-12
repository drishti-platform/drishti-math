/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.memory;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathHealth;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class WorkspaceTest {
    @TempDir
    Path dir;

    private long files() throws Exception {
        try (Stream<Path> s = Files.list(dir)) {
            return s.count();
        }
    }

    @Test
    void servesExactLengthsInChunksAndZeroFillsReusedSlabs() {
        try (Workspace w = new Workspace(Workspace.Options.inMemory(1 << 20).withChunkDoubles(1024))) {
            Workspace.Scratch a = w.allocate(2500);
            assertEquals(2500, a.length());
            assertEquals(3, a.span().asSpan().chunkCount());
            assertFalse(a.spilled());
            a.span().fill(5.0);
            a.span().set(2499, 6.0);
            assertEquals(6.0, a.span().get(2499));
            assertThrows(IndexOutOfBoundsException.class, () -> a.span().get(2500));
            long used = w.usedBytes();
            assertTrue(used >= 2500 * 8L && used <= 4096 * 8L, "used " + used);
            a.close();
            assertEquals(0, w.usedBytes());
            assertEquals(used, w.peakBytes());
            Workspace.Scratch b = w.allocate(2500); // reuses the pooled slabs, zero-filled
            for (long i = 0; i < 2500; i++) {
                assertEquals(0.0, b.span().get(i));
            }
            b.close();
        }
    }

    @Test
    void aClosedScratchRefusesAccess() {
        try (Workspace w = new Workspace(Workspace.Options.inMemory(1 << 20))) {
            Workspace.Scratch a = w.allocate(100);
            a.close();
            assertThrows(MathException.class, () -> a.span().get(0));
            assertThrows(MathException.class, () -> a.span().set(0, 1.0));
        }
    }

    @Test
    void refusesInWordsAboveTheCapWhenSpillIsNotAllowed() {
        try (Workspace w = new Workspace(Workspace.Options.inMemory(64 * 1024))) {
            Workspace.Scratch ok = w.allocate(4096); // 32 KiB
            MathException e = assertThrows(MathException.class, () -> w.allocate(100_000));
            assertTrue(e.getMessage().contains("65536") && e.getMessage().contains("no spill folder"), e.getMessage());
            ok.close();
            w.allocate(8192).close(); // exactly the cap
        }
    }

    @Test
    void spillsToTheNamedFolderAndRemovesTheFileOnClose() throws Exception {
        try (Workspace w = new Workspace(Workspace.Options.withSpill(64 * 1024, dir, 4 << 20).withChunkDoubles(5000))) {
            Workspace.Scratch big = w.allocate(100_000); // 800 kB > cap
            assertTrue(big.spilled());
            assertEquals(20, big.span().asSpan().chunkCount());
            assertEquals(1, files());
            assertEquals(100_000 * 8L, w.spilledBytes());
            assertEquals(MathHealth.State.DEGRADED, w.health().state());
            big.span().set(99_999, 4.25);
            assertEquals(4.25, big.span().get(99_999));
            Workspace.Scratch small = w.allocate(1000);
            assertFalse(small.spilled());
            assertThrows(MathException.class, () -> w.allocate(1_000_000)); // 8 MB > spill cap of 4 MiB
            big.close();
            assertEquals(0, files());
            assertEquals(0, w.spilledBytes());
            assertEquals(MathHealth.State.UP, w.health().state());
            assertEquals(1, w.spillCount());
            small.close();
        }
    }

    @Test
    void closingTheWorkspaceReleasesEverythingAndTheWorkspaceIsDown() throws Exception {
        Workspace w = new Workspace(Workspace.Options.withSpill(1024, dir, 1 << 20));
        Workspace.Scratch s = w.allocate(10_000);
        assertEquals(1, files());
        w.close();
        w.close();
        assertEquals(0, files());
        assertThrows(MathException.class, () -> s.span().get(0));
        assertThrows(MathException.class, () -> w.allocate(1));
        assertEquals(MathHealth.State.DOWN, w.health().state());
    }

    @Test
    void poolIsDroppedToMakeRoomUnderTheCap() {
        try (Workspace w = new Workspace(Workspace.Options.inMemory(64 * 1024).withChunkDoubles(1 << 20))) {
            w.allocate(4096).close(); // 32 KiB pooled
            w.allocate(8192).close(); // needs the whole cap: the pooled slab is dropped
            assertEquals(0, w.usedBytes());
            assertEquals(64 * 1024, w.peakBytes());
        }
    }
}
