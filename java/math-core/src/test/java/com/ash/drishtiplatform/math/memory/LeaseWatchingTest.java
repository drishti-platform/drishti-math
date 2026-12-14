/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.memory;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Test;

/** A lease that watches its owner's own lease (the engine API's lease is polled, not told). */
class LeaseWatchingTest {
    @Test
    void anOpenWatchedLeaseIsOpen() {
        AtomicBoolean owner = new AtomicBoolean(true);
        Lease l = Lease.watching("rows", owner::get);
        assertTrue(l.isOpen());
        assertDoesNotThrow(l::requireOpen);
    }

    @Test
    void whenTheOwnerReleasesTheLeaseIsClosedInWords() {
        AtomicBoolean owner = new AtomicBoolean(true);
        Lease l = Lease.watching("rows of version 7", owner::get);
        owner.set(false);
        assertFalse(l.isOpen());
        MathException e = assertThrows(MathException.class, l::requireOpen);
        assertTrue(e.getMessage().contains("rows of version 7"), e.getMessage());
        assertTrue(e.getMessage().contains("host closed its lease"), e.getMessage());
    }

    @Test
    void aSpanOverAWatchedLeaseFailsAfterTheOwnerReleases() {
        AtomicBoolean owner = new AtomicBoolean(true);
        DoubleBuffer b = ByteBuffer.allocateDirect(32).order(ByteOrder.nativeOrder()).asDoubleBuffer();
        b.put(0, 4.5);
        Span s = Span.of(Lease.watching("rows", owner::get), Vec.of(b));
        assertEquals(4.5, s.get(0));
        owner.set(false);
        assertThrows(MathException.class, () -> s.get(0));
    }

    @Test
    void closeRunsItsOwnActionsOnceNewestFirstAndStaysClosed() {
        List<String> ran = new ArrayList<>();
        Lease l = Lease.watching("rows", () -> true);
        l.onClose(() -> ran.add("a")).onClose(() -> ran.add("b"));
        l.close();
        l.close();
        assertEquals(List.of("b", "a"), ran);
        assertFalse(l.isOpen());
        assertThrows(MathException.class, l::requireOpen);
    }

    @Test
    void aNullSupplierIsRefused() {
        assertThrows(IllegalArgumentException.class, () -> Lease.watching("rows", null));
    }
}
