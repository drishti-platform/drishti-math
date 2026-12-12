/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.memory;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class MappedFileTest {
    @TempDir
    Path dir;

    @Test
    void writesThenReadsBackWithOddChunksInBothByteOrders() throws Exception {
        for (ByteOrder order : new ByteOrder[] {ByteOrder.LITTLE_ENDIAN, ByteOrder.BIG_ENDIAN}) {
            Path f = dir.resolve("a-" + order + ".bin");
            SplittableRandom r = new SplittableRandom(7);
            double[] data = new double[10_007];
            for (int i = 0; i < data.length; i++) {
                data[i] = r.nextDouble() - 0.5;
            }
            try (MappedFile w = MappedFile.create(f, data.length, order, 1000)) {
                assertEquals(11, w.span().chunkCount());
                w.mutableSpan().write(0, data, 0, data.length);
                w.flush();
            }
            assertEquals(data.length * 8L, Files.size(f));
            try (MappedFile ro = MappedFile.openReadOnly(f, order, 3333)) {
                assertEquals(4, ro.span().chunkCount());
                assertArrayEquals(data, ro.span().toArray(0, data.length));
                assertThrows(MathException.class, ro::mutableSpan);
            }
        }
    }

    @Test
    void theFileHoldsTheBytesOfTheRequestedOrder() throws Exception {
        Path f = dir.resolve("order.bin");
        try (MappedFile w = MappedFile.create(f, 2, ByteOrder.LITTLE_ENDIAN)) {
            w.mutableSpan().set(0, 1.5);
            w.mutableSpan().set(1, -2.0);
        }
        ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(f)).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(1.5, b.getDouble(0));
        assertEquals(-2.0, b.getDouble(8));
    }

    @Test
    void closingRefusesLaterAccess() {
        Path f = dir.resolve("c.bin");
        MappedFile m = MappedFile.create(f, 100, ByteOrder.nativeOrder());
        MutableSpan w = m.mutableSpan();
        w.set(5, 3.0);
        assertEquals(3.0, m.span().get(5));
        m.close();
        m.close();
        assertThrows(MathException.class, () -> m.span().get(5));
        assertThrows(MathException.class, () -> w.set(5, 1.0));
        assertThrows(MathException.class, m::flush);
    }

    @Test
    void refusesAFileThatIsNotWholeDoublesAndNeverOverwrites() throws Exception {
        Path odd = dir.resolve("odd.bin");
        Files.write(odd, new byte[13]);
        MathException e = assertThrows(MathException.class, () -> MappedFile.openReadOnly(odd, ByteOrder.nativeOrder()));
        assertTrue(e.getMessage().contains("13 bytes"), e.getMessage());
        assertThrows(MathException.class, () -> MappedFile.create(odd, 4, ByteOrder.nativeOrder()));
        assertThrows(MathException.class, () -> MappedFile.openReadOnly(dir.resolve("missing.bin"), ByteOrder.nativeOrder()));
        assertThrows(IllegalArgumentException.class, () -> MappedFile.create(dir.resolve("z.bin"), 4, ByteOrder.nativeOrder(), 0));
    }

    @Test
    void anEmptyFileIsAnEmptySpan() throws Exception {
        Path f = dir.resolve("empty.bin");
        Files.write(f, new byte[0]);
        try (MappedFile m = MappedFile.openReadOnly(f, ByteOrder.nativeOrder())) {
            assertEquals(0, m.span().length());
            assertEquals(0, m.span().chunkCount());
        }
    }
}
