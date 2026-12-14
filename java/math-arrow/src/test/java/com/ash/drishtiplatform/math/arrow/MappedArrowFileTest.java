/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.arrow;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;

/** The mapped Arrow IPC file reader, over files written by pyarrow (tools/math_arrow_fixtures.py): every type, and every refusal. */
class MappedArrowFileTest {

    static Path fixture(String name) throws Exception {
        return Path.of(MappedArrowFileTest.class.getResource("/arrow/" + name).toURI());
    }

    private static boolean valid(ByteBuffer bitmap, int i) {
        return bitmap == null || (bitmap.get(i >> 3) & (1 << (i & 7))) != 0;
    }

    private static String text(MappedArrowFile f, int batch, String column, int i) {
        ByteBuffer off = f.offsets(batch, column).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer data = f.data(batch, column);
        byte[] b = new byte[off.getInt((i + 1) * 4) - off.getInt(i * 4)];
        data.duplicate().position(off.getInt(i * 4)).get(b);
        return new String(b, StandardCharsets.UTF_8);
    }

    @Test
    void everyFieldHasItsTypeWord() throws Exception {
        try (MappedArrowFile f = MappedArrowFile.open(fixture("all_types.arrow"))) {
            assertEquals(List.of("int64", "float64", "bool", "utf8", "date32", "timestamp_us_utc", "decimal128(20,2)", "dict_utf8", "list_float64[3]"),
                    f.fields().stream().map(MappedArrowFile.Field::type).toList());
            assertEquals(2, f.batches());
            assertEquals(6, f.rows());
            assertEquals(3, f.batchRows(1));
            assertEquals(20, f.field("M").precision());
            assertEquals(2, f.field("M").scale());
            assertEquals(3, f.field("V").width());
        }
    }

    @Test
    void valuesAndValidityReadBackInPlace() throws Exception {
        try (MappedArrowFile f = MappedArrowFile.open(fixture("all_types.arrow"))) {
            for (int b = 0; b < 2; b++) {
                int k = b * 10;
                var ints = f.data(b, "I").asLongBuffer();
                assertEquals(k + 1, ints.get(0));
                assertEquals(k + 3, ints.get(2));
                assertFalse(valid(f.validity(b, "I"), 1));
                assertEquals(1, f.nullCount(b, "I"));
                var floats = f.data(b, "F").asDoubleBuffer();
                assertEquals(k + 0.5, floats.get(0));
                assertTrue(Double.isNaN(floats.get(2)));
                assertTrue(valid(f.validity(b, "F"), 2), "a NaN value is not a null");
                assertEquals(1, f.data(b, "B").get(0) & 1);
                assertEquals("a" + k, text(f, b, "S", 0));
                assertEquals("héllo", text(f, b, "S", 2));
                assertEquals(1 + k, f.data(b, "D").asIntBuffer().get(0));
                assertEquals(1_700_000_000_123_456L + k, f.data(b, "T").asLongBuffer().get(0));
                ByteBuffer dec = f.data(b, "M");
                byte[] be = new byte[16];
                for (int i = 0; i < 16; i++) {
                    be[15 - i] = dec.get(i);
                }
                assertEquals(new BigDecimal("1.50").add(BigDecimal.valueOf(k)), new BigDecimal(new BigInteger(be), 2));
                var v = f.child(b, "V").asDoubleBuffer();
                assertEquals(9, v.remaining());
                assertEquals(k + 4.0, v.get(4));
                assertEquals(0, f.childNullCount(b, "V"));
            }
            assertEquals(2, f.dictionarySize("K"));
            ByteBuffer off = f.dictionaryOffsets("K").order(ByteOrder.LITTLE_ENDIAN);
            assertEquals(2, off.getInt(8));
            assertEquals("xy", StandardCharsets.UTF_8.decode(f.dictionaryValues("K")).toString());
            assertEquals(1, f.data(1, "K").asIntBuffer().get(2));
        }
    }

    @Test
    void theBuffersAreReadOnlySlicesOfTheMap() throws Exception {
        try (MappedArrowFile f = MappedArrowFile.open(fixture("plain.arrow"))) {
            ByteBuffer d = f.data(0, "X");
            assertTrue(d.isReadOnly());
            assertEquals(ByteOrder.LITTLE_ENDIAN, d.order());
            assertEquals(4 * 8, d.remaining());
            assertThrows(java.nio.ReadOnlyBufferException.class, () -> d.put(0, (byte) 1));
        }
    }

    @Test
    void anEmptyFileHasItsSchemaAndNoBatches() throws Exception {
        try (MappedArrowFile f = MappedArrowFile.open(fixture("empty.arrow"))) {
            assertEquals(0, f.batches());
            assertEquals(0, f.rows());
            assertEquals(9, f.fields().size());
        }
    }

    @Test
    void accessorsFailAfterClose() throws Exception {
        MappedArrowFile f = MappedArrowFile.open(fixture("plain.arrow"));
        f.close();
        assertTrue(assertThrows(MathException.class, () -> f.data(0, "X")).getMessage().contains("is closed"));
    }

    @Test
    void theRefusalsAreInWords() throws Exception {
        assertTrue(assertThrows(MathException.class, () -> MappedArrowFile.open(fixture("compressed.arrow"))).getMessage().contains("compressed"));
        assertTrue(assertThrows(MathException.class, () -> MappedArrowFile.open(fixture("float32.arrow"))).getMessage().contains("not float64"));
        assertTrue(assertThrows(MathException.class, () -> MappedArrowFile.open(fixture("zoned.arrow"))).getMessage().contains("timestamp that is not microseconds in UTC"));
        assertTrue(assertThrows(MathException.class, () -> MappedArrowFile.open(fixture("torn.arrow"))).getMessage().contains("cannot be read"));
        assertTrue(assertThrows(MathException.class, () -> MappedArrowFile.open(fixture("stream.arrows"))).getMessage().contains("magic is missing"));
    }
}
