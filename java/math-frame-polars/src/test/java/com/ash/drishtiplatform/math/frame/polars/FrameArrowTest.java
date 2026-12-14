/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame.polars;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.arrow.MappedArrowFile;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.Column;
import com.ash.drishtiplatform.math.frame.Frame;
import com.ash.drishtiplatform.math.frame.model.DataType;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.BitVector;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowFileReader;
import org.apache.arrow.vector.ipc.ArrowFileWriter;
import org.apache.arrow.vector.types.DateUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** Frames to Arrow files and back: every type, nulls, NaN, negative zero, empty frames, many batches, the zero-copy float64 view. */
class FrameArrowTest {
    @TempDir
    Path dir;

    private static Frame mixed(int n) {
        double[] d = new double[n];
        long[] l = new long[n];
        boolean[] b = new boolean[n];
        String[] s = new String[n];
        boolean[] dv = new boolean[n];
        boolean[] lv = new boolean[n];
        boolean[] bv = new boolean[n];
        for (int i = 0; i < n; i++) {
            d[i] = i % 7 == 0 ? Double.NaN : i % 11 == 0 ? -0.0 : i * 0.5;
            l[i] = i * 3L - 5;
            b[i] = i % 2 == 0;
            s[i] = i % 5 == 0 ? null : "téxt-" + i;
            dv[i] = i % 13 != 0;
            lv[i] = i % 17 != 0;
            bv[i] = i % 19 != 0;
        }
        return Frame.of(Column.doubles("d", d).withValidity(dv), Column.longs("l", l).withValidity(lv), Column.bools("b", b).withValidity(bv),
                Column.strings("s", s));
    }

    /** Reads every batch with the Arrow library itself, joined row after row, and compares with the frame cell by cell. */
    private static int compareWithArrowReader(Frame f, Path file) throws Exception {
        int batches = 0;
        int row = 0;
        try (RootAllocator a = new RootAllocator(); FileChannel ch = FileChannel.open(file, StandardOpenOption.READ);
                ArrowFileReader r = new ArrowFileReader(ch, a)) {
            VectorSchemaRoot root = r.getVectorSchemaRoot();
            while (r.loadNextBatch()) {
                batches++;
                assertTrue(root.getRowCount() <= 65_536);
                for (int i = 0; i < root.getRowCount(); i++, row++) {
                    for (int k = 0; k < f.width(); k++) {
                        Column c = f.columns().get(k);
                        Object got = root.getVector(k).isNull(i) ? null : switch (c.type()) {
                            case FLOAT64 -> ((Float8Vector) root.getVector(k)).get(i);
                            case INT64 -> ((BigIntVector) root.getVector(k)).get(i);
                            case BOOL -> ((BitVector) root.getVector(k)).get(i) != 0;
                            case STRING -> new String(((VarCharVector) root.getVector(k)).get(i), java.nio.charset.StandardCharsets.UTF_8);
                        };
                        Object want = c.get(row);
                        if (want instanceof Double w && got instanceof Double g) {
                            assertEquals(Double.doubleToLongBits(w), Double.doubleToLongBits(g), c.name() + " row " + row);
                        } else {
                            assertEquals(want, got, c.name() + " row " + row);
                        }
                    }
                }
            }
        }
        assertEquals(f.rows(), row);
        return batches;
    }

    @Test
    void everyTypeRoundTripsThroughTheArrowLibrary() throws Exception {
        for (int n : new int[] {1, 2, 100, 65_536, 65_537}) {
            Path file = dir.resolve("m" + n + ".arrow");
            FrameArrow.write(mixed(n), file);
            compareWithArrowReader(mixed(n), file);
        }
    }

    @Test
    void manyRowsAreManyBatchesOfAtMost65536() throws Exception {
        Path file = dir.resolve("big.arrow");
        FrameArrow.write(mixed(200_000), file);
        assertEquals(4, compareWithArrowReader(mixed(200_000), file));
    }

    @Test
    void anEmptyFrameKeepsItsColumns() throws Exception {
        Frame empty = Frame.of(Column.doubles("d", new double[0]), Column.strings("s", new String[0]));
        Path file = dir.resolve("empty.arrow");
        FrameArrow.write(empty, file);
        Frame back = FrameArrow.open(file);
        assertEquals(0, back.rows());
        assertEquals(List.of("d", "s"), back.names());
        assertEquals(DataType.STRING, back.column("s").type());
    }

    @Test
    void aOneBatchFileIsReadInPlace() throws Exception {
        Frame f = mixed(5_000);
        Path file = dir.resolve("one.arrow");
        FrameArrow.write(f, file);
        Frame back = FrameArrow.open(file);
        assertEquals(f.rows(), back.rows());
        assertTrue(back.sameAs(f), back.show(8));
        assertEquals(FrameFiles.fileOf(back).orElseThrow(), file);
        // the float64 column's values are the map itself, not a copy
        Frame plain = Frame.of(Column.doubles("x", 1.5, 2.5, 3.5));
        Path p2 = dir.resolve("plain.arrow");
        FrameArrow.write(plain, p2);
        Column x = FrameArrow.open(p2).column("x");
        assertTrue(x.vec().direct().isPresent(), "the float64 column is over a direct (mapped) buffer");
        assertEquals(2.5, x.vec().get(1));
    }

    @Test
    void aTwoBatchFileIsRefusedInWords() throws Exception {
        Path file = dir.resolve("two.arrow");
        FrameArrow.write(mixed(70_000), file);
        try (MappedArrowFile m = MappedArrowFile.open(file)) {
            MathException e = assertThrows(MathException.class, () -> FrameArrow.read(m));
            assertEquals("a frame result is one record batch; this file has 2", e.getMessage());
        }
    }

    @Test
    void aDateColumnIsRefusedInWords() throws Exception {
        Path file = dir.resolve("date.arrow");
        Schema schema = new Schema(List.of(Field.nullable("when", new ArrowType.Date(DateUnit.DAY))));
        try (RootAllocator a = new RootAllocator(); VectorSchemaRoot root = VectorSchemaRoot.create(schema, a);
                FileChannel ch = FileChannel.open(file, StandardOpenOption.CREATE, StandardOpenOption.WRITE);
                ArrowFileWriter w = new ArrowFileWriter(root, null, ch)) {
            w.start();
            root.allocateNew();
            ((org.apache.arrow.vector.DateDayVector) root.getVector(0)).setSafe(0, 5);
            root.setRowCount(1);
            w.writeBatch();
            w.end();
        }
        try (MappedArrowFile m = MappedArrowFile.open(file)) {
            MathException e = assertThrows(MathException.class, () -> FrameArrow.read(m));
            assertEquals("frame columns are float64, int64, bool or string; when is date32", e.getMessage());
        }
    }
}
