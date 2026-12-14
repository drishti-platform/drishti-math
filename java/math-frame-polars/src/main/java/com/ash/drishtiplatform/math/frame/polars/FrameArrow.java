/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame.polars;

import com.ash.drishtiplatform.math.arrow.MappedArrowFile;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.frame.Column;
import com.ash.drishtiplatform.math.frame.Frame;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.BitVector;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowFileWriter;
import org.apache.arrow.vector.types.FloatingPointPrecision;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;

/**
 * Frames to and from Arrow IPC files, the hand-over of route R1. {@link #write} writes a frame as one Arrow file (record batches of at most
 * 65,536 rows); {@link #read} and {@link #open} read a one-batch file in place: float64 columns are {@link Vec} views over the map
 * (a copy only for the validity of a column with nulls), int64, bool and text columns are decoded into the column's arrays.
 */
public final class FrameArrow {
    /** Rows of one record batch written. */
    static final int BATCH_ROWS = 65_536;

    private FrameArrow() {
    }

    /** Writes the frame as an Arrow IPC file (float64, int64, bool and utf8 with validity). An empty frame is written as one empty batch. */
    public static void write(Frame f, Path file) {
        List<Field> fields = new ArrayList<>();
        for (Column c : f.columns()) {
            ArrowType t = switch (c.type()) {
                case FLOAT64 -> new ArrowType.FloatingPoint(FloatingPointPrecision.DOUBLE);
                case INT64 -> new ArrowType.Int(64, true);
                case BOOL -> ArrowType.Bool.INSTANCE;
                case STRING -> ArrowType.Utf8.INSTANCE;
            };
            fields.add(Field.nullable(c.name(), t));
        }
        try {
            if (file.getParent() != null) {
                Files.createDirectories(file.getParent());
            }
            try (BufferAllocator alloc = new RootAllocator();
                    VectorSchemaRoot root = VectorSchemaRoot.create(new Schema(fields), alloc);
                    FileChannel ch = FileChannel.open(file, StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE);
                    ArrowFileWriter w = new ArrowFileWriter(root, null, ch)) {
                w.start();
                int rows = f.rows();
                int at = 0;
                do {
                    int n = Math.min(BATCH_ROWS, rows - at);
                    root.allocateNew();
                    for (int k = 0; k < f.width(); k++) {
                        fill(root.getVector(k), f.columns().get(k), at, n);
                    }
                    root.setRowCount(n);
                    w.writeBatch();
                    at += n;
                } while (at < rows);
                w.end();
            }
        } catch (IOException e) {
            throw new MathException("could not write the Arrow file " + file + ": " + e.getMessage());
        }
    }

    private static void fill(FieldVector v, Column c, int from, int n) {
        for (int i = 0; i < n; i++) {
            int r = from + i;
            if (c.isNull(r)) {
                v.setNull(i);
                continue;
            }
            switch (c.type()) {
                case FLOAT64 -> ((Float8Vector) v).setSafe(i, c.getDouble(r));
                case INT64 -> ((BigIntVector) v).setSafe(i, c.getLong(r));
                case BOOL -> ((BitVector) v).setSafe(i, c.getBool(r) ? 1 : 0);
                case STRING -> ((VarCharVector) v).setSafe(i, c.getString(r).getBytes(StandardCharsets.UTF_8));
            }
        }
        v.setValueCount(n);
    }

    /**
     * Opens a caller-owned one-batch Arrow IPC file and answers its frame, read in place. The caller keeps the file and deletes it; a frame
     * from this call is handed to a worker by its file, with no rewrite.
     */
    public static Frame open(Path file) {
        return FrameFiles.adopt(read(MappedArrowFile.open(file)), file, () -> { });
    }

    /** The frame of a mapped one-batch Arrow file (a worker's answer), read in place. */
    public static Frame read(MappedArrowFile file) {
        if (file.batches() > 1) {
            throw new MathException("a frame result is one record batch; this file has " + file.batches());
        }
        List<MappedArrowFile.Field> fields = file.fields();
        for (MappedArrowFile.Field fd : fields) {
            if (!List.of("float64", "int64", "bool", "utf8").contains(fd.type())) {
                throw new MathException("frame columns are float64, int64, bool or string; " + fd.name() + " is " + fd.type());
            }
        }
        int rows = file.batches() == 0 ? 0 : file.batchRows(0);
        List<Column> cols = new ArrayList<>();
        for (MappedArrowFile.Field fd : fields) {
            cols.add(column(file, fd, rows));
        }
        return Frame.of(cols);
    }

    private static Column column(MappedArrowFile file, MappedArrowFile.Field fd, int rows) {
        String name = fd.name();
        if (rows == 0) {
            return switch (fd.type()) {
                case "float64" -> Column.doubles(name, new double[0]);
                case "int64" -> Column.longs(name, new long[0]);
                case "bool" -> Column.bools(name, new boolean[0]);
                default -> Column.strings(name, new String[0]);
            };
        }
        boolean[] valid = validity(file, name, rows);
        ByteBuffer data = file.data(0, name);
        switch (fd.type()) {
            case "float64": {
                ByteBuffer d = data.duplicate().order(ByteOrder.LITTLE_ENDIAN);
                d.limit(d.position() + rows * 8);
                Column c = Column.doubles(name, Vec.of(d.asDoubleBuffer()));
                return valid == null ? c : c.withValidity(valid);
            }
            case "int64": {
                long[] v = new long[rows];
                data.duplicate().order(ByteOrder.LITTLE_ENDIAN).asLongBuffer().get(v);
                Column c = Column.longs(name, v);
                return valid == null ? c : c.withValidity(valid);
            }
            case "bool": {
                boolean[] v = new boolean[rows];
                for (int i = 0; i < rows; i++) {
                    v[i] = (data.get(i >> 3) >> (i & 7) & 1) != 0;
                }
                Column c = Column.bools(name, v);
                return valid == null ? c : c.withValidity(valid);
            }
            default: {
                ByteBuffer off = file.offsets(0, name).duplicate().order(ByteOrder.LITTLE_ENDIAN);
                String[] v = new String[rows];
                byte[] buf = new byte[0];
                for (int i = 0; i < rows; i++) {
                    if (valid != null && !valid[i]) {
                        v[i] = null;
                        continue;
                    }
                    int a = off.getInt(i * 4);
                    int len = off.getInt(i * 4 + 4) - a;
                    if (buf.length < len) {
                        buf = new byte[len];
                    }
                    ByteBuffer d = data.duplicate();
                    d.position(d.position() + a);
                    d.get(buf, 0, len);
                    v[i] = new String(buf, 0, len, StandardCharsets.UTF_8);
                }
                return Column.strings(name, v);
            }
        }
    }

    /** The validity as booleans, or null when the file states no nulls for the column. */
    private static boolean[] validity(MappedArrowFile file, String name, int rows) {
        ByteBuffer bits = file.validity(0, name);
        if (bits == null) {
            return null;
        }
        boolean[] ok = new boolean[rows];
        for (int i = 0; i < rows; i++) {
            ok[i] = (bits.get(i >> 3) >> (i & 7) & 1) != 0;
        }
        return ok;
    }
}
