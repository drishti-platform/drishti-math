/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.arrow;

import com.ash.drishtiplatform.math.core.MathException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.flatbuf.Block;
import org.apache.arrow.flatbuf.DateUnit;
import org.apache.arrow.flatbuf.DictionaryBatch;
import org.apache.arrow.flatbuf.DictionaryEncoding;
import org.apache.arrow.flatbuf.Endianness;
import org.apache.arrow.flatbuf.Footer;
import org.apache.arrow.flatbuf.Message;
import org.apache.arrow.flatbuf.MessageHeader;
import org.apache.arrow.flatbuf.Precision;
import org.apache.arrow.flatbuf.RecordBatch;
import org.apache.arrow.flatbuf.Schema;
import org.apache.arrow.flatbuf.TimeUnit;
import org.apache.arrow.flatbuf.Type;

/**
 * An Arrow IPC <em>file</em> (the random-access format) mapped read-only, read in place: the buffers of every record batch are
 * {@link ByteBuffer} slices of the map, so nothing is copied and no Arrow allocator is held. The file is read through the Arrow flatbuffer
 * footer ({@code arrow-format}); the map is in pieces of at most 2 GB, a batch never straddling two (a batch over 2 GB is refused).
 *
 * <p>What it reads (one word per type, the same words the Python SDK and pack functions use): {@code int64}, {@code float64}, {@code bool},
 * {@code utf8}, {@code date32}, {@code timestamp_us_utc}, {@code decimal128(p,s)}, {@code dict_utf8} (int32 indices over one utf8
 * dictionary) and {@code list_float64[w]} (a fixed-size list of float64). It refuses, in words, compressed bodies, big-endian files, delta
 * dictionaries, more than one dictionary batch for a field, any other type, and a torn file (a missing magic or footer).
 *
 * <p>{@link #close()} drops this object's references to the map; a mapped buffer has no explicit unmap, so the operating system releases the memory
 * when the last slice is collected, and the file may be deleted only by its owner's lease (on Windows after that).
 */
public final class MappedArrowFile implements AutoCloseable {
    private static final byte[] MAGIC = "ARROW1".getBytes(StandardCharsets.US_ASCII);
    private static final long PIECE_LIMIT = Integer.MAX_VALUE;

    /** One column's schema: {@code type} is the word ({@code decimal128(20,2)}, {@code list_float64[509]}); the numbers are 0 when they do not apply. */
    public record Field(String name, String type, int width, int precision, int scale, boolean nullable) {
    }

    private enum Kind { INT64, FLOAT64, BOOL, UTF8, DATE32, TIMESTAMP, DECIMAL, DICT_UTF8, LIST_F64 }

    private record Col(Field field, Kind kind, int node, int buffer, int dictId) {
    }

    /** Where a block lives: its piece, and the start of its message and of its body inside that piece. */
    private record Place(int piece, long message, long body, long bodyLength) {
    }

    /** One parsed record batch (the buffers of a batch, or of a dictionary). */
    private record Batch(Place place, int rows, long[] nodeNulls, long[] bufOffset, long[] bufLength) {
    }

    private final Path path;
    private final long size;
    private MappedByteBuffer[] pieces;
    private final List<Col> cols = new ArrayList<>();
    private final Map<String, Col> byName = new HashMap<>();
    private final List<Batch> batches = new ArrayList<>();
    private final Map<Integer, Batch> dictionaries = new HashMap<>();
    private long rows;

    private MappedArrowFile(Path path, long size) {
        this.path = path;
        this.size = size;
    }

    /** Maps and parses the file; nothing of its data is read until a column is asked for. */
    public static MappedArrowFile open(Path file) {
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.READ)) {
            MappedArrowFile f = new MappedArrowFile(file, ch.size());
            f.parse(ch);
            return f;
        } catch (IOException e) {
            throw new MathException("could not map the Arrow file " + file + ": " + e.getMessage());
        }
    }

    // ------------------------------------------------------------------------------------------------------------ parsing

    private void parse(FileChannel ch) throws IOException {
        if (size < MAGIC.length * 2 + 4) {
            throw torn("it is too short to be an Arrow IPC file");
        }
        ByteBuffer head = ByteBuffer.allocate(MAGIC.length);
        ch.read(head, 0);
        ByteBuffer tail = ByteBuffer.allocate(4 + MAGIC.length).order(ByteOrder.LITTLE_ENDIAN);
        ch.read(tail, size - tail.capacity());
        if (!matches(head.array(), 0) || !matches(tail.array(), 4)) {
            throw torn("the Arrow file magic is missing (it is not an Arrow IPC file, or it is a stream)");
        }
        int footerLength = tail.getInt(0);
        long footerAt = size - tail.capacity() - footerLength;
        if (footerLength <= 0 || footerAt < MAGIC.length) {
            throw torn("its footer length is not valid");
        }
        ByteBuffer fb = ByteBuffer.allocate(footerLength).order(ByteOrder.LITTLE_ENDIAN);
        ch.read(fb, footerAt);
        fb.rewind();
        Footer footer = Footer.getRootAsFooter(fb);
        Schema schema = footer.schema();
        if (schema == null) {
            throw torn("its footer has no schema");
        }
        if (schema.endianness() != Endianness.Little) {
            throw new MathException("the Arrow file " + path + " is big-endian: only little-endian files are read in place");
        }
        List<Block> blocks = new ArrayList<>();
        List<Boolean> isDict = new ArrayList<>();
        for (int i = 0; i < footer.dictionariesLength(); i++) {
            blocks.add(footer.dictionaries(i));
            isDict.add(true);
        }
        for (int i = 0; i < footer.recordBatchesLength(); i++) {
            blocks.add(footer.recordBatches(i));
            isDict.add(false);
        }
        mapPieces(ch, blocks);
        schema(schema);
        for (int i = 0; i < blocks.size(); i++) {
            readBlock(blocks.get(i), pieceOf(blocks.get(i)), isDict.get(i));
        }
        for (Col c : cols) {
            if (c.kind == Kind.DICT_UTF8 && !batches.isEmpty() && !dictionaries.containsKey(c.dictId)) {
                throw torn("column " + c.field.name() + " is dictionary-encoded and its dictionary is missing");
            }
        }
        for (Batch b : batches) {
            rows += b.rows;
        }
    }

    private MathException torn(String why) {
        return new MathException("the Arrow file " + path + " cannot be read: " + why);
    }

    private static boolean matches(byte[] a, int at) {
        for (int i = 0; i < MAGIC.length; i++) {
            if (a[at + i] != MAGIC[i]) {
                return false;
            }
        }
        return true;
    }

    private final Map<Long, Integer> pieceByOffset = new HashMap<>();
    private final List<Long> pieceStarts = new ArrayList<>();

    private int pieceOf(Block b) {
        return pieceByOffset.get(b.offset());
    }

    /** Maps the blocks in pieces of at most 2 GB, cutting only between blocks. */
    private void mapPieces(FileChannel ch, List<Block> blocks) throws IOException {
        List<Block> sorted = new ArrayList<>(blocks);
        sorted.sort(Comparator.comparingLong(Block::offset));
        List<MappedByteBuffer> maps = new ArrayList<>();
        int i = 0;
        while (i < sorted.size()) {
            long start = sorted.get(i).offset();
            long end = start;
            int j = i;
            while (j < sorted.size()) {
                Block b = sorted.get(j);
                long blockEnd = b.offset() + b.metaDataLength() + b.bodyLength();
                if (blockEnd - start > PIECE_LIMIT) {
                    if (j == i) {
                        throw new MathException("the Arrow file " + path + " holds a record batch of more than 2 GB: it cannot be mapped in one piece");
                    }
                    break;
                }
                if (blockEnd > size) {
                    throw torn("a block reaches past the end of the file");
                }
                end = blockEnd;
                pieceByOffset.put(b.offset(), maps.size());
                j++;
            }
            maps.add(ch.map(FileChannel.MapMode.READ_ONLY, start, end - start));
            pieceStarts.add(start);
            i = j;
        }
        pieces = maps.toArray(new MappedByteBuffer[0]);
    }

    private void schema(Schema schema) {
        int node = 0;
        int buffer = 0;
        for (int i = 0; i < schema.fieldsLength(); i++) {
            org.apache.arrow.flatbuf.Field f = schema.fields(i);
            String name = f.name();
            boolean nullable = f.nullable();
            DictionaryEncoding dict = f.dictionary();
            Col col;
            int nodes = 1;
            int buffers = 2;
            if (dict != null) {
                org.apache.arrow.flatbuf.Int ix = dict.indexType();
                if (f.typeType() != Type.Utf8) {
                    throw unsupported(name, "a dictionary of something other than utf8");
                }
                if (ix == null || ix.bitWidth() != 32 || !ix.isSigned()) {
                    throw unsupported(name, "a dictionary with indices other than int32");
                }
                cols.add(new Col(new Field(name, "dict_utf8", 0, 0, 0, nullable), Kind.DICT_UTF8, node, buffer, (int) dict.id()));
                byName.put(name, cols.get(cols.size() - 1));
                node += 1;
                buffer += 2;
                continue;
            }
            switch (f.typeType()) {
                case Type.Int -> {
                    org.apache.arrow.flatbuf.Int t = (org.apache.arrow.flatbuf.Int) f.type(new org.apache.arrow.flatbuf.Int());
                    if (t.bitWidth() == 64 && t.isSigned()) {
                        col = new Col(new Field(name, "int64", 0, 0, 0, nullable), Kind.INT64, node, buffer, -1);
                    } else {
                        throw unsupported(name, "an integer of " + t.bitWidth() + " bits" + (t.isSigned() ? "" : " (unsigned)") + ": only int64");
                    }
                }
                case Type.FloatingPoint -> {
                    org.apache.arrow.flatbuf.FloatingPoint t = (org.apache.arrow.flatbuf.FloatingPoint) f.type(new org.apache.arrow.flatbuf.FloatingPoint());
                    if (t.precision() != Precision.DOUBLE) {
                        throw unsupported(name, "a float that is not float64");
                    }
                    col = new Col(new Field(name, "float64", 0, 0, 0, nullable), Kind.FLOAT64, node, buffer, -1);
                }
                case Type.Bool -> col = new Col(new Field(name, "bool", 0, 0, 0, nullable), Kind.BOOL, node, buffer, -1);
                case Type.Utf8 -> {
                    col = new Col(new Field(name, "utf8", 0, 0, 0, nullable), Kind.UTF8, node, buffer, -1);
                    buffers = 3;
                }
                case Type.Date -> {
                    org.apache.arrow.flatbuf.Date t = (org.apache.arrow.flatbuf.Date) f.type(new org.apache.arrow.flatbuf.Date());
                    if (t.unit() != DateUnit.DAY) {
                        throw unsupported(name, "a date in milliseconds: only date32");
                    }
                    col = new Col(new Field(name, "date32", 0, 0, 0, nullable), Kind.DATE32, node, buffer, -1);
                }
                case Type.Timestamp -> {
                    org.apache.arrow.flatbuf.Timestamp t = (org.apache.arrow.flatbuf.Timestamp) f.type(new org.apache.arrow.flatbuf.Timestamp());
                    if (t.unit() != TimeUnit.MICROSECOND || !"UTC".equals(t.timezone())) {
                        throw unsupported(name, "a timestamp that is not microseconds in UTC");
                    }
                    col = new Col(new Field(name, "timestamp_us_utc", 0, 0, 0, nullable), Kind.TIMESTAMP, node, buffer, -1);
                }
                case Type.Decimal -> {
                    org.apache.arrow.flatbuf.Decimal t = (org.apache.arrow.flatbuf.Decimal) f.type(new org.apache.arrow.flatbuf.Decimal());
                    if (t.bitWidth() != 128) {
                        throw unsupported(name, "a decimal of " + t.bitWidth() + " bits: only decimal128");
                    }
                    col = new Col(new Field(name, "decimal128(" + t.precision() + "," + t.scale() + ")", 0, t.precision(), t.scale(), nullable),
                            Kind.DECIMAL, node, buffer, -1);
                }
                case Type.FixedSizeList -> {
                    org.apache.arrow.flatbuf.FixedSizeList t = (org.apache.arrow.flatbuf.FixedSizeList) f.type(new org.apache.arrow.flatbuf.FixedSizeList());
                    org.apache.arrow.flatbuf.Field child = f.childrenLength() == 1 ? f.children(0) : null;
                    if (child == null || child.typeType() != Type.FloatingPoint
                            || ((org.apache.arrow.flatbuf.FloatingPoint) child.type(new org.apache.arrow.flatbuf.FloatingPoint())).precision() != Precision.DOUBLE) {
                        throw unsupported(name, "a fixed-size list of something other than float64");
                    }
                    col = new Col(new Field(name, "list_float64[" + t.listSize() + "]", t.listSize(), 0, 0, nullable), Kind.LIST_F64, node, buffer, -1);
                    nodes = 2;
                    buffers = 3;
                }
                default -> throw unsupported(name, "the Arrow type " + Type.name(f.typeType()));
            }
            cols.add(col);
            byName.put(name, col);
            node += nodes;
            buffer += buffers;
        }
    }

    private MathException unsupported(String column, String what) {
        return new MathException("the Arrow file " + path + ": column " + column + " is " + what
                + "; read in place are int64, float64, bool, utf8, date32, timestamp[us, UTC], decimal128, dictionary<int32, utf8> and fixed-size list of float64");
    }

    private void readBlock(Block block, int piece, boolean dictionary) {
        ByteBuffer p = pieces[piece];
        int at = (int) (block.offset() - pieceStarts.get(piece));
        int first = p.order(ByteOrder.LITTLE_ENDIAN).getInt(at);
        int msgAt = first == -1 ? at + 8 : at + 4;
        ByteBuffer mb = p.duplicate().order(ByteOrder.LITTLE_ENDIAN);
        mb.position(msgAt);
        Message m = Message.getRootAsMessage(mb);
        RecordBatch rb;
        int dictId = -1;
        if (dictionary) {
            if (m.headerType() != MessageHeader.DictionaryBatch) {
                throw torn("a dictionary block holds another message");
            }
            DictionaryBatch db = (DictionaryBatch) m.header(new DictionaryBatch());
            if (db.isDelta()) {
                throw new MathException("the Arrow file " + path + " holds a delta dictionary: only a whole dictionary is read in place");
            }
            dictId = (int) db.id();
            if (dictionaries.containsKey(dictId)) {
                throw new MathException("the Arrow file " + path + " holds more than one dictionary batch for dictionary " + dictId);
            }
            rb = db.data();
        } else {
            if (m.headerType() != MessageHeader.RecordBatch) {
                throw torn("a record batch block holds another message");
            }
            rb = (RecordBatch) m.header(new RecordBatch());
        }
        if (rb.compression() != null) {
            throw new MathException("the Arrow file " + path + " has compressed record batches: only uncompressed bodies are read in place");
        }
        long[] nulls = new long[rb.nodesLength()];
        for (int i = 0; i < nulls.length; i++) {
            nulls[i] = rb.nodes(i).nullCount();
        }
        long[] off = new long[rb.buffersLength()];
        long[] len = new long[off.length];
        for (int i = 0; i < off.length; i++) {
            off[i] = rb.buffers(i).offset();
            len[i] = rb.buffers(i).length();
        }
        long body = block.offset() - pieceStarts.get(piece) + block.metaDataLength();
        Batch b = new Batch(new Place(piece, msgAt, body, block.bodyLength()), (int) rb.length(), nulls, off, len);
        if (dictionary) {
            if (rb.nodesLength() != 1 || rb.buffersLength() != 3) {
                throw new MathException("the Arrow file " + path + ": dictionary " + dictId + " is not utf8; only utf8 dictionaries are read in place");
            }
            dictionaries.put(dictId, b);
        } else {
            if (rb.nodesLength() < cols.size() || rb.buffersLength() < cols.size()) {
                throw torn("a record batch has fewer buffers than the schema needs");
            }
            batches.add(b);
        }
    }

    // ------------------------------------------------------------------------------------------------------------ the answers

    /** The number of record batches. */
    public int batches() {
        return batches.size();
    }

    /** The rows of all batches. */
    public long rows() {
        return rows;
    }

    /** The rows of batch {@code b}. */
    public int batchRows(int b) {
        return batch(b).rows;
    }

    /** The columns, in file order. */
    public List<Field> fields() {
        return cols.stream().map(Col::field).toList();
    }

    /** The column named {@code name}. */
    public Field field(String name) {
        return col(name).field;
    }

    /** The null count the file states for a column of a batch (the validity bitmap's zero bits). */
    public long nullCount(int batch, String column) {
        Col c = col(column);
        return batch(batch).nodeNulls[c.node];
    }

    /** The null count the file states for the values inside a fixed-size list column of a batch. */
    public long childNullCount(int batch, String column) {
        Col c = col(column);
        if (c.kind != Kind.LIST_F64) {
            throw new MathException("column " + column + " is " + c.field.type() + ", not a list");
        }
        return batch(batch).nodeNulls[c.node + 1];
    }

    /**
     * The values buffer of a column of a batch, little-endian and read-only: 8 bytes a row for int64, float64, timestamp and decimal (16),
     * 4 for date32 and dict_utf8, a bitmap for bool, the character bytes for utf8. For a list column it is the list's own (empty) data; use
     * {@link #child}.
     */
    public ByteBuffer data(int batch, String column) {
        Col c = col(column);
        Batch b = batch(batch);
        return switch (c.kind) {
            case UTF8 -> slice(b, c.buffer + 2);
            case LIST_F64 -> throw new MathException("column " + column + " is a list: read its values with child()");
            default -> slice(b, c.buffer + 1);
        };
    }

    /** The validity bitmap of a column of a batch (bit set: valid), or null when the file states no nulls. */
    public ByteBuffer validity(int batch, String column) {
        Col c = col(column);
        Batch b = batch(batch);
        return b.nodeNulls[c.node] == 0 || b.bufLength[c.buffer] == 0 ? null : slice(b, c.buffer);
    }

    /** The int32 offsets of a utf8 column of a batch (rows + 1 of them). */
    public ByteBuffer offsets(int batch, String column) {
        Col c = col(column);
        if (c.kind != Kind.UTF8) {
            throw new MathException("column " + column + " is " + c.field.type() + ", not utf8");
        }
        return slice(batch(batch), c.buffer + 1);
    }

    /** The float64 values of a fixed-size list column of a batch: {@code rows * width} values, row after row. */
    public ByteBuffer child(int batch, String column) {
        Col c = col(column);
        if (c.kind != Kind.LIST_F64) {
            throw new MathException("column " + column + " is " + c.field.type() + ", not a list_float64");
        }
        return slice(batch(batch), c.buffer + 2);
    }

    /** The int32 offsets of the dictionary of a dict_utf8 column. */
    public ByteBuffer dictionaryOffsets(String column) {
        Col c = dictCol(column);
        return slice(dictionaries.get(c.dictId), 1);
    }

    /** The character bytes of the dictionary of a dict_utf8 column. */
    public ByteBuffer dictionaryValues(String column) {
        Col c = dictCol(column);
        return slice(dictionaries.get(c.dictId), 2);
    }

    /** The number of entries of the dictionary of a dict_utf8 column. */
    public int dictionarySize(String column) {
        return dictionaries.get(dictCol(column).dictId).rows;
    }

    private Col dictCol(String column) {
        Col c = col(column);
        if (c.kind != Kind.DICT_UTF8) {
            throw new MathException("column " + column + " is " + c.field.type() + ", not dict_utf8");
        }
        return c;
    }

    private Col col(String name) {
        Col c = byName.get(name);
        if (c == null) {
            throw new MathException("the Arrow file " + path + " has no column " + name + " (columns: " + byName.keySet() + ")");
        }
        return c;
    }

    private Batch batch(int b) {
        if (pieces == null) {
            throw new MathException("the Arrow file " + path + " is closed");
        }
        if (b < 0 || b >= batches.size()) {
            throw new MathException("the Arrow file " + path + " has " + batches.size() + " batches, not " + (b + 1));
        }
        return batches.get(b);
    }

    private ByteBuffer slice(Batch b, int bufferIndex) {
        if (pieces == null) {
            throw new MathException("the Arrow file " + path + " is closed");
        }
        long from = b.place.body + b.bufOffset[bufferIndex];
        long length = b.bufLength[bufferIndex];
        ByteBuffer p = pieces[b.place.piece].duplicate().order(ByteOrder.LITTLE_ENDIAN);
        p.limit((int) (from + length));
        p.position((int) from);
        return p.slice().asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
    }

    /** Drops the references to the map (the system unmaps when the last slice is collected). Accessors fail after this. */
    @Override
    public void close() {
        pieces = null;
    }
}
