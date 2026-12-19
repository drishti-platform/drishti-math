/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.memory;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Vec;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * A file of float64 values mapped into memory as a {@link Span} of chunks of at most {@code chunkDoubles} values (default 2^27, 1 GiB), so
 * a file of any length is one sequence. Values are stored in the byte order given (Arrow and Parquet are little-endian). The operating
 * system pages the data in and out: heap use is independent of the file size, which is how a 1M x 509 P&amp;L store is read without ever
 * being materialised.
 *
 * <p>The file is read-only ({@link #openReadOnly}) or created and writable ({@link #create}). {@link #close()} closes the lease, so any later
 * access through the span throws; the operating system unmaps the memory when the garbage collector releases the buffers (a mapped buffer has no
 * explicit unmap).
 */
public final class MappedFile implements AutoCloseable {
    /** The default chunk length in values: 2^27 values, 1 GiB. */
    public static final int DEFAULT_CHUNK_DOUBLES = 1 << 27;

    private final Path path;
    private final Lease lease;
    private final MappedByteBuffer[] maps;
    private final Span span;
    private final MutableSpan writable;
    private final FileChannel channel;
    private final long length;

    private MappedFile(Path path, FileChannel channel, long length, ByteOrder order, int chunk, boolean write) throws IOException {
        this.path = path;
        this.channel = channel;
        this.length = length;
        this.lease = Lease.open("the mapped file " + path);
        int chunks = (int) ((length + chunk - 1) / chunk);
        this.maps = new MappedByteBuffer[chunks];
        Vec[] ro = new Vec[chunks];
        MutableVec[] rw = new MutableVec[chunks];
        for (int i = 0; i < chunks; i++) {
            long from = (long) i * chunk;
            long n = Math.min(chunk, length - from);
            maps[i] = channel.map(write ? FileChannel.MapMode.READ_WRITE : FileChannel.MapMode.READ_ONLY, from * 8, n * 8);
            maps[i].order(order);
            if (write) {
                rw[i] = MutableVec.of(maps[i].asDoubleBuffer());
                ro[i] = rw[i].asVec();
            } else {
                ro[i] = Vec.of(maps[i].asDoubleBuffer());
            }
        }
        this.span = Span.of(lease, ro);
        this.writable = write ? new MutableSpan(lease, rw) : null;
        lease.onClose(() -> {
            try {
                channel.close();
            } catch (IOException e) {
                throw new MathException("could not close " + path + ": " + e.getMessage());
            }
        });
    }

    /** Maps an existing file read-only, with the default chunk length. */
    public static MappedFile openReadOnly(Path file, ByteOrder order) {
        return openReadOnly(file, order, DEFAULT_CHUNK_DOUBLES);
    }

    /** Maps an existing file read-only; its size must be a multiple of 8 bytes. */
    public static MappedFile openReadOnly(Path file, ByteOrder order, int chunkDoubles) {
        requireChunk(chunkDoubles);
        try {
            FileChannel ch = FileChannel.open(file, java.nio.file.StandardOpenOption.READ);
            try {
                long bytes = ch.size();
                if (bytes % 8 != 0) {
                    throw new MathException("the file " + file + " holds " + bytes + " bytes, not a whole number of float64 values (8 bytes each)");
                }
                return new MappedFile(file, ch, bytes / 8, order, chunkDoubles, false);
            } catch (IOException | RuntimeException e) {
                ch.close();
                throw e;
            }
        } catch (IOException e) {
            throw new MathException("could not map " + file + ": " + e.getMessage());
        }
    }

    /** Creates a new file of {@code doubles} zero values and maps it writable, with the default chunk length. The file must not exist. */
    public static MappedFile create(Path file, long doubles, ByteOrder order) {
        return create(file, doubles, order, DEFAULT_CHUNK_DOUBLES);
    }

    /** Creates a new file of {@code doubles} zero values and maps it writable. The file must not exist. */
    public static MappedFile create(Path file, long doubles, ByteOrder order, int chunkDoubles) {
        requireChunk(chunkDoubles);
        if (doubles < 0) {
            throw new IllegalArgumentException("length must not be negative: " + doubles);
        }
        if (Files.exists(file)) {
            throw new MathException("the file " + file + " exists already; a mapped file is never overwritten");
        }
        try {
            RandomAccessFile raf = new RandomAccessFile(file.toFile(), "rw");
            try {
                raf.setLength(doubles * 8);
                return new MappedFile(file, raf.getChannel(), doubles, order, chunkDoubles, true);
            } catch (IOException | RuntimeException e) {
                raf.close();
                throw e;
            }
        } catch (IOException e) {
            throw new MathException("could not create " + file + ": " + e.getMessage());
        }
    }

    private static void requireChunk(int chunkDoubles) {
        if (chunkDoubles < 1 || chunkDoubles > (Integer.MAX_VALUE - 8) / 8) {
            throw new IllegalArgumentException("chunkDoubles must be between 1 and " + (Integer.MAX_VALUE - 8) / 8 + ": " + chunkDoubles);
        }
    }

    /** The file. */
    public Path path() {
        return path;
    }

    /** Number of values. */
    public long length() {
        return length;
    }

    /** The lease: closing it (or the file) makes every later access throw. */
    public Lease lease() {
        return lease;
    }

    /** The values as a read-only span. */
    public Span span() {
        return span;
    }

    /** The values as a writable span; only for a file made by {@link #create}. */
    public MutableSpan mutableSpan() {
        if (writable == null) {
            throw new MathException("the file " + path + " was opened read-only");
        }
        return writable;
    }

    /** Forces the written values to the file. */
    public void flush() {
        lease.requireOpen();
        for (MappedByteBuffer m : maps) {
            m.force();
        }
    }

    /** Closes the channel only (the mappings stay valid); used before a spill file is deleted. */
    void closeChannel() {
        try {
            channel.close();
        } catch (IOException e) {
            throw new MathException("could not close " + path + ": " + e.getMessage());
        }
    }

    @Override
    public void close() {
        lease.close();
    }
}
