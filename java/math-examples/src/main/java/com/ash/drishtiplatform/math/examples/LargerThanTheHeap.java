/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.arrow.ArrowViews;
import com.ash.drishtiplatform.math.core.MutableVec;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Lease;
import com.ash.drishtiplatform.math.memory.MappedFile;
import com.ash.drishtiplatform.math.memory.Span;
import com.ash.drishtiplatform.math.memory.SpanReduce;
import com.ash.drishtiplatform.math.memory.Workspace;
import java.io.IOException;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.stream.Stream;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.Float8Vector;

/**
 * Tutorial 2: data larger than the heap. The code between the {@code region} markers is the code shown in
 * {@code docs/tutorials/02-larger-than-the-heap.md}; {@code DocsExamplesTest} checks that the page shows exactly these lines and exactly
 * the output {@link #run(Path)} prints.
 */
public final class LargerThanTheHeap {
    private LargerThanTheHeap() {
    }

    /** Runs the tutorial in a fresh folder under {@code parent}, removes the folder, and returns what it prints. */
    public static String run(Path parent) throws IOException {
        Files.createDirectories(parent);
        Path dir = Files.createTempDirectory(parent, "tutorial2-");
        try {
            return run(dir, new StringWriter()).toString().replace("\r\n", "\n");
        } finally {
            try (Stream<Path> s = Files.walk(dir)) {
                for (Path p : s.sorted(Comparator.reverseOrder()).toList()) {
                    Files.deleteIfExists(p);
                }
            }
        }
    }

    private static StringWriter run(Path dir, StringWriter page) throws IOException {
        PrintWriter out = new PrintWriter(page);

        // region store
        int positions = 10_000;
        int scenarios = 509;
        Path storeFile = dir.resolve("pnl_store.bin");
        long values = (long) positions * scenarios;
        try (MappedFile store = MappedFile.create(storeFile, values, ByteOrder.LITTLE_ENDIAN, 1 << 20)) {
            double[] row = new double[scenarios];
            for (int i = 0; i < positions; i++) {
                for (int j = 0; j < scenarios; j++) {
                    row[j] = ((i * 31 + j * 17) % 801 - 400) * 0.25;
                }
                store.mutableSpan().write((long) i * scenarios, row, 0, scenarios);
            }
            store.flush();
            out.printf("store: %d values in %d chunks, %d MB on disk%n", store.length(), store.span().chunkCount(), Files.size(storeFile) / 1_000_000);
        }
        // endregion

        // region read
        try (MappedFile store = MappedFile.openReadOnly(storeFile, ByteOrder.LITTLE_ENDIAN, 1 << 20)) {
            Span all = store.span();
            out.printf("smallest %.2f, largest %.2f, sum %.2f%n", SpanReduce.min(all), SpanReduce.max(all), SpanReduce.sum(all));
            double[] weights = new double[scenarios];
            for (int j = 0; j < scenarios; j++) {
                weights[j] = (j % 4) * 0.5;
            }
            double[] y = new double[positions];
            SpanReduce.gemvRows(all, positions, scenarios, Vec.of(weights), MutableVec.of(y));
            out.printf("weighted row 0: %.2f, row 9999: %.2f%n", y[0], y[positions - 1]);
            double[] row0 = all.toArray(0, scenarios);
            out.println("same bits as Reduce.dot on a heap row: " + (Reduce.dot(Vec.of(row0), Vec.of(weights)) == y[0]));
        }
        // endregion

        // region workspace
        Workspace.Options limits = Workspace.Options.withSpill(1 << 20, dir.resolve("scratch"), 64L << 20);
        try (Workspace ws = new Workspace(limits)) {
            try (Workspace.Scratch small = ws.allocate(100_000); Workspace.Scratch large = ws.allocate(262_144)) {
                out.printf("small: spilled %b; large: spilled %b%n", small.spilled(), large.spilled());
                large.span().set(262_143, 42.0);
                out.println("health while spilled: " + ws.health().state());
            }
            try (Stream<Path> left = Files.list(dir.resolve("scratch"))) {
                out.println("spill files left: " + left.count() + ", health: " + ws.health().state());
            }
        }
        // endregion

        // region arrow
        try (RootAllocator arrow = new RootAllocator(16L << 20)) {
            List<Float8Vector> batches = new ArrayList<>();
            try {
                for (int b = 0; b < 3; b++) {
                    double[] v = new double[1000 + b];
                    for (int i = 0; i < v.length; i++) {
                        v[i] = (i % 10) * 0.5 + b;
                    }
                    batches.add(ArrowViews.toArrow(Vec.of(v), "pnl", arrow));
                }
                Span column = ArrowViews.span(Lease.open("three record batches"), batches);
                out.printf("column: %d values in %d chunks, sum %.1f%n", column.length(), column.chunkCount(), SpanReduce.sum(column));
            } finally {
                batches.forEach(Float8Vector::close);
            }
        }
        // endregion

        out.flush();
        return page;
    }
}
