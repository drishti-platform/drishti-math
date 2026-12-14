/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame.polars;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.Column;
import com.ash.drishtiplatform.math.frame.Expr;
import com.ash.drishtiplatform.math.frame.Frame;
import com.ash.drishtiplatform.math.frame.FrameParity;
import com.ash.drishtiplatform.math.frame.JavaFrameEngine;
import com.ash.drishtiplatform.math.frame.LazyFrame;
import com.ash.drishtiplatform.math.frame.Plan;
import com.ash.drishtiplatform.math.spi.MathHealth;
import com.ash.drishtiplatform.math.stats.descriptive.QuantileRule;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The engine's plumbing, over a fake worker that runs the Java engine on the files it is given and writes its answer as an Arrow file. */
class PolarsFrameEngineTest {
    @TempDir
    Path dir;

    /** Records what it was asked and runs the plan with the Java engine over the Arrow files. */
    final class FakeWorker implements FrameWorker {
        final List<Map<String, Path>> calls = new ArrayList<>();
        final List<Boolean> streaming = new ArrayList<>();
        final AtomicInteger released = new AtomicInteger();
        RuntimeException failure;

        @Override
        public Answer run(String planJson, Map<String, Path> sources, boolean stream, Duration timeout) {
            if (failure != null) {
                throw failure;
            }
            calls.add(new LinkedHashMap<>(sources));
            streaming.add(stream);
            Map<String, Frame> in = new LinkedHashMap<>();
            sources.forEach((k, v) -> in.put(k, FrameArrow.open(v)));
            Frame out = JavaFrameEngine.INSTANCE.execute(Plan.fromJson(planJson), in);
            try {
                Path folder = Files.createTempDirectory(dir, "result-");
                Path file = folder.resolve("result.arrow");
                FrameArrow.write(out, file);
                return new Answer(file, () -> {
                    released.incrementAndGet();
                    try {
                        Files.deleteIfExists(file);
                        Files.deleteIfExists(folder);
                    } catch (IOException e) {
                        throw new IllegalStateException(e);
                    }
                });
            } catch (IOException e) {
                throw new IllegalStateException(e);
            }
        }

        @Override
        public MathHealth health() {
            return MathHealth.up();
        }
    }

    private PolarsFrameEngine engine(FakeWorker w, long streamingAbove) {
        return new PolarsFrameEngine(w, dir.resolve("inputs"), Duration.ofSeconds(30), streamingAbove);
    }

    private static Frame trades() {
        return Frame.of(Column.of("book", "a", "b", "a", "b"), Column.of("pnl", 1.0, 2.0, 3.0, 4.5));
    }

    private long filesUnder(Path p) throws IOException {
        if (!Files.exists(p)) {
            return 0;
        }
        try (Stream<Path> s = Files.walk(p)) {
            return s.filter(Files::isRegularFile).count();
        }
    }

    @Test
    void aHeapSourceIsWrittenOnceAndTheInputIsGoneAfterTheCall() throws Exception {
        FakeWorker w = new FakeWorker();
        LazyFrame lf = LazyFrame.scan("t", trades()).groupBy("book").agg(Expr.col("pnl").sum().alias("s"));
        Frame r = lf.collect(engine(w, Long.MAX_VALUE));
        assertEquals(2, r.rows());
        assertEquals(1, w.calls.size());
        assertEquals(1, w.calls.get(0).size());
        assertFalse(Files.exists(w.calls.get(0).get("t")), "the input file written for the call is deleted after it");
        assertEquals(0, filesUnder(dir.resolve("inputs")));
    }

    @Test
    void aSourceThatCameFromAFileIsPassedByItsFile() throws Exception {
        FakeWorker w = new FakeWorker();
        PolarsFrameEngine e = engine(w, Long.MAX_VALUE);
        Frame first = LazyFrame.scan("t", trades()).limit(3).collect(e);
        Path answer = w.calls.size() == 1 ? FrameFiles.fileOf(first).orElseThrow() : null;
        assertNotNull(answer);
        Frame second = LazyFrame.scan("u", first).limit(2).collect(e);
        assertEquals(2, second.rows());
        assertEquals(answer, w.calls.get(1).get("u"), "the first answer's file is the second call's input: no rewrite");
        assertEquals(0, filesUnder(dir.resolve("inputs")));
    }

    @Test
    void theResultFileIsLetGoWhenTheFrameIsUnreachable() throws Exception {
        FakeWorker w = new FakeWorker();
        Frame r = LazyFrame.scan("t", trades()).limit(1).collect(engine(w, Long.MAX_VALUE));
        Path file = FrameFiles.fileOf(r).orElseThrow();
        assertTrue(Files.exists(file));
        r = null;
        long end = System.nanoTime() + 5_000_000_000L;
        while (w.released.get() == 0 && System.nanoTime() < end) {
            System.gc();
            Thread.sleep(50);
        }
        assertEquals(1, w.released.get(), "the release ran after the result became unreachable");
        assertFalse(Files.exists(file));
    }

    @Test
    void streamingIsChosenExactlyWhenTheInputsPassTheLimit() throws Exception {
        FakeWorker w = new FakeWorker();
        LazyFrame lf = LazyFrame.scan("t", trades()).limit(1);
        lf.collect(engine(w, 1));
        FakeWorker probe = new FakeWorker();
        lf.collect(engine(probe, Long.MAX_VALUE));
        // the size of the file the call wrote: write the same frame to measure it
        Path measure = dir.resolve("measure.arrow");
        FrameArrow.write(trades(), measure);
        long size = Files.size(measure);
        FakeWorker at = new FakeWorker();
        lf.collect(engine(at, size));
        FakeWorker above = new FakeWorker();
        lf.collect(engine(above, size + 1));
        assertEquals(List.of(true), w.streaming);
        assertEquals(List.of(false), probe.streaming);
        assertEquals(List.of(true), at.streaming, "at the limit: streaming");
        assertEquals(List.of(false), above.streaming, "below the limit: not streaming");
    }

    @Test
    void onlyQuantileRule7IsSupported() {
        PolarsFrameEngine e = engine(new FakeWorker(), 1);
        LazyFrame r7 = LazyFrame.scan("t", trades()).groupBy("book").agg(Expr.col("pnl").quantile(0.9, QuantileRule.R7).alias("q"));
        LazyFrame r1 = LazyFrame.scan("t", trades()).groupBy("book").agg(Expr.col("pnl").quantile(0.9, QuantileRule.R1).alias("q"));
        assertEquals(List.of(), e.unsupported(r7.plan()));
        assertEquals(List.of("quantile rule R1 needs the Java frame engine"), e.unsupported(r1.plan()));
        assertThrows(MathException.class, () -> r1.collect(e), "collect refuses a plan the engine lists as unsupported");
        e.unsupportedOperations(List.of("mul"));
        LazyFrame mul = LazyFrame.scan("t", trades()).withColumns(Expr.col("pnl").mul(2.0).alias("x"));
        assertEquals(1, e.unsupported(mul.plan()).size());
        assertEquals(List.of(), e.unsupported(r7.plan()));
    }

    @Test
    void aWorkerFailureReachesTheCallerWithItsWords() {
        FakeWorker w = new FakeWorker();
        w.failure = new MathException("integer overflow in add");
        MathException e = assertThrows(MathException.class, () -> LazyFrame.scan("t", trades()).limit(1).collect(engine(w, 1)));
        assertEquals("integer overflow in add", e.getMessage());
    }

    @Test
    void theFixtureHasNoFailuresThroughThePlumbing() throws Exception {
        Path fixture = Path.of("..", "math-frame", "src", "test", "resources", "parity", "core.jsonl");
        try (InputStreamReader in = new InputStreamReader(Files.newInputStream(fixture), StandardCharsets.UTF_8)) {
            FrameParity.Report r = FrameParity.run(engine(new FakeWorker(), Long.MAX_VALUE), in);
            assertTrue(r.ok(), String.join("\n", r.failures()));
            long other = Files.readAllLines(fixture).stream().filter(l -> l.matches(".*\"rule\":\"R[^7]\".*")).count();
            assertEquals(other, r.skipped(), "the cases skipped are exactly those with a quantile rule other than R7");
            assertTrue(r.passed() >= 70 - other, "cases: " + r.passed());
        }
    }
}
