/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame.polars;

import com.ash.drishtiplatform.math.arrow.MappedArrowFile;
import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.Frame;
import com.ash.drishtiplatform.math.frame.FrameEngine;
import com.ash.drishtiplatform.math.frame.Plan;
import com.ash.drishtiplatform.math.spi.MathHealth;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * The frame engine over Polars (route R1). It writes each heap source once as an Arrow file (a source that came from a file is passed by
 * that file), has the {@link FrameWorker} run the canonical plan JSON, and maps the answer file back into a {@link Frame}. Polars has one
 * quantile rule the contract shares exactly, R7; a plan with another rule is listed by {@link #unsupported} and the caller runs it on the
 * Java engine.
 */
public final class PolarsFrameEngine implements FrameEngine {
    private static final Pattern RULE = Pattern.compile("\"rule\":\"(R[0-9])\"");

    private final FrameWorker worker;
    private final Path inputs;
    private final Duration timeout;
    private final long streamingAbove;
    private volatile Set<String> noInt128 = Set.of();

    /**
     * @param worker         runs plans over Arrow files
     * @param inputs         the folder where the engine writes the Arrow files of heap sources (a folder per call, removed after it)
     * @param timeout        the longest one run may take
     * @param streamingAbove inputs of this many bytes or more run in Polars' streaming engine
     */
    public PolarsFrameEngine(FrameWorker worker, Path inputs, Duration timeout, long streamingAbove) {
        this.worker = worker;
        this.inputs = inputs;
        this.timeout = timeout;
        this.streamingAbove = streamingAbove;
    }

    /** Operations the worker's start probe found it cannot run exactly (int64 arithmetic that must not wrap); plans using them are unsupported. */
    public void unsupportedOperations(Collection<String> ops) {
        this.noInt128 = Set.copyOf(ops);
    }

    @Override
    public String name() {
        return "polars";
    }

    @Override
    public MathHealth health() {
        return worker.health();
    }

    @Override
    public List<String> unsupported(Plan plan) {
        String json = plan.toJson();
        Set<String> out = new LinkedHashSet<>();
        Matcher m = RULE.matcher(json);
        while (m.find()) {
            if (!m.group(1).equals("R7")) {
                out.add("quantile rule " + m.group(1) + " needs the Java frame engine");
            }
        }
        for (String op : noInt128) {
            if (json.contains("\"op\":\"" + op + "\"")) {
                out.add("'" + op + "' needs the Java frame engine (Polars cannot check int64 overflow for it on this machine)");
            }
        }
        return new ArrayList<>(out);
    }

    @Override
    public Frame execute(Plan plan, Map<String, Frame> sources) {
        plan.check(sources);
        Path dir = inputs.resolve(UUID.randomUUID().toString());
        Map<String, Path> files = new LinkedHashMap<>();
        boolean wrote = false;
        try {
            long bytes = 0;
            int n = 0;
            for (String s : plan.sources()) {
                Frame f = sources.get(s);
                Path file = FrameFiles.fileOf(f).orElse(null);
                if (file == null) {
                    file = dir.resolve((n++) + ".arrow");
                    FrameArrow.write(f, file);
                    wrote = true;
                }
                files.put(s, file);
                bytes += Files.size(file);
            }
            FrameWorker.Answer a = worker.run(plan.toJson(), files, bytes >= streamingAbove, timeout);
            Frame result;
            try {
                result = FrameArrow.read(MappedArrowFile.open(a.file()));
            } catch (RuntimeException e) {
                a.release().run();
                throw e;
            }
            return FrameFiles.adopt(result, a.file(), a.release());
        } catch (IOException e) {
            throw new MathException("could not hand the frames to the Polars worker: " + e.getMessage());
        } finally {
            if (wrote) {
                deleteTree(dir);
            }
        }
    }

    private static void deleteTree(Path dir) {
        try (Stream<Path> s = Files.walk(dir)) {
            s.sorted(java.util.Comparator.reverseOrder()).forEach(p -> p.toFile().delete());
        } catch (IOException e) {
            // the folder is under the host's inputs root, which the host sweeps at start
        }
    }
}
