/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame.polars;

import com.ash.drishtiplatform.math.spi.MathHealth;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Map;

/**
 * What the Polars engine needs from its host: a place that runs a plan over Arrow files. The host implements it (over its worker pool); this
 * module imports no host. A failure is a {@link com.ash.drishtiplatform.math.core.MathException} with the worker's words.
 */
public interface FrameWorker {
    /**
     * Runs the plan.
     *
     * @param planJson  the canonical plan JSON (format version 1)
     * @param sources   source name to its Arrow IPC file
     * @param streaming true to run in Polars' streaming engine (inputs that do not fit memory)
     * @param timeout   the longest the run may take
     * @return the answer: one Arrow IPC file with one record batch
     */
    Answer run(String planJson, Map<String, Path> sources, boolean streaming, Duration timeout);

    /** The worker's health. */
    MathHealth health();

    /**
     * The answer file and how to let it go.
     *
     * @param file    the Arrow IPC file (one record batch)
     * @param release deletes the answer's folder; called once, when the result frame is unreachable
     */
    record Answer(Path file, Runnable release) {
    }
}
