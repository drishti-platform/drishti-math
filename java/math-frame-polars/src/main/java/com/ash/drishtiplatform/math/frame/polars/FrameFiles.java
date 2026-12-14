/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame.polars;

import com.ash.drishtiplatform.math.frame.Frame;
import java.lang.ref.Cleaner;
import java.nio.file.Path;
import java.util.Collections;
import java.util.Map;
import java.util.Optional;
import java.util.WeakHashMap;

/**
 * Which frames came from a file: such a frame is handed to the worker by that file (no rewrite), and its file is let go when the frame is
 * unreachable. The registry holds frames weakly; the one {@link Cleaner} is immutable.
 */
final class FrameFiles {
    private static final Cleaner CLEANER = Cleaner.create();
    private static final Map<Frame, Path> FILES = Collections.synchronizedMap(new WeakHashMap<>());

    private FrameFiles() {
    }

    /** Remembers that {@code f} is the file {@code file} and runs {@code release} once {@code f} is unreachable; answers {@code f}. */
    static Frame adopt(Frame f, Path file, Runnable release) {
        FILES.put(f, file);
        CLEANER.register(f, release);
        return f;
    }

    /** The file {@code f} came from, if it came from one. */
    static Optional<Path> fileOf(Frame f) {
        return Optional.ofNullable(FILES.get(f));
    }
}
