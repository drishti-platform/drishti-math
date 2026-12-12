/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathHealth;
import java.util.List;
import java.util.Map;

/** A frame engine: runs a plan over named input frames. The Java engine is always present; every engine passes the parity fixture. */
public interface FrameEngine {
    /** The engine's name for health and logs. */
    String name();

    /** Runs the plan over the sources (by name) and returns the result frame. */
    Frame execute(Plan plan, Map<String, Frame> sources);

    /** What this engine cannot run in the plan, in words; empty when it can run all of it. */
    List<String> unsupported(Plan plan);

    /** The engine's health. */
    MathHealth health();
}
