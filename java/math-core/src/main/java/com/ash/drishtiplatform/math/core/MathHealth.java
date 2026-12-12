/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import java.time.Instant;
import java.util.List;

/**
 * The health of the library or of one provider, in the shape of the Drishti engine API's {@code Health}: a state, reasons in words and the
 * time of the check. drishti-math has no Drishti dependency; the adapter to the engine API's type lives in the consumer.
 *
 * @param state     UP, DEGRADED or DOWN
 * @param reasons   why, in words; empty when UP
 * @param checkedAt when the check ran
 */
public record MathHealth(State state, List<String> reasons, Instant checkedAt) {

    /** The three states. A native that fell back to Java is DEGRADED with the reason, never DOWN. */
    public enum State {
        /** Everything works as designed. */
        UP,
        /** Works, but not as designed (for example a native library is absent and the Java path serves). */
        DEGRADED,
        /** Does not work. */
        DOWN
    }

    /** Makes the record with an immutable copy of the reasons. */
    public MathHealth {
        reasons = List.copyOf(reasons);
    }

    /** UP, now. */
    public static MathHealth up() {
        return new MathHealth(State.UP, List.of(), Instant.now());
    }

    /** DEGRADED with a reason, now. */
    public static MathHealth degraded(String reason) {
        return new MathHealth(State.DEGRADED, List.of(reason), Instant.now());
    }

    /** DOWN with a reason, now. */
    public static MathHealth down(String reason) {
        return new MathHealth(State.DOWN, List.of(reason), Instant.now());
    }

    /** The worse of the given healths (DOWN over DEGRADED over UP) with all their reasons. */
    public static MathHealth worst(List<MathHealth> all) {
        State s = State.UP;
        java.util.ArrayList<String> why = new java.util.ArrayList<>();
        for (MathHealth h : all) {
            if (h.state.ordinal() > s.ordinal()) {
                s = h.state;
            }
            why.addAll(h.reasons);
        }
        return new MathHealth(s, why, Instant.now());
    }
}
