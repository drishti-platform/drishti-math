/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;

/**
 * The one shape of a streaming statistic: values go in chunk by chunk, two accumulators that saw different data merge into one that is the
 * accumulator of the union, and {@link #result()} reads the answer without disturbing the state. The chunk lengths do not change the result
 * (the accumulators cut their input into fixed blocks of 128 from the first value), and heap use is independent of the number of values.
 *
 * @param <A> the accumulator type itself, so that {@code merge} takes the same kind
 * @param <R> the type of the result
 */
public interface Accumulator<A extends Accumulator<A, R>, R> {
    /** Adds the values of a chunk. */
    void add(Vec chunk);

    /** Adds every value of a span, in order, chunk border or not. */
    void add(Span values);

    /** Merges {@code other}, which keeps its own state, into this accumulator. */
    void merge(A other);

    /** The result for the values added so far. */
    R result();
}
