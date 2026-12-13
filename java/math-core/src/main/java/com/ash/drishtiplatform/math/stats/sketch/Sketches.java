/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.sketch;

import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.memory.Span;
import java.util.List;

/**
 * One-call forms of the sketches for a span of any length: an approximate quantile (KLL or t-digest), a distinct count (HyperLogLog) and
 * the frequent values (Space-Saving). Use the sketch classes ({@link KllSketch}, {@link TDigest}, {@link HyperLogLog}, {@link SpaceSaving})
 * directly to keep a sketch between calls or to merge sketches of partitions.
 */
public final class Sketches {
    private Sketches() {
    }

    /** The approximate quantile of probability {@code p} of the values of a span by a KLL sketch of parameter {@code k} (200: rank error about 0.8%). */
    @MathFunction(family = "Sketches", since = "0.1.0", complexity = "O(n log k) time, O(k) memory (about 3k values)",
            accuracy = "normalised rank error about 1.65 / k at 99% confidence; tested against the exact quantile")
    public static double kllQuantile(Span x, double p, int k) {
        KllSketch s = new KllSketch(k);
        s.update(x);
        return s.quantile(p);
    }

    /** The approximate quantile of probability {@code p} by a t-digest: best in the tails (relative rank error shrinks toward 0 and 1). */
    @MathFunction(family = "Sketches", since = "0.1.0", complexity = "O(n log compression) time, O(compression) memory",
            accuracy = "rank error below 1 / compression in the middle and far smaller in the tails; tested against the exact quantile")
    public static double digestQuantile(Span x, double p, double compression) {
        TDigest d = new TDigest(compression);
        d.update(x);
        return d.quantile(p);
    }

    /** The estimated number of distinct values of a span by HyperLogLog with {@code 2^precision} registers. */
    @MathFunction(family = "Sketches", since = "0.1.0", complexity = "O(n) time, O(2^precision) bytes",
            accuracy = "standard error 1.04 / sqrt(2^precision) (0.81% at precision 14); tested within 4 standard errors")
    public static double distinctCount(Span x, int precision) {
        HyperLogLog h = new HyperLogLog(precision);
        h.add(x);
        return h.estimate();
    }

    /** The values that occur most often in a span, found by Space-Saving with {@code capacity} counters, largest count first. */
    @MathFunction(family = "Sketches", since = "0.1.0", complexity = "O(n log capacity) time, O(capacity) memory",
            accuracy = "every value with frequency above n / capacity is reported; each count is an upper bound within maxError of the truth")
    public static HeavyHitter[] heavyHitters(Span x, int capacity) {
        SpaceSaving s = new SpaceSaving(capacity);
        s.add(x);
        List<HeavyHitter> t = s.top();
        return t.toArray(new HeavyHitter[0]);
    }
}
