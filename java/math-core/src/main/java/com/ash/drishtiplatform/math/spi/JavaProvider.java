/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.spi;

import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Sorting;
import com.ash.drishtiplatform.math.core.Vec;

/**
 * The pure-Java provider, always present. Its health runs a small known-answer self-test of the kernels (a sum, a dot product, a sort):
 * DOWN with the failing check named if one is wrong.
 */
final class JavaProvider implements MathProvider {
    @Override
    public String name() {
        return "java";
    }

    @Override
    public MathHealth health() {
        try {
            double s = Reduce.sum(Vec.of(1.0, 2.0, 3.0, 4.0));
            if (s != 10.0) {
                return MathHealth.down("self-test: sum of 1..4 is " + s + ", expected 10");
            }
            double d = Reduce.dot(Vec.of(1.0, 2.0, 3.0), Vec.of(4.0, 5.0, 6.0));
            if (d != 32.0) {
                return MathHealth.down("self-test: dot product is " + d + ", expected 32");
            }
            double[] o = Sorting.sorted(Vec.of(3.0, Double.NaN, -1.0, 2.0));
            if (o[0] != -1.0 || o[1] != 2.0 || o[2] != 3.0 || !Double.isNaN(o[3])) {
                return MathHealth.down("self-test: sort order is wrong: " + java.util.Arrays.toString(o));
            }
            return MathHealth.up();
        } catch (RuntimeException e) {
            return MathHealth.down("self-test failed: " + e);
        }
    }
}
