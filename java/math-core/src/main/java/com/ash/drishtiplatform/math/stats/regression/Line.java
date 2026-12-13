/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.regression;

/**
 * A straight line {@code y = intercept + slope x}.
 *
 * @param intercept the value at x = 0
 * @param slope the increase of y per unit of x
 */
public record Line(double intercept, double slope) {
}
