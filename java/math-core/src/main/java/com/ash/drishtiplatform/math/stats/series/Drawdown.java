/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.series;

/**
 * PREVIEW: The drawdown of a series (see {@link Series#drawdown}).
 *
 * @param drawdown    the drawdown at each observation: 0 at a new high, else negative
 * @param maxDrawdown the most negative drawdown, 0 when there is none
 * @param peak        the index of the high before the maximum drawdown, -1 when there is none
 * @param trough      the index of the maximum drawdown, -1 when there is none
 */
public record Drawdown(double[] drawdown, double maxDrawdown, int peak, int trough) {
}
