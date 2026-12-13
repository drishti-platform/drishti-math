/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quant.backtest;

/** The traffic-light zone of a backtest: the cumulative probability of the observed number of exceptions under the model. */
public enum Zone {
    /** Cumulative probability below 95 percent. */
    GREEN,
    /** From 95 percent up to, not including, the red boundary. */
    YELLOW,
    /** Cumulative probability of 99.99 percent (rounded to the four digits of the published table) or more. */
    RED
}
