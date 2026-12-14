/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
/**
 * Route R1 of the frame engines: the plan (canonical JSON) and the sources (one Arrow IPC file each) go to a Polars worker through the
 * {@link com.ash.drishtiplatform.math.frame.polars.FrameWorker} SPI, which the host implements; the worker answers one Arrow IPC file with one
 * record batch, mapped back into a {@link com.ash.drishtiplatform.math.frame.Frame}. Zero copy: a float64 column of the answer is a
 * {@link com.ash.drishtiplatform.math.core.Vec} view over the map, and a source that already came from a file is handed over by that file.
 * Copied: int64, bool and text columns of an answer, the validity of a float64 column with nulls, and every heap source (written once).
 * This module knows no engine API and no Drishti product.
 */
package com.ash.drishtiplatform.math.frame.polars;
