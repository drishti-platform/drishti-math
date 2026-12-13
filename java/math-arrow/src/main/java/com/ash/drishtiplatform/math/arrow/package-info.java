/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
/**
 * Arrow float64 columns as zero-copy views: a Float8Vector is read as a library vector, a column of several record batches as one span, and a
 * library vector is written back to a Float8Vector; the host keeps ownership of the Arrow memory.
 */
package com.ash.drishtiplatform.math.arrow;
