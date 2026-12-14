/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
/**
 * Parallel chunk execution with deterministic results: a bounded {@code ChunkPool} the caller creates and closes (no global or hidden threads), a
 * {@code CancelToken}, and reductions over a {@code Span} whose bits do not depend on the thread count. Depends on {@code core} and {@code memory}.
 */
package com.ash.drishtiplatform.math.parallel;
