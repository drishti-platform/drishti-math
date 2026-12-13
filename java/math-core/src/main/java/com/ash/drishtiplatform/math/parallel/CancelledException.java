/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.parallel;

import com.ash.drishtiplatform.math.core.MathException;

/** A parallel call stopped because its {@link CancelToken} was cancelled or the calling thread was interrupted. No partial result is returned. */
public final class CancelledException extends MathException {
    private static final long serialVersionUID = 1L;

    /** @param message why, in words */
    public CancelledException(String message) {
        super(message);
    }
}
