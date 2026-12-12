/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

/** A numerical failure stated in words: a matrix that is not positive definite, a singular matrix, an argument outside the domain. */
public class MathException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    /** @param message what failed, in words */
    public MathException(String message) {
        super(message);
    }
}
