/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.parallel;

/**
 * A cooperative cancel switch shared by the caller and the workers of one or more parallel calls. Workers look at it before every block of 128
 * terms, so a cancelled call returns within a few microseconds of work per thread. Cancelling is permanent; make a new token for the next call.
 */
public final class CancelToken {
    private static final CancelToken NONE = new CancelToken(false);

    private final boolean cancellable;
    private volatile boolean cancelled;

    private CancelToken(boolean cancellable) {
        this.cancellable = cancellable;
    }

    /** A new token that is not cancelled. */
    public static CancelToken create() {
        return new CancelToken(true);
    }

    /** The shared token that is never cancelled; {@link #cancel()} on it is an error. */
    public static CancelToken none() {
        return NONE;
    }

    /** Cancels: every call using this token ends with {@link CancelledException}. May be called from any thread, more than once. */
    public void cancel() {
        if (!cancellable) {
            throw new UnsupportedOperationException("CancelToken.none() cannot be cancelled; use CancelToken.create()");
        }
        cancelled = true;
    }

    /** Whether {@link #cancel()} was called. */
    public boolean isCancelled() {
        return cancelled;
    }

    /** Throws {@link CancelledException} when cancelled. */
    public void throwIfCancelled() {
        if (cancelled) {
            throw new CancelledException("the call was cancelled");
        }
    }
}
