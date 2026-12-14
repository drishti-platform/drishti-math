/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.memory;

import com.ash.drishtiplatform.math.core.MathException;
import java.util.ArrayList;
import java.util.List;

/**
 * The right to read storage that somebody else owns, for a limited time. The host (or a {@link MappedFile}, or a {@link Workspace}) opens a
 * lease for the storage behind a {@link Span}; every access through the span checks that the lease is still open and throws a
 * {@link MathException} in words when it is not, instead of reading memory that was released. Closing a lease runs its close actions (in
 * reverse order of registration) once; closing twice is harmless.
 *
 * <p>drishti-math has no Drishti dependency: the engine API's own lease is adapted to this type by the consumer, with one close action that
 * closes the engine lease.
 */
public final class Lease implements AutoCloseable {
    private final String what;
    private final List<Runnable> actions = new ArrayList<>();
    private final java.util.function.BooleanSupplier watch;
    private volatile boolean open = true;

    private Lease(String what, java.util.function.BooleanSupplier watch) {
        this.what = what;
        this.watch = watch;
    }

    /** A new open lease; {@code what} names the storage for error messages. */
    public static Lease open(String what) {
        return new Lease(what, null);
    }

    /**
     * A lease that also follows its owner: it is open while it is not closed and {@code stillOpen} answers true. The owner's own lease (the
     * engine API's lease is polled at every access, it does not call back) is read through the supplier at every check; no engine type is named here.
     */
    public static Lease watching(String what, java.util.function.BooleanSupplier stillOpen) {
        if (stillOpen == null) {
            throw new IllegalArgumentException("a watching lease needs the supplier that tells whether its owner's lease is still open");
        }
        return new Lease(what, stillOpen);
    }

    /** What the lease covers, for messages. */
    public String what() {
        return what;
    }

    /** True until {@link #close()}. */
    public boolean isOpen() {
        return open && (watch == null || watch.getAsBoolean());
    }

    /** Throws a {@link MathException} when the lease is closed. */
    public void requireOpen() {
        if (!open) {
            throw new MathException("the storage of " + what + " was released (its lease is closed); a view must not be used after the call that received it");
        }
        if (watch != null && !watch.getAsBoolean()) {
            throw new MathException("the storage of " + what + " was released by its owner (the host closed its lease); ask again");
        }
    }

    /** Registers an action to run when the lease closes (for example unmapping or returning a slab); runs at once when already closed. */
    public synchronized Lease onClose(Runnable action) {
        if (open) {
            actions.add(action);
        } else {
            action.run();
        }
        return this;
    }

    /** Closes the lease and runs the close actions, newest first. The first failure is rethrown after all actions ran. */
    @Override
    public void close() {
        List<Runnable> run;
        synchronized (this) {
            if (!open) {
                return;
            }
            open = false;
            run = new ArrayList<>(actions);
            actions.clear();
        }
        RuntimeException first = null;
        for (int i = run.size() - 1; i >= 0; i--) {
            try {
                run.get(i).run();
            } catch (RuntimeException e) {
                if (first == null) {
                    first = e;
                } else {
                    first.addSuppressed(e);
                }
            }
        }
        if (first != null) {
            throw first;
        }
    }
}
