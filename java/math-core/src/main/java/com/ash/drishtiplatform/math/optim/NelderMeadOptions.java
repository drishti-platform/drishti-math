/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.optim;

/**
 * Options of {@link Optimise#nelderMead}. The simplex starts with each variable moved by {@code step} (an absolute amount: scale the
 * variables so that one step suits all of them). A run stops when the spread of the vertex values is at most
 * {@code fTolerance (1 + |f|)} and no vertex is farther than {@code xTolerance} from the best in any coordinate. A run that improved
 * the value is followed by another from the best point with {@code restartStep}, until a restart gains nothing or {@code maxRuns} runs
 * were made; restarts cure the premature collapse of the simplex.
 *
 * @param step the first simplex's step
 * @param restartStep the step of the restarts
 * @param fTolerance relative spread of the vertex values
 * @param xTolerance largest coordinate distance of a vertex from the best
 * @param maxIterations the iteration limit of one run
 * @param maxRuns the most runs, the first included
 */
public record NelderMeadOptions(double step, double restartStep, double fTolerance, double xTolerance, int maxIterations, int maxRuns) {
    /** Step 0.1, restart step 0.02, tolerances 1e-12 and 1e-8, 5000 iterations a run, 4 runs. */
    public static NelderMeadOptions defaults() {
        return new NelderMeadOptions(0.1, 0.02, 1e-12, 1e-8, 5000, 4);
    }
}
