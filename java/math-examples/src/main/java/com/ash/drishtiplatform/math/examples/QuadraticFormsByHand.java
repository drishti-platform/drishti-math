/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import com.ash.drishtiplatform.math.core.Mat;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.linalg.BucketedRoot;
import com.ash.drishtiplatform.math.linalg.QuadraticForms;
import java.io.PrintWriter;
import java.io.StringWriter;

/**
 * Tutorial 7: the root of a quadratic form {@code sqrt(w' R w)}, its Euler shares and its two-level (bucketed) form, by hand and by the
 * library. The code between the {@code region} markers is the code shown in {@code docs/tutorials/07-quadratic-forms.md};
 * {@code DocsExamplesTest} checks the page against it and against {@link #run()}.
 */
public final class QuadraticFormsByHand {
    private QuadraticFormsByHand() {
    }

    /** Runs the tutorial and returns what it prints. */
    public static String run() {
        StringWriter page = new StringWriter();
        PrintWriter out = new PrintWriter(page);

        // region root
        Vec parts = Vec.of(100, 80, 60);
        Mat rho = Mat.ofRows(new double[] {1, 0.5, 0.2}, new double[] {0.5, 1, 0.4}, new double[] {0.2, 0.4, 1});
        double root = QuadraticForms.root(parts, rho);
        double byHand = Math.sqrt(100 * 100 + 80 * 80 + 60 * 60 + 2 * (0.5 * 100 * 80 + 0.2 * 100 * 60 + 0.4 * 80 * 60));
        out.printf("root %.3f (by hand %.3f), the parts add to 240, the reduction is %.1f%%%n", root, byHand, 100 * QuadraticForms.rootReduction(parts, root));
        // endregion

        // region shares
        double[] share = QuadraticForms.eulerShares(parts, rho);
        out.printf("shares %.3f %.3f %.3f, their sum %.3f%n", share[0], share[1], share[2], share[0] + share[1] + share[2]);
        // endregion

        // region buckets
        Vec[] groups = {Vec.of(100, 80), Vec.of(60)};
        Mat[] within = {Mat.ofRows(new double[] {1, 0.5}, new double[] {0.5, 1}), Mat.ofRows(new double[] {1})};
        Mat across = Mat.ofRows(new double[] {1, 0.3}, new double[] {0.3, 1});
        BucketedRoot b = QuadraticForms.bucketedRoot(groups, within, across, true);
        out.printf("two levels: total %.3f from group roots %.3f and %.3f%n", b.total(), b.bucket()[0], b.bucket()[1]);
        // endregion
        out.flush();
        return page.toString();
    }
}
