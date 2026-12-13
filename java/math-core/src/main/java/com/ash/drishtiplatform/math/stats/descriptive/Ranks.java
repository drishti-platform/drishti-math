/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.descriptive;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Sorting;
import com.ash.drishtiplatform.math.core.Vec;

/** Ranks of values (1 for the smallest) with a named rule for ties, and the rank correlation of Spearman. */
public final class Ranks {
    private Ranks() {
    }

    /** The rank of each value, 1 for the smallest, ties by the rule. NaN is refused in words. */
    @MathFunction(family = "Ranks", since = "0.1.0", complexity = "O(n log n) time, O(n) memory", accuracy = "exact (ranks are exact; the average of tied ranks is a multiple of 0.5)")
    public static double[] rank(Vec x, TieRule ties) {
        int n = x.length();
        double[] v = x.toArray();
        for (double d : v) {
            if (d != d) {
                throw new MathException("the values contain NaN: ranks of data with a hole are refused");
            }
        }
        int[] order = Sorting.argsort(x);
        double[] r = new double[n];
        int i = 0;
        while (i < n) {
            int j = i;
            while (j + 1 < n && v[order[j + 1]] == v[order[i]]) {
                j++;
            }
            for (int k = i; k <= j; k++) {
                r[order[k]] = switch (ties) {
                    case AVERAGE -> (i + j) / 2.0 + 1;
                    case MIN -> i + 1;
                    case MAX -> j + 1;
                    case ORDINAL -> k + 1;
                };
            }
            i = j + 1;
        }
        return r;
    }

    /** Spearman's rank correlation: the Pearson correlation of the average ranks. NaN when either variable is constant. */
    @MathFunction(family = "Ranks", since = "0.1.0", complexity = "O(n log n) time, O(n) memory",
            accuracy = "as correlation of the ranks; compared with Apache Commons Math 3.6.1 SpearmansCorrelation to 1e-12")
    public static double spearman(Vec x, Vec y) {
        if (x.length() != y.length()) {
            throw new IllegalArgumentException("the vectors differ in length: " + x.length() + " and " + y.length());
        }
        return Covariance.correlation(Vec.of(rank(x, TieRule.AVERAGE)), Vec.of(rank(y, TieRule.AVERAGE)));
    }
}
