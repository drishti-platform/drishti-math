/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Arrays;
import org.junit.jupiter.api.Test;

class SortingTest {
    @Test
    void sortedFollowsTheTotalOrder() {
        double[] s = Sorting.sorted(Vec.of(3, Double.NaN, -0.0, 0.0, Double.NEGATIVE_INFINITY, -2, Double.POSITIVE_INFINITY));
        assertEquals(Double.NEGATIVE_INFINITY, s[0]);
        assertEquals(-2.0, s[1]);
        assertEquals(Double.doubleToLongBits(-0.0), Double.doubleToLongBits(s[2]));
        assertEquals(Double.doubleToLongBits(0.0), Double.doubleToLongBits(s[3]));
        assertEquals(3.0, s[4]);
        assertEquals(Double.POSITIVE_INFINITY, s[5]);
        assertTrue(Double.isNaN(s[6]));
    }

    @Test
    void argsortIsStable() {
        assertArrayEquals(new int[] {1, 3, 2, 0, 4}, Sorting.argsort(Vec.of(5, 1, 2, 1, 5)));
        assertArrayEquals(new int[0], Sorting.argsort(Vec.of()));
    }

    @Test
    void argsortAndSortedAgreeOnRandomData() {
        double[] x = ReduceTest.random(3001, 5);
        for (int i = 0; i < x.length; i += 7) {
            x[i] = x[(i * 13) % x.length]; // many ties
        }
        int[] p = Sorting.argsort(Vec.of(x));
        double[] s = Sorting.sorted(Vec.of(x));
        double[] ref = x.clone();
        Arrays.sort(ref);
        assertArrayEquals(ref, s);
        for (int i = 0; i < p.length; i++) {
            assertEquals(s[i], x[p[i]]);
            if (i > 0 && x[p[i]] == x[p[i - 1]]) {
                assertTrue(p[i] > p[i - 1], "ties keep index order");
            }
        }
    }

    @Test
    void selectEqualsTheSortedElementIncludingAdversarialInputs() {
        double[][] cases = {ReduceTest.random(1001, 9), new double[500], new double[2000]};
        for (int i = 0; i < 500; i++) {
            cases[1][i] = i % 3; // few distinct values
        }
        for (int i = 0; i < 2000; i++) {
            cases[2][i] = i; // already sorted
        }
        for (double[] x : cases) {
            double[] s = x.clone();
            Arrays.sort(s);
            for (int k : new int[] {0, 1, x.length / 3, x.length / 2, x.length - 1}) {
                assertEquals(s[k], Sorting.select(Vec.of(x), k), "k=" + k);
            }
        }
        assertThrows(IllegalArgumentException.class, () -> Sorting.select(Vec.of(1, 2), 2));
    }

    @Test
    void topKBestFirstWithLowerIndexOnTies() {
        Vec x = Vec.of(5, 9, 1, 9, 7, 1);
        assertArrayEquals(new int[] {1, 3, 4}, Sorting.topK(x, 3, true));
        assertArrayEquals(new int[] {2, 5, 0}, Sorting.topK(x, 3, false));
        assertArrayEquals(new int[] {1, 3, 4, 0, 2, 5}, Sorting.topK(x, 10, true));
        assertArrayEquals(new int[0], Sorting.topK(x, 0, true));
        assertEquals(1, Sorting.topK(Vec.of(1, Double.NaN, 3), 1, true)[0], "NaN is the greatest value");
    }

    @Test
    void topKMatchesArgsortOnRandomData() {
        double[] x = ReduceTest.random(2000, 21);
        int[] p = Sorting.argsort(Vec.of(x));
        int[] smallest = Sorting.topK(Vec.of(x), 50, false);
        assertArrayEquals(Arrays.copyOf(p, 50), smallest);
    }
}
