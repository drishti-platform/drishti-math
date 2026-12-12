/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import java.util.Arrays;

/**
 * Sort, argsort, k-th element and top-k under one order, the IEEE total order: {@code -infinity < ... < -0.0 < +0.0 < ... < +infinity < NaN}
 * (every NaN is one value, greatest). Ties are broken by the lower index, so every function is deterministic and stable.
 *
 * <p>Memory: each function works on a copy of the keys (one {@code long} per element, 8 bytes), so a call needs O(n) heap beyond the
 * view; the chunked, bounded-heap forms (histogram select over a mapped file) come with the memory slice.
 */
public final class Sorting {
    private static final long CANONICAL_NAN = 0x7ff8000000000000L;

    private Sorting() {
    }

    /** The key of a value: signed-long order of keys equals the total order of values. */
    static long key(double v) {
        long b = Double.isNaN(v) ? CANONICAL_NAN : Double.doubleToRawLongBits(v);
        return b ^ ((b >> 63) & Long.MAX_VALUE);
    }

    static double value(long k) {
        return Double.longBitsToDouble(k ^ ((k >> 63) & Long.MAX_VALUE));
    }

    private static long[] keys(Vec x) {
        int n = x.length;
        long[] k = new long[n];
        double[] block = new double[Math.min(n, 1024)];
        for (int i = 0; i < n; i += block.length) {
            int m = Math.min(block.length, n - i);
            x.read(i, block, 0, m);
            for (int j = 0; j < m; j++) {
                k[i + j] = key(block[j]);
            }
        }
        return k;
    }

    /** The elements in ascending order, as a new array. */
    @MathFunction(family = "Sorting", since = "0.1.0", complexity = "O(n log n) time, O(n) memory", accuracy = "exact")
    public static double[] sorted(Vec x) {
        long[] k = keys(x);
        Arrays.sort(k);
        double[] r = new double[k.length];
        for (int i = 0; i < r.length; i++) {
            r[i] = value(k[i]);
        }
        return r;
    }

    /** The positions that sort the elements ascending (stable: equal elements keep their order). */
    @MathFunction(family = "Sorting", since = "0.1.0", complexity = "O(n log n) time, O(n) memory", accuracy = "exact")
    public static int[] argsort(Vec x) {
        long[] k = keys(x);
        int n = k.length;
        int[] idx = new int[n];
        int[] tmp = new int[n];
        for (int i = 0; i < n; i++) {
            idx[i] = i;
        }
        for (int width = 1; width < n; width <<= 1) {
            for (int lo = 0; lo < n; lo += 2 * width) {
                int mid = Math.min(lo + width, n);
                int hi = Math.min(lo + 2 * width, n);
                int a = lo;
                int b = mid;
                int o = lo;
                while (a < mid && b < hi) {
                    tmp[o++] = k[idx[b]] < k[idx[a]] ? idx[b++] : idx[a++];
                }
                while (a < mid) {
                    tmp[o++] = idx[a++];
                }
                while (b < hi) {
                    tmp[o++] = idx[b++];
                }
            }
            int[] t = idx;
            idx = tmp;
            tmp = t;
        }
        return idx;
    }

    /** The element that would be at position {@code k} (0-based) if the elements were sorted ascending. */
    @MathFunction(family = "Sorting", since = "0.1.0", complexity = "O(n) expected time, O(n log n) worst case (introselect), O(n) memory",
            accuracy = "exact")
    public static double select(Vec x, int k) {
        long[] a = keys(x);
        int n = a.length;
        if (k < 0 || k >= n) {
            throw new IllegalArgumentException("k = " + k + " is outside 0.." + (n - 1));
        }
        int lo = 0;
        int hi = n - 1;
        int budget = 2 * (32 - Integer.numberOfLeadingZeros(n)) + 4;
        while (lo < hi) {
            if (budget-- == 0) {
                Arrays.sort(a, lo, hi + 1);
                break;
            }
            long pivot = medianOf3(a[lo], a[lo + (hi - lo) / 2], a[hi]);
            int i = lo;
            int j = hi;
            while (i <= j) {
                while (a[i] < pivot) {
                    i++;
                }
                while (a[j] > pivot) {
                    j--;
                }
                if (i <= j) {
                    long t = a[i];
                    a[i] = a[j];
                    a[j] = t;
                    i++;
                    j--;
                }
            }
            if (k <= j) {
                hi = j;
            } else if (k >= i) {
                lo = i;
            } else {
                break;
            }
        }
        return value(a[k]);
    }

    private static long medianOf3(long a, long b, long c) {
        if (a < b) {
            return b < c ? b : (a < c ? c : a);
        }
        return a < c ? a : (b < c ? c : b);
    }

    /**
     * The positions of the {@code k} largest (or smallest) elements, best first; on equal elements the lower index comes first. NaN is the
     * greatest value, so it leads the largest. Fewer than {@code k} positions are returned when the view is shorter.
     */
    @MathFunction(family = "Sorting", since = "0.1.0", complexity = "O(n log k) time, O(n + k) memory", accuracy = "exact")
    public static int[] topK(Vec x, int k, boolean largest) {
        if (k < 0) {
            throw new IllegalArgumentException("k must not be negative: " + k);
        }
        long[] key = keys(x);
        int n = key.length;
        int size = Math.min(k, n);
        int[] heap = new int[size];
        int used = 0;
        for (int i = 0; i < n && size > 0; i++) {
            if (used < size) {
                heap[used] = i;
                siftUp(heap, used++, key, largest);
            } else if (better(i, heap[0], key, largest)) {
                heap[0] = i;
                siftDown(heap, used, 0, key, largest);
            }
        }
        // the heap root is the worst kept element: pop it repeatedly to fill the result from the back
        int[] out = new int[used];
        for (int end = used - 1; end >= 0; end--) {
            out[end] = heap[0];
            heap[0] = heap[end];
            siftDown(heap, end, 0, key, largest);
        }
        return out;
    }

    /** True when element a is better than element b (strictly): a larger key (smaller when not largest), or an equal key and a lower index. */
    private static boolean better(int a, int b, long[] key, boolean largest) {
        if (key[a] != key[b]) {
            return largest ? key[a] > key[b] : key[a] < key[b];
        }
        return a < b;
    }

    private static void siftUp(int[] h, int i, long[] key, boolean largest) {
        while (i > 0) {
            int p = (i - 1) / 2;
            if (better(h[p], h[i], key, largest)) { // the parent is better than the child: the worst must be at the root
                int t = h[p];
                h[p] = h[i];
                h[i] = t;
                i = p;
            } else {
                break;
            }
        }
    }

    private static void siftDown(int[] h, int n, int i, long[] key, boolean largest) {
        while (true) {
            int l = 2 * i + 1;
            int r = l + 1;
            int w = i;
            if (l < n && better(h[w], h[l], key, largest)) {
                w = l;
            }
            if (r < n && better(h[w], h[r], key, largest)) {
                w = r;
            }
            if (w == i) {
                return;
            }
            int t = h[w];
            h[w] = h[i];
            h[i] = t;
            i = w;
        }
    }
}
