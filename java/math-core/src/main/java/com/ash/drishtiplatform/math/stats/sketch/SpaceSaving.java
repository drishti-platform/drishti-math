/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.stats.sketch;

import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.memory.Span;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Frequent items by the Space-Saving algorithm (Metwally, Agrawal, El Abbadi 2005): {@code capacity} counters; an item already counted
 * increments its counter, a new item takes the counter with the smallest count and adds one (that count becomes its possible over-count).
 * Every item with a true frequency above {@code n / capacity} is certainly among the counters, and each reported count exceeds the true count
 * by at most its {@code maxError} (never more than {@code n / capacity}). The counters live in arrays with a min-heap and an open-addressing
 * table of longs: no object per update. Two sketches merge by adding counts (an item absent from a full sketch gets that sketch's smallest
 * count as count and error) and keeping the largest {@code capacity} (Agarwal et al., 2012).
 */
public final class SpaceSaving {
    private final int cap;
    private final long[] key;
    private final long[] count;
    private final long[] err;
    private final int[] heap; // heap[position] = slot, ordered by count
    private final int[] where; // where[slot] = position in heap
    private final int[] table; // open addressing: slot + 1, 0 empty
    private final int mask;
    private int size;
    private long n;

    /** A sketch with {@code capacity} counters, at least 1. */
    public SpaceSaving(int capacity) {
        if (capacity < 1) {
            throw new IllegalArgumentException("capacity must be positive: " + capacity);
        }
        cap = capacity;
        key = new long[cap];
        count = new long[cap];
        err = new long[cap];
        heap = new int[cap];
        where = new int[cap];
        int t = Integer.highestOneBit(Math.max(4, cap * 4 - 1)) << 1;
        table = new int[t];
        mask = t - 1;
    }

    private static int home(long k, int mask) {
        long h = k * 0x9E3779B97F4A7C15L;
        return (int) (h >>> 32) & mask;
    }

    private int find(long k) {
        int i = home(k, mask);
        while (table[i] != 0) {
            if (key[table[i] - 1] == k) {
                return table[i] - 1;
            }
            i = (i + 1) & mask;
        }
        return -1;
    }

    private void tableInsert(long k, int slot) {
        int i = home(k, mask);
        while (table[i] != 0) {
            i = (i + 1) & mask;
        }
        table[i] = slot + 1;
    }

    private void tableRemove(long k) {
        int i = home(k, mask);
        while (key[table[i] - 1] != k) {
            i = (i + 1) & mask;
        }
        table[i] = 0;
        int j = (i + 1) & mask;
        while (table[j] != 0) { // re-insert the cluster that follows
            int s = table[j] - 1;
            table[j] = 0;
            tableInsert(key[s], s);
            j = (j + 1) & mask;
        }
    }

    private void swap(int a, int b) {
        int sa = heap[a];
        int sb = heap[b];
        heap[a] = sb;
        heap[b] = sa;
        where[sb] = a;
        where[sa] = b;
    }

    private void siftDown(int pos) {
        while (true) {
            int l = 2 * pos + 1;
            int r = l + 1;
            int s = pos;
            if (l < size && count[heap[l]] < count[heap[s]]) {
                s = l;
            }
            if (r < size && count[heap[r]] < count[heap[s]]) {
                s = r;
            }
            if (s == pos) {
                return;
            }
            swap(pos, s);
            pos = s;
        }
    }

    private void siftUp(int pos) {
        while (pos > 0) {
            int parent = (pos - 1) / 2;
            if (count[heap[pos]] < count[heap[parent]]) {
                swap(pos, parent);
                pos = parent;
            } else {
                return;
            }
        }
    }

    /** Counts one occurrence of an item given by its 64-bit pattern. */
    public void add(long item) {
        n++;
        int s = find(item);
        if (s >= 0) {
            count[s]++;
            siftDown(where[s]);
        } else if (size < cap) {
            s = size;
            key[s] = item;
            count[s] = 1;
            err[s] = 0;
            heap[size] = s;
            where[s] = size;
            size++;
            tableInsert(item, s);
            siftUp(size - 1);
        } else {
            s = heap[0];
            tableRemove(key[s]);
            key[s] = item;
            err[s] = count[s];
            count[s]++;
            tableInsert(item, s);
            siftDown(0);
        }
    }

    /** Counts one occurrence of a double (by its canonical bit pattern; {@code -0.0} is {@code 0.0}). */
    public void add(double x) {
        add(x == 0.0 ? 0L : x != x ? 0x7ff8000000000000L : Double.doubleToLongBits(x));
    }

    /** Counts every value of a chunk. */
    public void add(Vec chunk) {
        for (int i = 0; i < chunk.length(); i++) {
            add(chunk.get(i));
        }
    }

    /** Counts every value of a span. */
    public void add(Span values) {
        double[] blk = new double[1024];
        long len = values.length();
        for (long i = 0; i < len; i += blk.length) {
            int m = (int) Math.min(blk.length, len - i);
            values.read(i, blk, 0, m);
            for (int j = 0; j < m; j++) {
                add(blk[j]);
            }
        }
    }

    /** Number of occurrences seen. */
    public long total() {
        return n;
    }

    /** The counters, largest count first (ties by smaller item pattern). */
    public List<HeavyHitter> top() {
        List<HeavyHitter> out = new ArrayList<>();
        for (int s = 0; s < size; s++) {
            out.add(new HeavyHitter(key[s], count[s], err[s]));
        }
        out.sort((a, b) -> a.count() != b.count() ? Long.compare(b.count(), a.count()) : Long.compare(a.item(), b.item()));
        return out;
    }

    /** Merges a sketch (any capacity); {@code other} is not changed. The result keeps this sketch's capacity. */
    public void merge(SpaceSaving other) {
        long minA = size == cap ? count[heap[0]] : 0;
        long minB = other.size == other.cap ? other.count[other.heap[0]] : 0;
        List<long[]> all = new ArrayList<>(); // item, count, error
        for (int s = 0; s < size; s++) {
            int o = other.find(key[s]);
            all.add(new long[] {key[s], count[s] + (o >= 0 ? other.count[o] : minB), err[s] + (o >= 0 ? other.err[o] : minB)});
        }
        for (int s = 0; s < other.size; s++) {
            if (find(other.key[s]) < 0) {
                all.add(new long[] {other.key[s], other.count[s] + minA, other.err[s] + minA});
            }
        }
        all.sort((a, b) -> a[1] != b[1] ? Long.compare(b[1], a[1]) : Long.compare(a[0], b[0]));
        long total = n + other.n;
        Arrays.fill(table, 0);
        size = 0;
        for (int i = 0; i < Math.min(cap, all.size()); i++) {
            long[] e = all.get(i);
            key[size] = e[0];
            count[size] = e[1];
            err[size] = e[2];
            heap[size] = size;
            where[size] = size;
            tableInsert(e[0], size);
            size++;
        }
        for (int pos = size / 2 - 1; pos >= 0; pos--) {
            siftDown(pos);
        }
        n = total;
    }
}
