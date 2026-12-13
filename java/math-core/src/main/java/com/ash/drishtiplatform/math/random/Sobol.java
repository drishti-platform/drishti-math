/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.random;

import com.ash.drishtiplatform.math.core.MathException;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;

/**
 * A Sobol low-discrepancy sequence in up to 1,023 dimensions, with the direction numbers of Joe and Kuo (the "new-joe-kuo-6.21201" set, a
 * data file of this library, see THIRD-PARTY-NOTICES.md). Points are produced in the Gray-code order of Antonov and Saleev: each point
 * is the previous one xor one direction number, so the cost is one xor per dimension; {@link #point} reaches any index directly. The
 * numbers have 32 bits, so a sequence holds 2^32 points. Each coordinate is reported as {@code (x + 1/2) 2^-32} in the open interval (0, 1),
 * so that the first point (all zeros in the textbook sequence) can go through an inverse distribution function; this shifts each
 * coordinate by half the smallest step and keeps the discrepancy of the sequence. An optional random digital shift (a random 32-bit mask
 * xored into each coordinate, drawn once from a {@link RandomStream}) makes the points a randomised quasi-Monte Carlo sample: each point is then
 * uniform on its own, and independent shifts give independent estimates whose spread measures the error.
 */
public final class Sobol {
    private static final int BITS = 32;
    private static final double SCALE = 0x1.0p-32;
    private static final int[][] DIRECTIONS = load();

    private final int dimension;
    private final long[] shift;
    private final long[] state;
    private long index; // number of points produced so far

    /** The first {@code dimension} coordinates of the textbook sequence. */
    public Sobol(int dimension) {
        this(dimension, null);
    }

    /** As above with a random digital shift drawn from {@code shiftSource} (null: no shift). */
    public Sobol(int dimension, RandomStream shiftSource) {
        if (dimension < 1 || dimension > maxDimension()) {
            throw new MathException("the Sobol dimension must lie between 1 and " + maxDimension() + ": " + dimension);
        }
        this.dimension = dimension;
        this.shift = new long[dimension];
        if (shiftSource != null) {
            for (int j = 0; j < dimension; j++) {
                shift[j] = shiftSource.nextLong() & 0xFFFFFFFFL;
            }
        }
        this.state = new long[dimension];
    }

    /** The largest dimension of the data file. */
    public static int maxDimension() {
        return DIRECTIONS.length;
    }

    /** The number of coordinates of a point. */
    public int dimension() {
        return dimension;
    }

    /** The number of points produced so far (the index of the next one). */
    public long index() {
        return index;
    }

    private void write(double[] out) {
        if (out.length < dimension) {
            throw new MathException("the output array holds " + out.length + " values, the point has " + dimension);
        }
        for (int j = 0; j < dimension; j++) {
            out[j] = ((state[j] ^ shift[j]) + 0.5) * SCALE;
        }
    }

    /** Writes the next point to the first {@code dimension} places of {@code out}. */
    public void next(double[] out) {
        if (index > 0) {
            if (index >= (1L << BITS)) {
                throw new MathException("a Sobol sequence of 32-bit numbers holds 2^32 points");
            }
            int c = Long.numberOfTrailingZeros(index);
            for (int j = 0; j < dimension; j++) {
                state[j] ^= DIRECTIONS[j][c] & 0xFFFFFFFFL;
            }
        }
        index++;
        write(out);
    }

    /** Moves so that the next point is the one with index {@code n} (0 is the first), in O(dimension times 32). */
    public void seek(long n) {
        if (n < 0 || n >= (1L << BITS)) {
            throw new MathException("the point index must lie in [0, 2^32): " + n);
        }
        // state holds the point of index n - 1, so that next() produces n; rebuild it from the Gray code of n - 1
        long prev = n == 0 ? 0 : n - 1;
        long g = prev ^ (prev >>> 1);
        for (int j = 0; j < dimension; j++) {
            long x = 0;
            for (int b = 0; b < BITS; b++) {
                if ((g & (1L << b)) != 0) {
                    x ^= DIRECTIONS[j][b] & 0xFFFFFFFFL;
                }
            }
            state[j] = x;
        }
        index = n;
    }

    private static int[][] load() {
        try (InputStream in = Sobol.class.getResourceAsStream("sobol-joe-kuo.txt")) {
            if (in == null) {
                throw new MathException("the Sobol direction numbers are missing from the library");
            }
            java.util.List<int[]> dims = new java.util.ArrayList<>();
            int[] vdc = new int[BITS]; // dimension 1 is the van der Corput sequence: every initial number is 1, v_j = 2^(32 - j)
            for (int i = 1; i <= BITS; i++) {
                vdc[i - 1] = 1 << (BITS - i);
            }
            dims.add(vdc);
            try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
                for (String line = r.readLine(); line != null; line = r.readLine()) {
                    if (line.isBlank() || line.startsWith("#")) {
                        continue;
                    }
                    String[] f = line.trim().split("\\s+");
                    int s = Integer.parseInt(f[1]);
                    int a = Integer.parseInt(f[2]);
                    int[] m = new int[s];
                    for (int i = 0; i < s; i++) {
                        m[i] = Integer.parseInt(f[3 + i]);
                    }
                    dims.add(directions(s, a, m));
                }
            }
            return dims.toArray(new int[0][]);
        } catch (IOException e) {
            throw new MathException("the Sobol direction numbers could not be read: " + e.getMessage());
        }
    }

    /** The 32 direction numbers v_j = m_j 2^(32 - j) of one dimension: the recurrence of Bratley and Fox on the initial numbers {@code m}. */
    private static int[] directions(int s, int a, int[] m0) {
        int[] m = new int[BITS + 1];
        for (int i = 1; i <= s; i++) {
            m[i] = m0[i - 1];
        }
        for (int i = s + 1; i <= BITS; i++) {
            int v = m[i - s] ^ (m[i - s] << s);
            for (int k = 1; k < s; k++) {
                if (((a >>> (s - 1 - k)) & 1) != 0) {
                    v ^= m[i - k] << k;
                }
            }
            m[i] = v;
        }
        int[] v = new int[BITS];
        for (int i = 1; i <= BITS; i++) {
            v[i - 1] = m[i] << (BITS - i);
        }
        return v;
    }
}
