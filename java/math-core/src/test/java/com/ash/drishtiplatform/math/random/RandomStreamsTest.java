/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.random;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.stats.distribution.Distribution;
import com.ash.drishtiplatform.math.stats.distribution.Distributions;
import com.ash.drishtiplatform.math.stats.test.HypothesisTests;
import com.ash.drishtiplatform.math.core.Vec;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;

/** Philox4x32-10, SplitMix64 and xoshiro256++ against known-answer vectors (the published Random123 vectors and an independent implementation), and their stream properties. */
class RandomStreamsTest {
    private static List<String> lines() throws Exception {
        List<String> l = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new InputStreamReader(RandomStreamsTest.class.getResourceAsStream("/tables/rng.jsonl"), StandardCharsets.UTF_8))) {
            for (String s = r.readLine(); s != null; s = r.readLine()) {
                l.add(s);
            }
        }
        return l;
    }

    private static long[] longs(String line, String key) {
        Matcher m = Pattern.compile("\"" + key + "\":\\[([^\\]]*)\\]").matcher(line);
        assertTrue(m.find(), key);
        String[] f = m.group(1).replace("\"", "").split(",");
        long[] v = new long[f.length];
        for (int i = 0; i < f.length; i++) {
            v[i] = Long.parseUnsignedLong(f[i].trim());
        }
        return v;
    }

    private static long number(String line, String key) {
        Matcher m = Pattern.compile("\"" + key + "\":(\\d+)").matcher(line);
        assertTrue(m.find(), key);
        return Long.parseLong(m.group(1));
    }

    @Test
    void philoxMatchesThePublishedKnownAnswers() throws Exception {
        int seen = 0;
        for (String line : lines()) {
            if (!line.contains("\"k\":\"philox\"")) {
                continue;
            }
            long[] c = longs(line, "ctr");
            long[] k = longs(line, "key");
            long[] want = longs(line, "out");
            int[] out = new int[4];
            Philox4x32.block(new int[] {(int) c[0], (int) c[1], (int) c[2], (int) c[3]}, new int[] {(int) k[0], (int) k[1]}, out);
            for (int i = 0; i < 4; i++) {
                assertEquals(want[i], out[i] & 0xFFFFFFFFL, line);
            }
            seen++;
        }
        assertEquals(4, seen);
        // the first of the Random123 vectors, written out
        int[] z = new int[4];
        Philox4x32.block(new int[4], new int[2], z);
        assertArrayEquals(new int[] {0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}, z);
    }

    @Test
    void splitMixAndXoshiroMatchTheIndependentImplementation() throws Exception {
        int seen = 0;
        for (String line : lines()) {
            if (line.contains("\"k\":\"splitmix\"")) {
                SplitMix64 s = new SplitMix64(number(line, "seed"));
                for (long want : longs(line, "out")) {
                    assertEquals(want, s.nextLong());
                }
                seen++;
            } else if (line.contains("\"k\":\"xoshiro\"")) {
                Xoshiro256PlusPlus x = new Xoshiro256PlusPlus(number(line, "seed"));
                for (long want : longs(line, "out")) {
                    assertEquals(want, x.nextLong());
                }
                Xoshiro256PlusPlus y = new Xoshiro256PlusPlus(number(line, "seed"));
                for (int i = 0; i < 8; i++) {
                    y.nextLong();
                }
                y.jump();
                for (long want : longs(line, "afterJump")) {
                    assertEquals(want, y.nextLong());
                }
                seen++;
            }
        }
        assertEquals(4, seen);
        assertEquals(41943041L, new Xoshiro256PlusPlus(1, 2, 3, 4).nextLong(), "rotl(1 + 4, 23) + 1 from the state 1, 2, 3, 4");
    }

    @Test
    void philoxStreamsAreAddressableAndDisjoint() {
        Philox4x32 a = new Philox4x32(7, 0);
        long[] first = new long[10];
        for (int i = 0; i < 10; i++) {
            first[i] = a.nextLong();
        }
        Philox4x32 b = new Philox4x32(7, 0);
        b.seek(6);
        assertEquals(first[6], b.nextLong());
        b.seek(7);
        assertEquals(first[7], b.nextLong(), "an odd position");
        assertEquals(first[8], b.nextLong());
        Philox4x32 other = a.stream(1);
        assertNotEquals(first[0], other.nextLong());
        assertEquals(first[0], a.stream(0).nextLong());
        assertNotEquals(new Philox4x32(8, 0).nextLong(), first[0]);
    }

    @Test
    void xoshiroJumpMakesDisjointStreams() {
        Xoshiro256PlusPlus g = new Xoshiro256PlusPlus(2026);
        Xoshiro256PlusPlus s1 = g.nextStream();
        Xoshiro256PlusPlus s2 = g.nextStream();
        assertNotEquals(s1.nextLong(), s2.nextLong());
        Xoshiro256PlusPlus h = new Xoshiro256PlusPlus(2026);
        assertEquals(h.nextLong(), new Xoshiro256PlusPlus(2026).nextLong());
        Xoshiro256PlusPlus l = new Xoshiro256PlusPlus(2026);
        l.longJump();
        assertNotEquals(new Xoshiro256PlusPlus(2026).nextLong(), l.nextLong());
        assertThrows(IllegalArgumentException.class, () -> new Xoshiro256PlusPlus(0, 0, 0, 0));
    }

    @Test
    void uniformAndGaussianNumbersPassAKolmogorovSmirnovTest() {
        for (RandomStream s : new RandomStream[] {new Philox4x32(1), new Xoshiro256PlusPlus(1), new SplitMix64(1)}) {
            double[] u = new double[2000];
            double[] g = new double[2000];
            for (int i = 0; i < u.length; i++) {
                u[i] = s.nextDouble();
                assertTrue(u[i] > 0 && u[i] < 1);
                g[i] = s.nextGaussian();
            }
            assertTrue(HypothesisTests.kolmogorovSmirnov(Vec.of(u), uniform()).pValue() > 0.001, s.getClass().getSimpleName());
            assertTrue(HypothesisTests.kolmogorovSmirnov(Vec.of(g), Distributions.normal(0, 1)).pValue() > 0.001, s.getClass().getSimpleName());
        }
    }

    private static Distribution uniform() {
        return Distributions.beta(1, 1);
    }
}
