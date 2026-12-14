/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.examples;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.spi.DrishtiMath;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;

/**
 * A page cannot drift from the code. In a guide or tutorial, the line {@code <!-- include: Class#region -->} must be followed by a fenced
 * block that holds exactly the lines between {@code // region name} and {@code // endregion} of the example class (common indent removed);
 * the line {@code <!-- output: Class -->} must be followed by a fenced block that holds exactly what {@code Class.run()} prints.
 */
class DocsExamplesTest {
    private static final Pattern INCLUDE = Pattern.compile("<!-- include: (\\w+)#(\\w+) -->");
    private static final Pattern OUTPUT = Pattern.compile("<!-- output: (\\w+) -->");

    private static Path root() {
        String p = System.getProperty("math.repo.root");
        return (p == null || p.contains("${") ? Paths.get("").toAbsolutePath().getParent().getParent() : Paths.get(p)).toAbsolutePath().normalize();
    }

    @Test
    void tutorialOneProducesTheFiguresItShows() {
        String out = ViewsAndCholesky.run();
        assertTrue(out.contains("sum: heap 11.0, direct 11.0"), out);
        assertTrue(out.contains("L = [2.0, 0.0, 0.0, 6.0, 1.0, 0.0, -8.0, 5.0, 3.0]"), out);
        assertTrue(out.contains("x = [1.000000, 2.000000, 3.000000]"), out);
        assertTrue(out.contains("log det A = 3.583519"), out);
        assertTrue(out.contains("A * B = [58.0, 64.0, 139.0, 154.0]"), out);
        assertTrue(out.contains("health: UP"), out);
    }

    @Test
    void tutorialTwoStaysSmallAndProducesTheFiguresItShows() throws Exception {
        String out = LargerThanTheHeap.run(Paths.get(System.getProperty("java.io.tmpdir")));
        assertTrue(out.contains("store: 5090000 values in 5 chunks, 40 MB on disk"), out);
        assertTrue(out.contains("same bits as Reduce.dot on a heap row: true"), out);
        assertTrue(out.contains("small: spilled false; large: spilled true"), out);
        assertTrue(out.contains("spill files left: 0, health: UP"), out);
        assertTrue(out.contains("column: 3003 values in 3 chunks"), out);
    }

    @Test
    void tutorialThreeProducesTheFiguresItShows() {
        String out = RepairAndFactor.run();
        assertTrue(out.contains("Cholesky refuses it: the matrix is not positive definite"), out);
        assertTrue(out.contains("r(0,1) = 0.5000, r(0,2) = -0.5000"), out);
        assertTrue(out.contains("a 4 x 4 covariance of rank 2"), out);
        assertTrue(out.contains("intercept 1.0900, slope 1.9400, residual norm 0.2864"), out);
        assertTrue(out.contains("solution [1.0, 2.0, 3.0, 4.0, 5.0]"), out);
        assertTrue(out.contains("all real parts 1.0 = true"), out);
    }

    @Test
    void tutorialFourProducesTheFiguresItShows() {
        String out = QuantilesAndSketches.run();
        assertTrue(out.contains("5% quantile under R1: -46.0000"), out);
        assertTrue(out.contains("5% quantile under R7: -45.0500"), out);
        assertTrue(out.contains("median -0.5, 1% and 99% under R7: -49.01 and 48.01"), out);
        assertTrue(out.contains("same bits as one vector: true"), out);
        assertTrue(out.contains("corr(0,1) = 0.9977"), out);
        assertTrue(out.contains("kept 547 of 30000 values"), out);
        assertTrue(out.contains("most frequent: 1.0 x 2500, then 2.0 x 2500"), out);
    }

    @Test
    void tutorialFiveProducesTheFiguresItShows() {
        String out = DistributionsAndDraws.run();
        assertTrue(out.contains("Gamma(1/2) = 1.772453850906 (sqrt(pi) = 1.772453850906)"), out);
        assertTrue(out.contains("99% and 99.9% normal quantiles: 2.326348 and 3.090232"), out);
        assertTrue(out.contains("99.9% quantile: normal 3.0902, Student t(4) 7.1732, ratio 2.321"), out);
        assertTrue(out.contains("exceptions in 250 days at a 99% VaR: mean 2.50, P(5 or more) = 0.1078, 95% limit 5"), out);
        assertTrue(out.contains("stream 0 and 1 differ: true; stream 0 repeats: true"), out);
        assertTrue(out.contains("Sobol 1.0019"), out);
        assertTrue(out.contains("sample correlation 0.302 (target 0.300)"), out);
        assertTrue(out.contains("8 exceptions in 250 days at 99%: LR 7.734, p 0.0054, rejected at 5%: true"), out);
    }

    @Test
    void tutorialSixProducesTheFiguresItShows() {
        String out = TallRegression.run();
        assertTrue(out.contains("60000 rows, intercept 2.8997 (se 0.0408), slopes 0.0210, -1.4995, 0.7972"), out);
        assertTrue(out.contains("two halves merged give the same slope to 1e-12: true"), out);
        assertTrue(out.contains("true intercept 1, slope 2: OLS 3.041, 1.884; Huber 1.077, 2.005"), out);
        assertTrue(out.contains("explained: 0.968 0.031 0.001 0.001; two components carry 0.9988"), out);
        assertTrue(out.contains("same first variance from the covariance summary: true"), out);
        assertTrue(out.contains("converged true"), out);
    }

    @Test
    void tutorialSevenProducesTheFiguresItShows() {
        String out = VarByHand.run();
        assertTrue(out.contains("90%: tail of 2.0 scenarios, VaR 9.0, ES 9.50"), out);
        assertTrue(out.contains("87.5%: tail of 2.5 scenarios, VaR kth-worst 8.0, interpolated 8.5, ES worst-k 9.0000, fractional 9.2000"), out);
        assertTrue(out.contains("509 scenarios: tail 5.09, 99% VaR 160507 (kth-worst 153487), 99% ES 183585"), out);
        assertTrue(out.contains("component VaR 102690 62670 5601 -19920 9466, sum 160507"), out);
        assertTrue(out.contains("component ES  97409 62750 28063 -23711 19074, sum 183585"), out);
        assertTrue(out.contains("the hedge (position 3) changes the VaR by -16161"), out);
        assertTrue(out.contains("age-weighted (decay 0.99) VaR 209637, ES 211510"), out);
        assertTrue(out.contains("normal VaR 151930, ES 174198; Student t(5) VaR 170337, ES 225692"), out);
        assertTrue(out.contains("11 exceptions in 250 days (expected 2.5): zone RED, Kupiec LR 15.891 (p 0.0001)"), out);
        assertTrue(out.contains("aggregate 185.041, benefit 22.9%, shares 82.144 66.580 36.316"), out);
    }

    @Test
    void tutorialEightProducesTheFiguresItShows() {
        String out = CurvesAndDraws.run();
        assertTrue(out.contains("MONOTONE_CUBIC at 3.0: 2.7097, at 7.5: 3.3058, slope at 3.0: 0.2776, area 1 to 10: 27.0392"), out);
        assertTrue(out.contains("beyond the last node (40): flat 3.5000, along the last segment 3.5500"), out);
        assertTrue(out.contains("a jump from 0 to 10: spline range -1.283 to 11.283, monotone range 0.000 to 10.000"), out);
        assertTrue(out.contains("at (1.5, 93): bilinear 0.22729, bicubic 0.22746, formula 0.22733"), out);
        assertTrue(out.contains("Levenberg-Marquardt: height 2.500, rate 1.323, floor 0.507"), out);
        assertTrue(out.contains("the curve crosses 3.0 at 4.302175"), out);
        assertTrue(out.contains("weights 0.2222 0.2222 0.5556, return 0.0500, variance 0.008370"), out);
        assertTrue(out.contains("linear program: OPTIMAL at (3.0, 1.0), objective -11.0"), out);
        assertTrue(out.contains("mean-reverting level after 1 year: 0.0278 (closed form 0.0278)"), out);
        assertTrue(out.contains("99% VaR of the history 2316; over 200 resamples mean 2422, standard error 253"), out);
    }

    @Test
    void tutorialNineProducesTheFiguresItShows() {
        String out = FramesToMaths.run();
        assertTrue(out.contains("24 rows, columns [desk, day, exposure, rate, loss]"), out);
        assertTrue(out.contains("the exposure column is the vector we gave it: true"), out);
        assertTrue(out.contains("rates | 8 | 1.1927 | 222.5298 | 3.8228"), out);
        assertTrue(out.contains("fx | 6 | 1.1665 | 164.2361 | 4.3145"), out);
        assertTrue(out.contains("read back and run, it gives the same frame: true"), out);
        assertTrue(out.contains("rates | 24.2500 | 30.6012 | 24.1965 | 34.3381"), out);
        assertTrue(out.contains("4 | 20.7836 | 26.0000 | false"), out);
        assertTrue(out.contains("3 | 26.3492 | 79.0477"), out);
        assertTrue(out.contains("22 rows: loss = 5.027 + 2.000 exposure -40.956 rate (truth 5, 2, -40), R squared 0.99995"), out);
        assertTrue(out.contains("are the same bits: true"), out);
    }

    @Test
    void tutorialTenProducesTheFiguresItShows() {
        String out = ArrowInAndOut.run();
        assertTrue(out.contains("length 1000, element 5 958.275203, sum 946.145640"), out);
        assertTrue(out.contains("the view reads 12345.0 (it is the same memory)"), out);
        assertTrue(out.contains("refused: the column gappy has 2 nulls"), out);
        assertTrue(out.contains("mean of the 4 values that are present: 6.0000"), out);
        assertTrue(out.contains("1000 values in 4 chunks: mean 0.946146, sd 703.950581"), out);
        assertTrue(out.contains("same bits as the one-column summary: true"), out);
        assertTrue(out.contains("after the lease closed: the storage of the four batches of pnl was released"), out);
        assertTrue(out.contains("1000 values, 8192 bytes allocated for it"), out);
    }

    @Test
    void tutorialElevenProducesTheFiguresItShows() {
        String out = SpectraAndLowRank.run();
        assertTrue(out.contains("singular values 43.3937 26.0771 0.3865 0.3345 0.2950 0.1949"), out);
        assertTrue(out.contains("energy in the first two: 0.99985; numerical rank 6, rank above 0.5: 2"), out);
        assertTrue(out.contains("rank-2 rebuild error 0.621452, square root of the dropped energy 0.621452"), out);
        assertTrue(out.contains("the minimum-norm solution of the duplicated-column fit is 1.0000 1.0000"), out);
        assertTrue(out.contains("dominant period 30.0 days"), out);
        assertTrue(out.contains("strongest bin 17, period 30.1"), out);
        assertTrue(out.contains("4000 + 251 - 1 = 4250 values"), out);
        assertTrue(out.contains("3600 unknowns, 17760 stored entries"), out);
        assertTrue(out.contains("454 iterations plain, 195 with the Jacobi scaling"), out);
    }

    @Test
    void tutorialTwelveProducesTheFiguresItShows() {
        String out = RanksAndTests.run();
        assertTrue(out.contains("AVERAGE: [5.0, 1.0, 3.0, 3.0, 6.0, 3.0]"), out);
        assertTrue(out.contains("ORDINAL: [5.0, 1.0, 2.0, 3.0, 6.0, 4.0]"), out);
        assertTrue(out.contains("Pearson 0.2325, Spearman 1.0000"), out);
        assertTrue(out.contains("desk A: mean 0.530, t 1.837 on 59 degrees, p 0.0712, rejects zero at 5%: false"), out);
        assertTrue(out.contains("A against B (A larger): t 0.305, 91.8 degrees, p 0.3805"), out);
        assertTrue(out.contains("Jarque-Bera, normal sample: 5.65 (p 0.059)"), out);
        assertTrue(out.contains("exceptions by weekday: chi-squared 10.115 on 4 degrees, p 0.0385"), out);
        assertTrue(out.contains("independence LR 59.91"), out);
    }

    @Test
    void tutorialThirteenProducesTheFiguresItShows() {
        DrishtiMath.Mode before = DrishtiMath.mode();
        String out = NativeOrJava.run();
        assertTrue(out.contains("provider: java, native: false"), out);
        assertTrue(out.contains("Cholesky L: 2.0000 | 1.0000 2.0000 | 0.0000 0.5000 1.6583"), out);
        assertTrue(out.contains("eigenvalues 2.0000 3.2679 6.7321"), out);
        assertTrue(out.contains("refused in words: the matrix is not positive definite:"), out);
        assertTrue(out.contains("within 1e-12: true"), out);
        assertTrue(out.contains("mode auto: health UP, native libraries registered: 0"), out);
        assertEquals(before, DrishtiMath.mode(), "the example restores the mode it found");
    }

    @Test
    void tutorialFourteenProducesTheFiguresItShows() {
        String out = ParallelChunks.run();
        for (int threads : new int[] {1, 2, 8, 24}) {
            assertTrue(out.contains(String.format("%2d threads: same bits as the serial sum: true", threads)), out);
        }
        assertTrue(out.contains("stopped: the call was cancelled"), out);
    }

    @Test
    void theCookbookProducesTwentyLines() {
        String out = Cookbook.run();
        assertEquals(20, out.strip().split("\n").length, out);
        assertTrue(out.contains("01 plain loop 1000199999.9477, Reduce.sum 1000199999.9000, exact 1000199999.9000"), out);
        assertTrue(out.contains("02 three worst scenarios: 400 (-57046), 206 (-53810), 33 (-53656)"), out);
        assertTrue(out.contains("04 99% VaR 47172, 99% ES 50501"), out);
        assertTrue(out.contains("12 the value falls to 600 after 10.216512 years (closed form 10.216512), converged true"), out);
        assertTrue(out.contains("14 distinct ids (HyperLogLog, precision 14): 49976 of 50000"), out);
    }

    @Test
    void everyIncludedBlockAndOutputOfEveryPageMatchesTheCode() throws Exception {
        List<String> bad = new ArrayList<>();
        int checked = 0;
        try (Stream<Path> s = Files.walk(root().resolve("docs"))) {
            for (Path page : s.filter(p -> p.toString().endsWith(".md")).sorted().toList()) {
                List<String> lines = Files.readAllLines(page);
                for (int i = 0; i < lines.size(); i++) {
                    Matcher inc = INCLUDE.matcher(lines.get(i).trim());
                    Matcher outm = OUTPUT.matcher(lines.get(i).trim());
                    if (inc.matches()) {
                        checked++;
                        compare(bad, page, i, fenced(lines, i + 1), region(inc.group(1), inc.group(2)));
                    } else if (outm.matches()) {
                        checked++;
                        String expect = run(outm.group(1));
                        compare(bad, page, i, fenced(lines, i + 1), expect.stripTrailing());
                    }
                }
            }
        }
        assertTrue(checked >= 100, "the tutorial pages hold fewer examples than expected: " + checked);
        assertTrue(bad.isEmpty(), String.join("\n", bad));
    }

    private static void compare(List<String> bad, Path page, int line, String shown, String expected) {
        if (shown == null) {
            bad.add(page.getFileName() + ":" + (line + 1) + " has no fenced block after the marker");
        } else if (!shown.equals(expected)) {
            bad.add(page.getFileName() + ":" + (line + 1) + " differs from the code.\n--- page ---\n" + shown + "\n--- code ---\n" + expected);
        }
    }

    private static String run(String cls) throws Exception {
        if (cls.equals("NativeOrJava")) {
            return NativeOrJava.run();
        }
        if (cls.equals("ArrowInAndOut")) {
            return ArrowInAndOut.run();
        }
        if (cls.equals("SpectraAndLowRank")) {
            return SpectraAndLowRank.run();
        }
        if (cls.equals("RanksAndTests")) {
            return RanksAndTests.run();
        }
        if (cls.equals("ParallelChunks")) {
            return ParallelChunks.run();
        }
        if (cls.equals("Cookbook")) {
            return Cookbook.run();
        }
        if (cls.equals("ViewsAndCholesky")) {
            return ViewsAndCholesky.run();
        }
        if (cls.equals("RepairAndFactor")) {
            return RepairAndFactor.run();
        }
        if (cls.equals("DistributionsAndDraws")) {
            return DistributionsAndDraws.run();
        }
        if (cls.equals("CurvesAndDraws")) {
            return CurvesAndDraws.run();
        }
        if (cls.equals("FramesToMaths")) {
            return FramesToMaths.run();
        }
        if (cls.equals("VarByHand")) {
            return VarByHand.run();
        }
        if (cls.equals("TallRegression")) {
            return TallRegression.run();
        }
        if (cls.equals("QuantilesAndSketches")) {
            return QuantilesAndSketches.run();
        }
        if (cls.equals("LargerThanTheHeap")) {
            return LargerThanTheHeap.run(Paths.get(System.getProperty("java.io.tmpdir")));
        }
        throw new IllegalArgumentException("no example class " + cls);
    }

    /** The text of the fenced block that starts at or after line {@code from} (the next non-blank line must open a fence). */
    private static String fenced(List<String> lines, int from) {
        int i = from;
        while (i < lines.size() && lines.get(i).isBlank()) {
            i++;
        }
        if (i >= lines.size() || !lines.get(i).startsWith("```")) {
            return null;
        }
        StringBuilder sb = new StringBuilder();
        for (int j = i + 1; j < lines.size() && !lines.get(j).startsWith("```"); j++) {
            sb.append(lines.get(j)).append('\n');
        }
        return sb.toString().stripTrailing();
    }

    private static String region(String cls, String name) throws Exception {
        Path src = root().resolve("java/math-examples/src/main/java/com/ash/drishtiplatform/math/examples/" + cls + ".java");
        List<String> lines = Files.readAllLines(src);
        List<String> body = new ArrayList<>();
        boolean in = false;
        for (String l : lines) {
            String t = l.trim();
            if (t.equals("// region " + name)) {
                in = true;
            } else if (in && t.equals("// endregion")) {
                break;
            } else if (in) {
                body.add(l);
            }
        }
        assertFalse(body.isEmpty(), "no region " + name + " in " + cls);
        int indent = Integer.MAX_VALUE;
        for (String l : body) {
            if (!l.isBlank()) {
                indent = Math.min(indent, l.length() - l.stripLeading().length());
            }
        }
        StringBuilder sb = new StringBuilder();
        for (String l : body) {
            sb.append(l.isBlank() ? "" : l.substring(indent)).append('\n');
        }
        return sb.toString().stripTrailing();
    }
}
