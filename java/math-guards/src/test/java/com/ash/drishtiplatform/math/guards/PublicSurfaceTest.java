/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.guards;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathFunction;
import com.ash.drishtiplatform.math.core.Reduce;
import com.ash.drishtiplatform.math.core.Sorting;
import com.ash.drishtiplatform.math.linalg.Blas;
import com.ash.drishtiplatform.math.memory.SpanReduce;
import com.ash.drishtiplatform.math.parallel.ParallelReduce;
import com.ash.drishtiplatform.math.simd.Elementwise;
import com.ash.drishtiplatform.math.linalg.Decompose;
import com.ash.drishtiplatform.math.fft.Fft;
import com.ash.drishtiplatform.math.linalg.sparse.Sparse;
import com.ash.drishtiplatform.math.linalg.QuadraticForms;
import com.ash.drishtiplatform.math.optim.Optimise;
import com.ash.drishtiplatform.math.interp.Interpolate;
import com.ash.drishtiplatform.math.quadrature.Quadrature;
import com.ash.drishtiplatform.math.random.Philox4x32;
import com.ash.drishtiplatform.math.sim.Simulate;
import com.ash.drishtiplatform.math.stats.descriptive.Covariance;
import com.ash.drishtiplatform.math.stats.series.Garch;
import com.ash.drishtiplatform.math.stats.multivariate.Pca;
import com.ash.drishtiplatform.math.stats.regression.Regression;
import com.ash.drishtiplatform.math.stats.robust.Robust;
import com.ash.drishtiplatform.math.stats.series.Series;
import com.ash.drishtiplatform.math.stats.distribution.Distributions;
import com.ash.drishtiplatform.math.stats.distribution.Draws;
import com.ash.drishtiplatform.math.stats.test.HypothesisTests;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.descriptive.Quantiles;
import com.ash.drishtiplatform.math.stats.descriptive.Ranks;
import com.ash.drishtiplatform.math.stats.sketch.Sketches;
import com.ash.drishtiplatform.math.special.Special;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import org.junit.jupiter.api.Test;

/** The public functions are documented and generic: one way per job, numbers and views in and out, no pricing vocabulary. */
class PublicSurfaceTest {
    private static final Class<?>[] FAMILIES = {Reduce.class, Sorting.class, Blas.class, Decompose.class, SpanReduce.class, ParallelReduce.class, Elementwise.class, Fft.class, Sparse.class,
        Moments.class, Quantiles.class, Covariance.class, Ranks.class, Sketches.class, Special.class, Distributions.class, HypothesisTests.class, Draws.class,
        Philox4x32.class, Regression.class, Pca.class, Robust.class, Series.class, Garch.class, QuadraticForms.class, Interpolate.class, Optimise.class, Simulate.class, Quadrature.class};

    /** Kernels of {@code Special} that are public only because {@code stats.distribution} uses them across the package split; not API. */
    private static final Set<String> SHARED_KERNELS = Set.of("stirlerr", "bd0", "dpoisRaw", "regularizedBetaUpper", "gammaPdf", "betaPdf", "solve");

    /** The boundary of the product (design section 1): words of the excluded list may not appear in a public name. */
    private static final String[] EXCLUDED = {"price", "pricer", "pricing", "payoff", "bachelier", "swaption", "greeks", "calendar", "daycount",
        "bootstrap", "instrument", "trade", "frtb", "simm", "pfe", "quantlib"};

    @Test
    void everyPublicFunctionIsDescribed() {
        List<String> bad = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        for (Class<?> c : FAMILIES) {
            for (Method m : c.getDeclaredMethods()) {
                if (!Modifier.isPublic(m.getModifiers()) || !Modifier.isStatic(m.getModifiers())
                        || (c == Special.class && SHARED_KERNELS.contains(m.getName()))) {
                    continue;
                }
                MathFunction f = m.getAnnotation(MathFunction.class);
                if (f == null) {
                    bad.add(c.getSimpleName() + "." + m.getName() + " has no @MathFunction");
                    continue;
                }
                if (!f.family().equals(c.getSimpleName()) || f.since().isBlank() || f.complexity().isBlank() || f.accuracy().isBlank()) {
                    bad.add(c.getSimpleName() + "." + m.getName() + " has an incomplete @MathFunction");
                }
                if (!seen.add(f.family() + "." + m.getName())) {
                    bad.add(f.family() + "." + m.getName() + " is declared twice: one function per job, variants are options");
                }
            }
        }
        assertTrue(bad.isEmpty(), bad.toString());
    }

    @Test
    void signaturesHoldOnlyNumbersViewsAndOurOwnTypes() {
        List<String> bad = new ArrayList<>();
        for (Class<?> c : FAMILIES) {
            for (Method m : c.getDeclaredMethods()) {
                if (!Modifier.isPublic(m.getModifiers()) || (c == Special.class && SHARED_KERNELS.contains(m.getName()))) {
                    continue;
                }
                List<Class<?>> types = new ArrayList<>(List.of(m.getParameterTypes()));
                types.add(m.getReturnType());
                for (Class<?> t : types) {
                    Class<?> b = t.isArray() ? t.getComponentType() : t;
                    if (!b.isPrimitive() && !b.getName().startsWith("com.ash.drishtiplatform.math.")) {
                        bad.add(c.getSimpleName() + "." + m.getName() + " uses " + t.getName());
                    }
                }
            }
        }
        assertTrue(bad.isEmpty(), bad.toString());
    }

    @Test
    void noExcludedWordInAPublicName() throws Exception {
        List<String> bad = new ArrayList<>();
        for (Path f : Sources.files(".java")) {
            String rel = Sources.root().relativize(f).toString().replace('\\', '/');
            if (!rel.contains("/src/main/")) {
                continue;
            }
            for (String line : Files.readAllLines(f)) {
                String t = line.trim();
                if (!t.startsWith("public ")) {
                    continue;
                }
                String decl = t.toLowerCase(Locale.ROOT);
                int paren = decl.indexOf('(');
                String head = paren > 0 ? decl.substring(0, paren) : decl;
                for (String w : EXCLUDED) {
                    if (head.contains(w)) {
                        bad.add(rel + ": " + t);
                    }
                }
            }
        }
        assertTrue(bad.isEmpty(), "excluded words in public names: " + bad);
    }

    /** Finance meaning is Drishti Quant's (drishti-risk, risk-quant): none of these words may be a token of a public name or of a package line. */
    private static final Set<String> FINANCE_TOKENS_EXACT = Set.of("Var", "VAR", "VaR", "ES", "Es");

    private static final Set<String> FINANCE_TOKENS_ANY_CASE = Set.of("shortfall", "backtest", "backtests", "quant", "risk", "exposure", "basel",
        "trafficlight", "pfe", "frtb", "simm", "saccr", "diversification");

    /**
     * Every public declaration head (the text before the parenthesis) and every package line of the main sources is split into tokens at
     * non-alphanumerics and at camelCase and ACRONYM boundaries ({@code componentEs} gives {@code component}, {@code Es}); a token of the
     * banned lists is a failure, and so is the substring {@code VaR} (as in {@code VaRRule}). Lower-case {@code var} stays allowed:
     * {@code frame.Expr.var} is the variance, as in Polars. This is a rule, not an exemption; Kupiec and Christoffersen stay (they are tests).
     */
    @Test
    void noFinanceTokenInAPublicNameOrPackage() throws Exception {
        List<String> bad = new ArrayList<>();
        for (Path f : Sources.files(".java")) {
            String rel = Sources.root().relativize(f).toString().replace('\\', '/');
            if (!rel.contains("/src/main/")) {
                continue;
            }
            for (String line : Files.readAllLines(f)) {
                String t = line.trim();
                String head;
                if (t.startsWith("package ")) {
                    head = t;
                } else if (t.startsWith("public ")) {
                    int paren = t.indexOf('(');
                    head = paren > 0 ? t.substring(0, paren) : t;
                } else {
                    continue;
                }
                if (head.contains("VaR")) {
                    bad.add(rel + ": " + t);
                    continue;
                }
                for (String raw : head.split("[^A-Za-z0-9]+")) {
                    for (String tok : raw.split("(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")) {
                        if (FINANCE_TOKENS_EXACT.contains(tok) || FINANCE_TOKENS_ANY_CASE.contains(tok.toLowerCase(Locale.ROOT))) {
                            bad.add(rel + ": " + t);
                        }
                    }
                }
            }
        }
        assertTrue(bad.isEmpty(), "finance tokens in public names: " + bad);
    }
}
