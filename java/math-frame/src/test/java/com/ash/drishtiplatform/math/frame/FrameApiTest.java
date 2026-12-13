/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.core.Vec;
import com.ash.drishtiplatform.math.frame.model.Aggregation;
import com.ash.drishtiplatform.math.frame.model.DataType;
import com.ash.drishtiplatform.math.frame.model.JoinKind;
import com.ash.drishtiplatform.math.frame.model.SortKey;
import com.ash.drishtiplatform.math.stats.descriptive.Moments;
import com.ash.drishtiplatform.math.stats.descriptive.QuantileRule;
import com.ash.drishtiplatform.math.stats.descriptive.Quantiles;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** The programmatic API: columns, frames, the lazy builder, plans as text, the optimiser, the schema, and the link to the maths families. */
class FrameApiTest {
    private static Frame sample() {
        return Frame.of(Column.of("k", "a", "b", "a", "b", "a"), Column.of("v", 1.0, 2.0, 3.0, 4.5, null), Column.of("n", 1, 2, 3, 4, 5));
    }

    @Test
    void columnsKeepTheirTypesAndNulls() {
        Column c = Column.of("x", 1, null, 3);
        assertEquals(DataType.INT64, c.type());
        assertEquals(1, c.nullCount());
        assertNull(c.get(1));
        assertEquals(3L, c.get(2));
        assertEquals(DataType.FLOAT64, Column.of("x", 1, 2.5).type());
        assertEquals(DataType.FLOAT64, Column.of("x", (Object) null).type());
        assertThrows(MathException.class, () -> Column.of("x", 1, "a"));
        assertThrows(MathException.class, () -> Column.of("", 1));
        assertTrue(Column.of("s", "a", null).isNull(1));
    }

    @Test
    void aFloatColumnIsAViewNotACopy() {
        double[] raw = {1, 2, 3};
        Vec view = Vec.of(raw);
        Column c = Column.doubles("x", view);
        assertSame(view, c.vec());
        assertEquals(3, c.vec().length());
        assertThrows(MathException.class, () -> Column.of("x", 1.0, null).vec());
        assertTrue(Double.isNaN(Column.of("x", 1.0, null).vecNaN().get(1)));
        assertThrows(MathException.class, () -> Column.longs("n", 1).vec());
    }

    @Test
    void framesRefuseUnevenAndDuplicateColumns() {
        assertThrows(MathException.class, () -> Frame.of(Column.longs("a", 1), Column.longs("b", 1, 2)));
        assertThrows(MathException.class, () -> Frame.of(Column.longs("a", 1), Column.longs("a", 2)));
        MathException e = assertThrows(MathException.class, () -> sample().column("zz"));
        assertTrue(e.getMessage().contains("[k, v, n]"), e.getMessage());
    }

    @Test
    void theLazyBuilderChecksAtBuildTime() {
        LazyFrame lf = sample().lazy("t");
        assertThrows(MathException.class, () -> lf.select(Expr.col("nope")));
        assertThrows(MathException.class, () -> lf.filter(Expr.col("n")));
        assertThrows(MathException.class, () -> lf.groupBy("k").agg(Expr.col("v")));
        LazyFrame ok = lf.filter(Expr.col("n").gt(1)).groupBy("k").agg(Expr.col("v").sum().alias("s"), Expr.len().alias("c"));
        assertEquals(List.of("k", "s", "c"), List.copyOf(ok.schema().keySet()));
        assertEquals(DataType.INT64, ok.schema().get("c"));
    }

    @Test
    void theSchemaTheBuilderReportsIsTheSchemaTheEngineProduces() {
        LazyFrame lf = sample().lazy("t");
        LazyFrame[] plans = {
            lf.select(Expr.col("k"), Expr.col("n").add(1).alias("m"), Expr.col("n").div(2).alias("h"), Expr.col("v").isNull().alias("z")),
            lf.withColumns(Expr.col("n").cumSum().alias("c"), Expr.col("v").rollingMean(2).alias("r"), Expr.col("n").shift(1).alias("s")),
            lf.groupBy("k").agg(Expr.col("v").mean().alias("m"), Expr.col("n").max().alias("x"), Expr.col("k").nUnique().alias("u")),
            lf.join(lf.select(Expr.col("k"), Expr.col("n").alias("w")), JoinKind.LEFT, "k"),
            lf.unpivot(List.of("k"), List.of("n"), "var", "val"),
            lf.sort(SortKey.desc("n")).limit(2), lf.concat(lf)};
        for (LazyFrame p : plans) {
            Frame f = p.collect();
            assertEquals(Map.copyOf(p.schema()), Map.copyOf(com.ash.drishtiplatform.math.frame.Schemas.ofFrame(f)), p.explain());
            assertEquals(List.copyOf(p.schema().keySet()), f.names());
        }
        assertNull(lf.pivot(List.of("k"), "k", "v", Aggregation.SUM).schema());
    }

    @Test
    void aggregatesAreTheMathsFamiliesToTheBit() {
        Frame f = Frame.of(Column.doubles("v", 0.1, 0.2, 0.3, 1e16, -1e16, 0.7, 5, 6, 7, 8, 9.25));
        Frame r = f.lazy("t").select(Expr.col("v").sum().alias("sum"), Expr.col("v").mean().alias("mean"), Expr.col("v").std(1).alias("sd"),
                Expr.col("v").median().alias("med"), Expr.col("v").quantile(0.9, QuantileRule.R8).alias("q")).collect();
        Vec v = f.column("v").vec();
        assertEquals(Double.doubleToLongBits(com.ash.drishtiplatform.math.core.Reduce.sum(v)), Double.doubleToLongBits(r.column("sum").getDouble(0)));
        assertEquals(Double.doubleToLongBits(Moments.mean(v)), Double.doubleToLongBits(r.column("mean").getDouble(0)));
        assertEquals(Double.doubleToLongBits(Moments.stdDev(v, 1)), Double.doubleToLongBits(r.column("sd").getDouble(0)));
        assertEquals(Double.doubleToLongBits(Quantiles.median(v)), Double.doubleToLongBits(r.column("med").getDouble(0)));
        assertEquals(Double.doubleToLongBits(Quantiles.quantile(v, 0.9, QuantileRule.R8)), Double.doubleToLongBits(r.column("q").getDouble(0)));
    }

    @Test
    void aFrameColumnFeedsTheMaths() {
        Frame f = sample().lazy("t").filter(Expr.col("v").isNotNull()).withColumns(Expr.col("v").mul(2).alias("d")).collect();
        assertEquals(4, f.rows());
        assertEquals(2 * (1.0 + 2.0 + 3.0 + 4.5), com.ash.drishtiplatform.math.core.Reduce.sum(f.column("d").vec()), 1e-15);
    }

    @Test
    void planTextIsCanonicalAndRoundTrips() {
        LazyFrame lf = sample().lazy("t").filter(Expr.col("n").ge(2).and(Expr.col("k").eq(Expr.lit("a")))).groupBy("k")
                .agg(Expr.col("v").quantile(0.5, QuantileRule.R7).alias("m"), Expr.col("n").std(1).alias("s"));
        String json = lf.plan().toJson();
        assertEquals(json, Plan.fromJson(json).toJson());
        assertTrue(json.startsWith("{\"root\":{"), json);
        assertTrue(json.endsWith(",\"v\":1}"), json);
        assertEquals(lf.collect().show(10), JavaFrameEngine.INSTANCE.execute(Plan.fromJson(json), lf.sources()).show(10));
        assertEquals(java.util.Set.of("t"), Plan.fromJson(json).sources());
    }

    @Test
    void nonFiniteLiteralsSurviveThePlanText() {
        Plan p = Plan.fromJson(sample().lazy("t").select(Expr.lit(Double.NaN).alias("a"), Expr.lit(Double.NEGATIVE_INFINITY).alias("b")).plan().toJson());
        Frame r = JavaFrameEngine.INSTANCE.execute(p, Map.of("t", sample()));
        assertTrue(Double.isNaN(r.column("a").getDouble(0)));
        assertEquals(Double.NEGATIVE_INFINITY, r.column("b").getDouble(0));
    }

    @Test
    void theReaderRefusesWhatItDoesNotKnow() {
        assertTrue(assertThrows(MathException.class, () -> Plan.fromJson("{\"v\":2,\"root\":{}}")).getMessage().contains("version 2"));
        assertThrows(MathException.class, () -> Plan.fromJson("{\"v\":1,\"root\":{\"op\":\"frobnicate\"}}"));
        assertThrows(MathException.class, () -> Plan.fromJson("{\"v\":1,\"root\":{\"op\":\"limit\",\"inputs\":[]}}"));
        assertThrows(MathException.class, () -> Plan.fromJson("{\"v\":1,\"root\":{\"op\":\"scan\"}}"));
        assertThrows(MathException.class, () -> Plan.fromJson("{\"v\":1,\"root\":{\"op\":\"filter\",\"inputs\":[{\"op\":\"scan\",\"attrs\":{\"source\":\"t\"}}],\"exprs\":[{\"op\":\"nope\"}]}}"));
        assertThrows(MathException.class, () -> Plan.fromJson("{\"v\":1,"));
        assertThrows(MathException.class, () -> Plan.fromJson("[1] x"));
    }

    @Test
    void aMissingSourceIsRefusedInWords() {
        Plan p = sample().lazy("t").plan();
        MathException e = assertThrows(MathException.class, () -> JavaFrameEngine.INSTANCE.execute(p, Map.of()));
        assertTrue(e.getMessage().contains("source 't'"), e.getMessage());
    }

    @Test
    void theOptimiserMergesFiltersAndMovesThemBelowASort() {
        LazyFrame lf = sample().lazy("t").sort(SortKey.asc("n")).filter(Expr.col("n").gt(1)).filter(Expr.col("n").lt(5));
        String text = lf.explain();
        assertEquals(1, text.split("FILTER", -1).length - 1, text);
        assertTrue(text.indexOf("SORT") < text.indexOf("FILTER"), text);
        assertTrue(text.trim().endsWith("SCAN source=t"), text);
        assertEquals(lf.plan().explain().contains("FILTER") ? 2 : 0, lf.plan().explain().split("FILTER", -1).length - 1);
        Frame a = lf.collect();
        Frame b = JavaFrameEngine.INSTANCE.execute(lf.plan(), lf.sources());
        assertTrue(a.sameAs(b));
        assertEquals(3, a.rows());
    }

    @Test
    void twoFramesUnderOneSourceNameAreRefused() {
        LazyFrame a = sample().lazy("t");
        LazyFrame b = Frame.of(Column.longs("n", 1)).lazy("t");
        assertThrows(MathException.class, () -> a.concat(b));
        assertDoesNotThrow(() -> a.concat(a));
    }

    @Test
    void anEngineThatCannotRunAPlanSaysSoBeforeRunning() {
        FrameEngine none = new FrameEngine() {
            public String name() {
                return "poor";
            }

            public Frame execute(Plan p, Map<String, Frame> s) {
                throw new AssertionError();
            }

            public List<String> unsupported(Plan p) {
                return List.of("pivot needs the native frame engine");
            }

            public com.ash.drishtiplatform.math.spi.MathHealth health() {
                return com.ash.drishtiplatform.math.spi.MathHealth.degraded("x");
            }
        };
        MathException e = assertThrows(MathException.class, () -> sample().lazy("t").collect(none));
        assertTrue(e.getMessage().contains("poor cannot run this plan: pivot needs the native frame engine"), e.getMessage());
    }

    @Test
    void columnEqualityIsByBits() {
        assertTrue(Column.doubles("x", Double.NaN).sameAs(Column.doubles("x", Double.NaN)));
        assertFalse(Column.doubles("x", 0.0).sameAs(Column.doubles("x", -0.0)));
        assertFalse(Column.doubles("x", 1).sameAs(Column.doubles("y", 1)));
    }
}
