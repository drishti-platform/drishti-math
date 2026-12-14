/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.frame;

import static org.junit.jupiter.api.Assertions.*;

import com.ash.drishtiplatform.math.core.MathException;
import com.ash.drishtiplatform.math.frame.model.DataType;
import com.ash.drishtiplatform.math.frame.model.JoinKind;
import com.ash.drishtiplatform.math.frame.model.SortKey;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** {@link Plan#check}: the build-time checks every frame engine runs before any data moves, with the same words as the Java engine. */
class PlanCheckTest {
    private static Frame trades() {
        return Frame.of(Column.of("book", "a", "b", "a"), Column.of("pnl", 1.0, 2.0, 3.0), Column.of("n", 1, 2, 3));
    }

    private static Frame books() {
        return Frame.of(Column.of("book", "a", "b"), Column.of("limit", 10.0, 20.0));
    }

    private static List<LazyFrame> plans() {
        LazyFrame t = LazyFrame.scan("t", trades());
        LazyFrame b = LazyFrame.scan("b", books());
        return List.of(
                t,
                t.select(Expr.col("pnl"), Expr.col("n").add(Expr.lit(1L)).alias("m")),
                t.filter(Expr.col("pnl").gt(1.0)),
                t.withColumns(Expr.col("pnl").mul(2.0).alias("p2")),
                t.groupBy("book").agg(Expr.col("pnl").sum().alias("s"), Expr.col("n").count().alias("c")),
                t.join(b, JoinKind.INNER, "book"),
                t.join(b, JoinKind.LEFT, "book").filter(Expr.col("pnl").lt(Expr.col("limit"))),
                t.sort(SortKey.asc("book"), SortKey.desc("pnl")),
                t.limit(2),
                t.unpivot(List.of("book"), List.of("pnl"), "variable", "value"));
    }

    @Test
    void checkAnswersTheSchemaTheJavaEngineProduces() {
        for (LazyFrame lf : plans()) {
            Map<String, Frame> sources = lf.sources();
            Map<String, DataType> schema = lf.plan().check(sources);
            Frame got = JavaFrameEngine.INSTANCE.execute(lf.plan(), sources);
            assertEquals(got.names(), List.copyOf(schema.keySet()), lf.explain());
            for (Column c : got.columns()) {
                assertEquals(c.type(), schema.get(c.name()), lf.explain());
            }
        }
    }

    @Test
    void checkRefusesWithTheEnginesWordsBeforeRunning() {
        Plan p = LazyFrame.scan("t", trades()).filter(Expr.col("pnl").gt(1.0)).plan();
        MathException missing = assertThrows(MathException.class, () -> p.check(Map.of()));
        assertEquals("the plan reads the source 't', which was not given", missing.getMessage());
        assertEquals(missing.getMessage(), assertThrows(MathException.class, () -> JavaFrameEngine.INSTANCE.execute(p, Map.of())).getMessage());

        // a plan read from text meets frames other than the ones it was built over
        Map<String, Frame> noPnl = Map.of("t", Frame.of(Column.of("book", "a")));
        MathException e1 = assertThrows(MathException.class, () -> Plan.fromJson(p.toJson()).check(noPnl));
        assertTrue(e1.getMessage().contains("unknown column 'pnl'"), e1.getMessage());
        assertEquals(e1.getMessage(), assertThrows(MathException.class, () -> JavaFrameEngine.INSTANCE.execute(p, noPnl)).getMessage());

        Plan flag = LazyFrame.scan("t", Frame.of(Column.bools("f", true, false))).filter(Expr.col("f")).plan();
        Map<String, Frame> notBool = Map.of("t", Frame.of(Column.doubles("f", 1.0, 2.0)));
        MathException e2 = assertThrows(MathException.class, () -> flag.check(notBool));
        assertTrue(e2.getMessage().contains("a filter predicate must be bool"), e2.getMessage());
        assertEquals(e2.getMessage(), assertThrows(MathException.class, () -> JavaFrameEngine.INSTANCE.execute(flag, notBool)).getMessage());
    }
}
