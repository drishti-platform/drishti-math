/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import java.lang.annotation.Documented;
import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/**
 * Marks a public function of the library and carries what the generated reference states about it. {@code tools/math.py docs} writes
 * {@code docs/reference/} from these annotations and the Javadoc; a guard test fails on a public static function of a family class
 * without it.
 */
@Documented
@Retention(RetentionPolicy.RUNTIME)
@Target(ElementType.METHOD)
public @interface MathFunction {
    /** The family the function belongs to (for example {@code Reduce}, {@code Blas}). */
    String family();

    /** The release that first had the function. */
    String since();

    /** Time and extra memory in words, for example {@code O(n) time, O(log n) memory}. */
    String complexity();

    /** The accuracy statement and the reference it is tested against. */
    String accuracy();
}
