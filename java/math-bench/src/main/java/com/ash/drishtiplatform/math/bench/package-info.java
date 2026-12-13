/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
/**
 * Benchmarks: JMH classes (reductions serial and parallel, element-wise kernels) and the large-data suite. Built only with {@code -Pbench};
 * run only on a quiet machine, by {@code python tools/math.py bench}; the layout of the results is {@code docs/BENCHMARK.md}.
 */
package com.ash.drishtiplatform.math.bench;
