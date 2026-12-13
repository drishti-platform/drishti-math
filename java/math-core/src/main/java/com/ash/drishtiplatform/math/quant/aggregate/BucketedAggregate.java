/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.quant.aggregate;

/**
 * The result of a two-level aggregation ({@link Aggregate#bucketed}).
 *
 * @param total the aggregate over all buckets
 * @param bucket the aggregate of each bucket on its own
 * @param bucketSum the signed sum of each bucket's inputs after clamping to the interval minus bucket to plus bucket (or unclamped, as asked)
 */
public record BucketedAggregate(double total, double[] bucket, double[] bucketSum) {
}
