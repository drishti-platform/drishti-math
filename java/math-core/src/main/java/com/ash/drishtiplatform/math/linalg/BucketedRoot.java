/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.linalg;

/**
 * The result of a two-level root ({@link QuadraticForms#bucketedRoot}).
 *
 * @param total the root over all groups
 * @param bucket the root of each group on its own
 * @param bucketSum the signed sum of each group's weights after clamping to the interval minus the group's root to plus it (or unclamped, as asked)
 */
public record BucketedRoot(double total, double[] bucket, double[] bucketSum) {
}
