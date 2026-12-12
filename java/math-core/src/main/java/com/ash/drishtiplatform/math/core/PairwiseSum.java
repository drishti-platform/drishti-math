/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

/**
 * The one summation order of the library: fixed-block pairwise. The terms are cut into blocks of {@link #BLOCK} (128) from the first
 * term; each block is summed left to right starting from {@code 0.0}; the block sums are then combined like a binary counter: a new block
 * sum is pushed with level 0, and while the two newest entries have the same level they are replaced by {@code older + newer} with the
 * level raised by one. At the end the remaining entries are folded from the newest to the oldest, {@code acc = older + acc}.
 *
 * <p>The result depends only on the sequence of terms: not on the thread count, the SIMD width, the view kind or whether the terms
 * arrived in one call or in chunks that are multiples of 128. It is carried out for {@code cells} independent sums at once (a tile of a
 * matrix product has one sum per cell); every cell sees the same tree, so each cell equals the scalar sum of its own terms bit for bit.
 * Memory is O(cells * log(blocks)); there is no fused multiply-add anywhere.
 */
public final class PairwiseSum {
    /** The block length. */
    public static final int BLOCK = 128;

    private static final int MAX_DEPTH = 48;

    private final int cells;
    private final double[][] stack = new double[MAX_DEPTH][];
    private final int[] level = new int[MAX_DEPTH];
    private int top;

    /** @param cells number of independent sums carried together (1 for a plain sum) */
    public PairwiseSum(int cells) {
        if (cells < 1) {
            throw new IllegalArgumentException("cells must be positive: " + cells);
        }
        this.cells = cells;
    }

    /** Adds the sums of the next block, one value per cell (the first {@code cells} values of {@code blockSums}). */
    public void addBlock(double[] blockSums) {
        double[] slot = stack[top];
        if (slot == null) {
            slot = new double[cells];
            stack[top] = slot;
        }
        System.arraycopy(blockSums, 0, slot, 0, cells);
        level[top] = 0;
        top++;
        while (top >= 2 && level[top - 1] == level[top - 2]) {
            double[] older = stack[top - 2];
            double[] newer = stack[top - 1];
            for (int c = 0; c < cells; c++) {
                older[c] = older[c] + newer[c];
            }
            level[top - 2]++;
            top--;
        }
    }

    /** Writes the sums to {@code out} (the first {@code cells} values); zero when no block was added. The accumulator is reset. */
    public void finish(double[] out) {
        if (top == 0) {
            for (int c = 0; c < cells; c++) {
                out[c] = 0.0;
            }
            return;
        }
        System.arraycopy(stack[top - 1], 0, out, 0, cells);
        for (int i = top - 2; i >= 0; i--) {
            double[] older = stack[i];
            for (int c = 0; c < cells; c++) {
                out[c] = older[c] + out[c];
            }
        }
        top = 0;
    }
}
