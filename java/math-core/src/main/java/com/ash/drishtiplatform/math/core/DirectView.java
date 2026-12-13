/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
package com.ash.drishtiplatform.math.core;

import java.nio.DoubleBuffer;

/**
 * The one way native code reads an operand in place: a dense run of float64 in a <b>direct</b> buffer of native byte order, with the layout BLAS
 * takes. {@link Mat#direct()}, {@link MutableMat#direct()}, {@link Vec#direct()} and {@link MutableVec#direct()} return it, or empty when the
 * operand lives on the heap, in a buffer of the other byte order, in a read-only buffer (for the writable ones) or in a layout BLAS cannot take
 * (a negative stride, or both strides larger than one); the caller then copies, as it always did. Nothing here copies.
 *
 * @param buffer a duplicate of the storage, positioned at the first element (JavaCPP passes a direct buffer by address plus position)
 * @param ld the leading dimension of a matrix (the stride between columns when column-major, between rows when row-major), or the increment of a vector
 * @param rowMajor whether a matrix is laid out by rows; always false for a vector
 * @param extent the number of elements from the first to the last one touched, inclusive (zero for an empty view)
 */
public record DirectView(DoubleBuffer buffer, int ld, boolean rowMajor, long extent) {
}
