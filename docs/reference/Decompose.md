<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->

# Decompose

## `Cholesky cholesky(Mat a)`

Cholesky factorisation `A = L L^T` of a symmetric positive definite matrix; only the lower triangle of A is read. Fails in words with the row whose pivot is not positive (this includes NaN input).

- since: 0.1.0
- complexity: O(n^3 / 3) time, O(n^2) memory (the factor)
- accuracy: backward error ||A - L L^T||_F <= 8 n eps ||A||_F, tested on seeded random matrices

## `Lu lu(Mat a)`

LU factorisation with partial pivoting `P A = L U` of a square matrix; the input is not changed.

- since: 0.1.0
- complexity: O(2 n^3 / 3) time, O(n^2) memory (the factors)
- accuracy: backward error ||P A - L U||_F <= 8 n eps ||A||_F on well-scaled matrices, tested on seeded random matrices

## `double[] solve(Mat a, Vec b)`

Solves `A x = b` for a square A by LU with partial pivoting; fails in words when A is exactly singular.

- since: 0.1.0
- complexity: O(2 n^3 / 3) time, O(n^2) memory
- accuracy: relative residual ||A x - b|| / (||A|| ||x||) <= 8 n eps on well-conditioned systems
