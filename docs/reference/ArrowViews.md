<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->

# ArrowViews

## `Vec vec(Float8Vector column)`

A read-only view of the values of a float64 column; the column must have no nulls.

- since: 0.1.0
- complexity: O(1) time, no copy
- accuracy: exact (the same bits)

## `Span span(Lease lease, List<Float8Vector> columns)`

One span over the columns of several record batches (chunk i is column i); every access checks `lease`.

- since: 0.1.0
- complexity: O(chunks) time, no copy of values
- accuracy: exact (the same bits)

## `double[] nullsAsNaN(Float8Vector column)`

A copy of a float64 column as a heap array, with NaN for every null.

- since: 0.1.0
- complexity: O(n) time, 8n bytes of heap
- accuracy: exact

## `Float8Vector toArrow(Vec values, String name, BufferAllocator allocator)`

Copies a view into a new Arrow column (named `name`) allocated from `allocator`; the caller closes the column.

- since: 0.1.0
- complexity: O(n) time, 8n bytes off-heap
- accuracy: exact
