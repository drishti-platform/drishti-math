#!/usr/bin/env python3
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
# Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
"""Writes the Arrow IPC *file* fixtures of math-arrow's mapped-file tests with pyarrow (the venv Python; the tests never run Python).

  python tools/math_arrow_fixtures.py        rewrites java/math-arrow/src/test/resources/arrow/*.arrow
"""
import datetime as dt
import decimal
from pathlib import Path

import pyarrow as pa

OUT = Path(__file__).resolve().parent.parent / "java" / "math-arrow" / "src" / "test" / "resources" / "arrow"


def batch(k: int) -> pa.RecordBatch:
    """Batch k (3 rows): every supported type, with a null in row 1 of the nullable ones."""
    b = k * 10
    return pa.record_batch([
        pa.array([b + 1, None, b + 3], pa.int64()),
        pa.array([b + 0.5, None, float("nan")], pa.float64()),
        pa.array([True, None, False], pa.bool_()),
        pa.array(["a" + str(b), None, "héllo"], pa.utf8()),
        pa.array([dt.date(1970, 1, 2) + dt.timedelta(days=b), None, dt.date(2026, 12, 14)], pa.date32()),
        pa.array([1_700_000_000_123_456 + b, None, -5], pa.timestamp("us", tz="UTC")),
        pa.array([decimal.Decimal("1.50") + b, None, decimal.Decimal("-0.01")], pa.decimal128(20, 2)),
        pa.DictionaryArray.from_arrays(pa.array([0, None, 1 if k else 0], pa.int32()), pa.array(["x", "y"], pa.utf8())),   # one shared dictionary
        pa.FixedSizeListArray.from_arrays(pa.array([float(b + i) for i in range(9)], pa.float64()), 3),
    ], names=["I", "F", "B", "S", "D", "T", "M", "K", "V"])


def write(name: str, schema: pa.Schema, batches, **options) -> None:
    with pa.OSFile(str(OUT / name), "wb") as sink, pa.ipc.new_file(sink, schema, options=pa.ipc.IpcWriteOptions(**options)) as w:
        for b in batches:
            w.write_batch(b)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    batches = [batch(0), batch(1)]
    write("all_types.arrow", batches[0].schema, batches)
    # no nulls: a float64 column and a matrix, in three batches of 4, 3 and 0 rows
    schema = pa.schema([("X", pa.float64()), ("V", pa.list_(pa.float64(), 2))])
    def plain(n, start):
        xs = [float(start + i) for i in range(n)]
        return pa.record_batch([pa.array(xs, pa.float64()), pa.FixedSizeListArray.from_arrays(pa.array([v for x in xs for v in (x, -x)], pa.float64()), 2)],
                               schema=schema)
    write("plain.arrow", schema, [plain(4, 0), plain(3, 4), plain(0, 7)])
    write("compressed.arrow", batches[0].schema, batches[:1], compression="zstd")
    write("float32.arrow", pa.schema([("X", pa.float32())]), [pa.record_batch([pa.array([1.0, 2.0], pa.float32())], names=["X"])])
    write("zoned.arrow", pa.schema([("T", pa.timestamp("us", tz="America/New_York"))]),
          [pa.record_batch([pa.array([1, 2], pa.timestamp("us", tz="America/New_York"))], names=["T"])])
    write("empty.arrow", batches[0].schema, [])
    data = (OUT / "plain.arrow").read_bytes()
    (OUT / "torn.arrow").write_bytes(data[: len(data) - 20])            # the footer is cut off
    with pa.OSFile(str(OUT / "stream.arrows"), "wb") as sink, pa.ipc.new_stream(sink, schema) as w:     # a stream, not a file
        w.write_batch(plain(2, 0))


if __name__ == "__main__":
    main()
