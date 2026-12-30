#!/usr/bin/env python3
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
# Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
"""Unit tests of the static checks of build_wasm.py against hand-made refusal fixture files (tests/fixtures/refusals/*.wasm) and the
committed kernel file.  python -m unittest rust/test_build_wasm.py   (standard library only; writes nothing unless --write-fixtures)

The fixture files are made by this file's make_fixtures(); the packager's Python checker (drishti-tools) reads the same files."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_wasm  # noqa: E402

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "tests" / "fixtures" / "refusals"


def leb(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def section(sid, body):
    return bytes([sid]) + leb(len(body)) + body


def name(s):
    b = s.encode()
    return leb(len(b)) + b


def module(imports=b"", memory=None, exports=("memory", "dr_alloc", "dr_free", "dr_call"), start=False, abi=True):
    """A module with one function type and three functions doing nothing; the parts are swapped to make each refusal."""
    out = b"\0asm\x01\0\0\0"
    out += section(1, leb(1) + b"\x60\x00\x00")                      # type: () -> ()
    if imports:
        out += section(2, imports)
    out += section(3, leb(3) + b"\x00\x00\x00")                      # three functions of type 0
    mem = memory if memory is not None else b"\x01" + leb(17) + leb(16384)
    out += section(5, leb(1) + mem)
    exp = b""
    for i, e in enumerate(exports):
        exp += name(e) + (b"\x02" + leb(0) if e == "memory" else b"\x00" + leb(min(i, 2)))
    out += section(7, leb(len(exports)) + exp)
    if start:
        out += section(8, leb(0))
    out += section(10, leb(3) + (leb(2) + b"\x00\x0b") * 3)          # three empty bodies
    if abi:
        out += section(0, name("drishti.abi") + json.dumps({"abi": 1, "crate": "f", "version": "0", "functions": [{"name": "f", "in": [], "out": []}]}).encode())
    return out


def make_fixtures():
    return {
        "valid.wasm": module(),
        "import.wasm": module(imports=leb(1) + name("env") + name("f") + b"\x00" + leb(0)),
        "start.wasm": module(start=True),
        "no-maximum.wasm": module(memory=b"\x00" + leb(17)),
        "maximum-too-large.wasm": module(memory=b"\x01" + leb(17) + leb(16385)),
        "shared-memory.wasm": module(memory=b"\x03" + leb(17) + leb(16384)),
        "foreign-export.wasm": module(exports=("memory", "dr_alloc", "dr_free", "dr_call", "spin")),
        "no-abi-section.wasm": module(abi=False),
    }


EXPECT = {
    "import.wasm": "it has 1 imports",
    "start.wasm": "it has a start section",
    "no-maximum.wasm": "its memory has no declared maximum",
    "maximum-too-large.wasm": "is above 1073741824",
    "shared-memory.wasm": "its memory is shared",
    "foreign-export.wasm": "foreign ['spin']",
    "no-abi-section.wasm": "no drishti.abi section",
}


class StaticChecks(unittest.TestCase):
    def test_fixture_files_are_what_this_file_makes(self):
        for fname, data in make_fixtures().items():
            self.assertEqual((FIXTURES / fname).read_bytes(), data, fname)

    def test_each_refusal_in_words(self):
        build_wasm.check((FIXTURES / "valid.wasm").read_bytes())
        for fname, words in EXPECT.items():
            with self.assertRaises(SystemExit) as e:
                build_wasm.check((FIXTURES / fname).read_bytes())
            self.assertIn(words, str(e.exception), fname)

    def test_the_committed_kernel_passes(self):
        abi, info = build_wasm.check((HERE / "dist" / "drishti_kernel.wasm").read_bytes())
        self.assertEqual(json.loads(abi), json.loads((HERE / "dist" / "kernel.abi.json").read_text()))
        self.assertEqual(info["maximumPages"] * 65536, 1024 * 1024 * 1024)


if __name__ == "__main__":
    if "--write-fixtures" in sys.argv:
        FIXTURES.mkdir(parents=True, exist_ok=True)
        for fname, data in make_fixtures().items():
            (FIXTURES / fname).write_bytes(data)
        print(f"wrote {len(make_fixtures())} fixture files")
    else:
        unittest.main()
