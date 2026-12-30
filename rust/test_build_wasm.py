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


I32 = b"\x7f"
TYPES = [(I32 * 2, I32), (I32 * 3, b""), (I32 * 3, I32), (b"", b"")]   # dr_alloc, dr_free, dr_call, a function of nothing
RET0 = b"\x41\x00\x0b"                                             # i32.const 0; end
BODIES = {"plain": [RET0, b"\x0b", RET0],
          "first-empty": [b"\x0b", b"\x0b", RET0],
          "simd": [RET0, b"\xfd\x0c" + bytes(16) + b"\x1a\x0b", RET0],          # v128.const 0; drop
          "atomics": [RET0, b"\x41\x00\xfe\x10\x02\x00\x1a\x0b", RET0]}      # i32.const 0; i32.atomic.load; drop


def functype(params, results):
    return b"\x60" + leb(len(params)) + params + leb(len(results)) + results


def module(imports=b"", memory=None, exports=None, start=False, abi=None, bodies="plain", types=(0, 1, 2), globals_=False):
    """A module with the three ABI functions (their bodies swapped to make the opcode refusals) and one memory."""
    out = b"\0asm\x01\0\0\0"
    out += section(1, leb(len(TYPES)) + b"".join(functype(p, r) for p, r in TYPES))
    if imports:
        out += section(2, imports)
    out += section(3, leb(3) + b"".join(leb(t) for t in types))
    mem = memory if memory is not None else b"\x01" + leb(17) + leb(16384)
    out += section(5, leb(1) + mem)
    if globals_:
        out += section(6, leb(1) + b"\x7f\x00\x41\x00\x0b")     # one immutable i32 global = 0
    exports = exports or (("memory", 2, 0), ("dr_alloc", 0, 0), ("dr_free", 0, 1), ("dr_call", 0, 2))
    out += section(7, leb(len(exports)) + b"".join(name(e) + bytes([k]) + leb(x) for e, k, x in exports))
    if start:
        out += section(8, leb(0))
    code = [leb(0) + b for b in BODIES[bodies]]
    out += section(10, leb(3) + b"".join(leb(len(c)) + c for c in code))
    doc = abi if abi is not None else {"abi": 1, "crate": "f", "version": "0", "functions": [{"name": "f", "in": [], "out": []}]}
    if doc is not False:
        out += section(0, name("drishti.abi") + json.dumps(doc).encode())
    return out


STD = (("memory", 2, 0), ("dr_alloc", 0, 0), ("dr_free", 0, 1), ("dr_call", 0, 2))


def make_fixtures():
    return {
        "valid.wasm": module(),
        "import.wasm": module(imports=leb(1) + name("env") + name("f") + b"\x00" + leb(3)),
        "start.wasm": module(start=True, types=(3, 1, 2), bodies="first-empty"),
        "no-maximum.wasm": module(memory=b"\x00" + leb(17)),
        "maximum-too-large.wasm": module(memory=b"\x01" + leb(17) + leb(16385)),
        "shared-memory.wasm": module(memory=b"\x03" + leb(17) + leb(16384)),
        "memory64.wasm": module(memory=b"\x05" + leb(17) + leb(16384)),
        "foreign-export.wasm": module(exports=STD + (("spin", 0, 0),)),
        "export-wrong-kind.wasm": module(exports=(("memory", 0, 0), ("dr_alloc", 0, 0), ("dr_free", 0, 1), ("dr_call", 0, 2))),
        "export-function-as-global.wasm": module(exports=(("memory", 2, 0), ("dr_alloc", 0, 0), ("dr_free", 0, 1), ("dr_call", 3, 0)), globals_=True),
        "export-wrong-signature.wasm": module(types=(3, 1, 2), bodies="first-empty"),
        "simd-opcode.wasm": module(bodies="simd"),
        "atomics-opcode.wasm": module(bodies="atomics"),
        "no-abi-section.wasm": module(abi=False),
        "abi-bad-name.wasm": module(abi={"abi": 1, "functions": [{"name": "Spin", "in": [], "out": []}]}),
    }


EXPECT = {
    "import.wasm": "it has 1 imports",
    "start.wasm": "it has a start section",
    "no-maximum.wasm": "its memory has no declared maximum",
    "maximum-too-large.wasm": "is above 1073741824",
    "shared-memory.wasm": "its memory is shared",
    "memory64.wasm": "Memory64",
    "foreign-export.wasm": "foreign ['spin']",
    "export-wrong-kind.wasm": "the export memory is of kind 0, not a memory",
    "export-wrong-signature.wasm": "the export dr_alloc has the signature",
    "export-function-as-global.wasm": "the export dr_call is of kind 3, not a function",
    "simd-opcode.wasm": "function 1 uses SIMD",
    "atomics-opcode.wasm": "function 1 uses threads (atomics)",
    "no-abi-section.wasm": "no drishti.abi section",
    "abi-bad-name.wasm": "the function name 'Spin'",
}


class StaticChecks(unittest.TestCase):
    def test_fixture_files_are_what_this_file_makes(self):
        made = make_fixtures()
        self.assertEqual(sorted(p.name for p in FIXTURES.glob("*.wasm")), sorted(made))
        for fname, data in made.items():
            self.assertEqual((FIXTURES / fname).read_bytes(), data, fname)

    def test_each_refusal_in_words(self):
        build_wasm.check((FIXTURES / "valid.wasm").read_bytes())
        self.assertEqual(sorted(EXPECT), sorted(set(make_fixtures()) - {"valid.wasm"}))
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
