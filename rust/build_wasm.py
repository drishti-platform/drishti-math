#!/usr/bin/env python3
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
# Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
"""Builds the browser kernel file and checks it (standard library only; runs cargo, never rustup).

  python rust/build_wasm.py build --target-dir DIR     build dist/drishti_kernel.wasm (+ .sha256, kernel.abi.json) with the one command
                                                       of FD-1 section 4 and check the file
  python rust/build_wasm.py verify --target-dir DIR    rebuild in DIR and fail unless the bytes equal the committed dist/drishti_kernel.wasm
  python rust/build_wasm.py twice --target-dir DIR     build from two copies of the sources in two folders under DIR; fail unless
                                                       both give the committed bytes (reproducible bytes)
  python rust/build_wasm.py check [FILE]               the static checks alone (default dist/drishti_kernel.wasm)

The toolchain is the one rust-toolchain.toml pins (1.98.1 with wasm32-unknown-unknown); nothing is installed or fetched. The target
folder is always named by the caller.
"""
import hashlib
import json
import re
import os
import shutil
import subprocess
import sys
from pathlib import Path

RUST = Path(__file__).resolve().parent
KERNEL = RUST / "dist"
MAX_MEMORY = 1024 * 1024 * 1024  # 1 024 MiB, FD-2b section 4
PAGE = 65536
EXPORTS = {"memory", "dr_alloc", "dr_free", "dr_call"}
TOLERATED = {"__data_end", "__heap_base"}
FEATURES = "+mutable-globals,+sign-ext,+nontrapping-fptoint,+bulk-memory"


def rustflags(root):
    return (f"-C target-cpu=mvp -C target-feature={FEATURES} -C link-arg=--max-memory={MAX_MEMORY} "
            f"--remap-path-prefix={root}=/drishti")


def cargo_build(src, target_dir):
    env = dict(os.environ)
    env["RUSTFLAGS"] = rustflags(src)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    for k in ("RUSTUP_TOOLCHAIN", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTC", "CARGO_BUILD_TARGET",
              "CARGO_BUILD_RUSTFLAGS", "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS"):
        env.pop(k, None)  # the pin in rust-toolchain.toml and the flags above decide, nothing in the caller's environment
    for k in [k for k in env if k.startswith("CARGO_PROFILE_")]:
        env.pop(k)
    cmd = ["cargo", "build", "--release", "--offline", "--locked", "--target", "wasm32-unknown-unknown", "-p", "drishti-math-wasm", "-j", "1"]
    subprocess.run(cmd, cwd=src, env=env, check=True)
    return Path(target_dir) / "wasm32-unknown-unknown" / "release" / "drishti_math_wasm.wasm"


def leb(b, i):
    result = shift = 0
    while True:
        byte = b[i]
        i += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return result, i


def name(b, i):
    n, i = leb(b, i)
    return b[i:i + n].decode("utf-8"), i + n


VALTYPES = {0x7F: "i32", 0x7E: "i64", 0x7D: "f32", 0x7C: "f64"}
SIGNATURES = {"dr_alloc": (("i32", "i32"), ("i32",)), "dr_free": (("i32", "i32", "i32"), ()), "dr_call": (("i32", "i32", "i32"), ("i32",))}
ABI_TYPES = {"f64[]", "i64[]", "i32[]", "u32[]", "bool[]", "f64[][]", "number", "integer", "boolean"}
ABI_NAME = re.compile(r"[a-z][a-z0-9_]{0,47}")
MAX_SECTION = 64 * 1024
MAX_FUNCTIONS = 64
# opcodes outside the profile (FD-1 section 4, D5), refused by name
REFUSED = {0x06: "exceptions (try)", 0x07: "exceptions (catch)", 0x08: "exceptions (throw)", 0x09: "exceptions (rethrow)",
           0x18: "exceptions (delegate)", 0x19: "exceptions (catch_all)", 0x12: "tail calls (return_call)",
           0x13: "tail calls (return_call_indirect)", 0x14: "typed function references (call_ref)", 0x15: "typed function references",
           0x1C: "reference types (typed select)", 0x25: "reference types (table.get)", 0x26: "reference types (table.set)",
           0xD0: "reference types (ref.null)", 0xD1: "reference types (ref.is_null)", 0xD2: "reference types (ref.func)",
           0xFD: "SIMD (simd128 or relaxed-simd)", 0xFE: "threads (atomics)"}


class Refused(Exception):
    pass


def sleb(b, i):
    result = shift = 0
    while True:
        byte = b[i]
        i += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            if byte & 0x40:
                result -= 1 << shift
            return result, i


def walk_code(b, i, end, where):
    """Decodes the instructions of one expression (immediates included) up to `end`; refuses any opcode outside WebAssembly 1.0 +
    sign-extension + saturating conversions + bulk memory, with its name. Returns the position after the final `end`."""
    depth = 0
    while i < end:
        op = b[i]
        at = i
        i += 1
        if op in REFUSED:
            raise Refused(f"{where} uses {REFUSED[op]} (opcode 0x{op:02x} at byte {at})")
        if op in (0x00, 0x01, 0x05, 0x0F, 0x1A, 0x1B) or 0x45 <= op <= 0xC4:
            pass
        elif op in (0x02, 0x03, 0x04):
            bt = b[i]
            if bt == 0x40 or bt in VALTYPES:
                i += 1
            elif bt in (0x7B, 0x70, 0x6F):
                raise Refused(f"{where} has a block of type 0x{bt:02x} (SIMD or reference types) at byte {at}")
            else:
                _, i = sleb(b, i)
            depth += 1
        elif op == 0x0B:
            if depth == 0:
                return i
            depth -= 1
        elif op in (0x0C, 0x0D, 0x10, 0x20, 0x21, 0x22, 0x23, 0x24):
            _, i = leb(b, i)
        elif op == 0x0E:
            count, i = leb(b, i)
            for _ in range(count + 1):
                _, i = leb(b, i)
        elif op == 0x11:
            _, i = leb(b, i)
            table, i = leb(b, i)
            if table != 0:
                raise Refused(f"{where} calls through table {table} (reference types) at byte {at}")
        elif 0x28 <= op <= 0x3E:
            align, i = leb(b, i)
            if align >= 64:
                raise Refused(f"{where} names a memory index (multi-memory) at byte {at}")
            _, i = leb(b, i)
        elif op in (0x3F, 0x40):
            mem, i = leb(b, i)
            if mem != 0:
                raise Refused(f"{where} names memory {mem} (multi-memory) at byte {at}")
        elif op == 0x41 or op == 0x42:
            _, i = sleb(b, i)
        elif op == 0x43:
            i += 4
        elif op == 0x44:
            i += 8
        elif op == 0xFC:
            sub, i = leb(b, i)
            if sub <= 7:
                pass
            elif sub == 8:
                _, i = leb(b, i)
                i += 1
            elif sub == 9:
                _, i = leb(b, i)
            elif sub == 10:
                i += 2
            elif sub == 11:
                i += 1
            else:
                raise Refused(f"{where} uses table or reference operations (0xfc {sub}) at byte {at}")
        else:
            raise Refused(f"{where} uses the opcode 0x{op:02x}, outside the profile, at byte {at}")
    raise Refused(f"{where} does not end inside its body")


def check(data):
    """The static rules of FD-1 sections 2-4 and FD-2b section 4; returns the drishti.abi JSON and a summary. Raises SystemExit with
    the reason."""
    def fail(why):
        raise SystemExit(f"kernel.wasm refused: {why}")
    try:
        return _check(data, fail)
    except Refused as e:
        fail(str(e))
    except (IndexError, ValueError, UnicodeDecodeError) as e:
        fail(f"it is not a well-formed module ({e})")


def _check(data, fail):
    if data[:8] != b"\0asm\x01\0\0\0":
        fail("not a WebAssembly 1 module")
    i, abi, exports, memories, customs = 8, None, [], [], []
    types, funcs, globals_mut, tables = [], [], [], 0
    while i < len(data):
        sid = data[i]
        size, j = leb(data, i + 1)
        end = j + size
        if end > len(data):
            fail(f"section {sid} runs past the end of the file")
        if sid == 0:
            cname, k = name(data, j)
            customs.append(cname)
            if cname == "drishti.abi":
                if abi is not None:
                    fail("two drishti.abi sections")
                abi = data[k:end]
        elif sid == 1:
            count, k = leb(data, j)
            for _ in range(count):
                if data[k] != 0x60:
                    fail(f"type section form 0x{data[k]:02x} is not a function type")
                k += 1
                sig = []
                for _ in range(2):
                    n, k = leb(data, k)
                    vt = []
                    for _ in range(n):
                        if data[k] not in VALTYPES:
                            fail(f"a function type uses the value type 0x{data[k]:02x} (SIMD or reference types)")
                        vt.append(VALTYPES[data[k]])
                        k += 1
                    sig.append(tuple(vt))
                types.append(tuple(sig))
        elif sid == 2:
            count, _ = leb(data, j)
            if count:
                fail(f"it has {count} imports")
        elif sid == 3:
            count, k = leb(data, j)
            for _ in range(count):
                t, k = leb(data, k)
                funcs.append(t)
        elif sid == 4:
            tables, k = leb(data, j)
            if tables > 1:
                fail(f"it has {tables} tables (reference types)")
            for _ in range(tables):
                if data[k] != 0x70:
                    fail(f"its table holds 0x{data[k]:02x}, not funcref")
                flags, k = leb(data, k + 1)
                _, k = leb(data, k)
                if flags & 1:
                    _, k = leb(data, k)
                if flags & ~1:
                    fail(f"its table has the limit flags {flags}")
        elif sid == 5:
            count, k = leb(data, j)
            for _ in range(count):
                flags, k = leb(data, k)
                if flags & 2:
                    fail("its memory is shared")
                if flags & 4:
                    fail("its memory is a Memory64 memory")
                if flags != 1:
                    fail("its memory has no declared maximum" if flags == 0 else f"its memory has the limit flags {flags}")
                lo, k = leb(data, k)
                hi, k = leb(data, k)
                memories.append((lo, hi))
        elif sid == 6:
            count, k = leb(data, j)
            for g in range(count):
                if data[k] not in VALTYPES:
                    fail(f"global {g} has the value type 0x{data[k]:02x}")
                mut = data[k + 1]
                if mut not in (0, 1):
                    fail(f"global {g} has the mutability byte {mut}")
                globals_mut.append(mut == 1)
                k = walk_code(data, k + 2, end, f"the initial value of global {g}")
        elif sid == 7:
            count, k = leb(data, j)
            for _ in range(count):
                ename, k = name(data, k)
                kind = data[k]
                idx, k = leb(data, k + 1)
                exports.append((ename, kind, idx))
        elif sid == 8:
            fail("it has a start section")
        elif sid == 9:
            count, k = leb(data, j)
            for e in range(count):
                flags, k = leb(data, k)
                if flags != 0:
                    fail(f"element segment {e} has the flags {flags} (reference types or bulk table operations)")
                k = walk_code(data, k, end, f"the offset of element segment {e}")
                n, k = leb(data, k)
                for _ in range(n):
                    _, k = leb(data, k)
        elif sid == 10:
            count, k = leb(data, j)
            if count != len(funcs):
                fail(f"{count} function bodies for {len(funcs)} functions")
            for f in range(count):
                body, k = leb(data, k)
                body_end = k + body
                groups, k = leb(data, k)
                for _ in range(groups):
                    _, k = leb(data, k)
                    if data[k] not in VALTYPES:
                        fail(f"function {f} has a local of type 0x{data[k]:02x} (SIMD or reference types)")
                    k += 1
                if walk_code(data, k, body_end, f"function {f}") != body_end:
                    fail(f"function {f} ends before its body does")
                k = body_end
        elif sid == 11:
            count, k = leb(data, j)
            for d in range(count):
                flags, k = leb(data, k)
                if flags == 1:
                    pass
                elif flags == 0:
                    k = walk_code(data, k, end, f"the offset of data segment {d}")
                else:
                    fail(f"data segment {d} has the flags {flags} (multi-memory)")
                n, k = leb(data, k)
                k += n
        elif sid == 12:
            pass
        else:
            fail(f"it has the section {sid}, outside WebAssembly 1.0 + bulk memory")
        i = end
    if len(memories) != 1:
        fail(f"it has {len(memories)} memories")
    lo, hi = memories[0]
    if hi * PAGE > MAX_MEMORY:
        fail(f"its declared maximum {hi * PAGE} bytes is above {MAX_MEMORY}")
    names = [e[0] for e in exports]
    missing = EXPORTS - set(names)
    foreign = set(names) - EXPORTS - TOLERATED
    if missing or foreign or len(names) != len(set(names)):
        fail(f"exports missing {sorted(missing)} or foreign {sorted(foreign)}")
    for ename, kind, idx in exports:
        if ename == "memory" and kind != 2:
            fail(f"the export memory is of kind {kind}, not a memory")
        if ename in SIGNATURES:
            if kind != 0:
                fail(f"the export {ename} is of kind {kind}, not a function")
            if idx >= len(funcs) or funcs[idx] >= len(types):
                fail(f"the export {ename} names no function")
            if types[funcs[idx]] != SIGNATURES[ename]:
                fail(f"the export {ename} has the signature {types[funcs[idx]]}, ABI 1 says {SIGNATURES[ename]}")
        if ename in TOLERATED and (kind != 3 or idx >= len(globals_mut) or globals_mut[idx]):
            fail(f"the export {ename} is not an immutable global")
    if abi is None:
        fail("no drishti.abi section")
    if len(abi) > MAX_SECTION:
        fail(f"drishti.abi has {len(abi)} bytes, above {MAX_SECTION}")
    doc = json.loads(abi.decode("utf-8"))
    fns = doc.get("functions") or []
    if doc.get("abi") != 1 or not fns:
        fail("drishti.abi is not ABI 1 or names no function")
    if len(fns) > MAX_FUNCTIONS:
        fail(f"drishti.abi names {len(fns)} functions, above {MAX_FUNCTIONS}")
    seen = set()
    for f in fns:
        fname = f.get("name", "")
        if not ABI_NAME.fullmatch(fname) or fname in seen:
            fail(f"drishti.abi has the function name {fname!r} (twice, or not [a-z][a-z0-9_]{{0,47}})")
        seen.add(fname)
        for arg in f.get("in", []) + f.get("out", []):
            if arg.get("type") not in ABI_TYPES:
                fail(f"drishti.abi function {fname} has the type {arg.get('type')!r}")
    return abi.decode("utf-8"), {"initialPages": lo, "maximumPages": hi, "customSections": customs, "exports": names}


def write(built):
    data = Path(built).read_bytes()
    abi, info = check(data)
    KERNEL.mkdir(exist_ok=True)
    (KERNEL / "drishti_kernel.wasm").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    (KERNEL / "drishti_kernel.wasm.sha256").write_text(f"{digest}  drishti_kernel.wasm\n", encoding="utf-8", newline="\n")
    (KERNEL / "kernel.abi.json").write_text(json.dumps(json.loads(abi), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"kernel.wasm {len(data)} bytes sha256 {digest}; memory {info['initialPages']}..{info['maximumPages']} pages; "
          f"sections {info['customSections']}")


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd == "check":
        f = Path(rest[0]) if rest else KERNEL / "drishti_kernel.wasm"
        _, info = check(f.read_bytes())
        print(f"{f}: passes; {info}")
        return
    if len(rest) != 2 or rest[0] != "--target-dir":
        raise SystemExit("name the target folder: --target-dir DIR")
    target = Path(rest[1]).resolve()
    if cmd == "build":
        write(cargo_build(RUST, target / "a"))
    elif cmd == "verify":
        built = cargo_build(RUST, target / "a").read_bytes()
        if built != (KERNEL / "drishti_kernel.wasm").read_bytes():
            raise SystemExit("kernel.wasm is not what its source builds")
        print("verified: the sources build the committed kernel.wasm")
    elif cmd == "twice":
        committed = (KERNEL / "drishti_kernel.wasm").read_bytes()
        hashes = []
        for k in ("one", "two"):
            src = target / f"src-{k}" / "rust"
            if src.parent.exists():
                shutil.rmtree(src.parent)
            shutil.copytree(RUST, src, ignore=shutil.ignore_patterns("target", "dist", "node_modules"))
            shutil.copy(RUST.parent / "LICENSE", src.parent / "LICENSE")
            hashes.append(hashlib.sha256(cargo_build(src, target / f"build-{k}").read_bytes()).hexdigest())
        want = hashlib.sha256(committed).hexdigest()
        print(f"folder one {hashes[0]}\nfolder two {hashes[1]}\ncommitted  {want}")
        if not (hashes[0] == hashes[1] == want):
            raise SystemExit("the bytes differ between folders: not reproducible")
        print("reproducible: two folders give the committed bytes")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
