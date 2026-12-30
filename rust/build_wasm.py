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
    env.pop("RUSTUP_TOOLCHAIN", None)  # the pin in rust-toolchain.toml decides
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


def check(data):
    """The static rules of FD-1 section 2 and FD-2b section 4; returns the drishti.abi JSON. Raises SystemExit with the reason."""
    def fail(why):
        raise SystemExit(f"kernel.wasm refused: {why}")
    if data[:8] != b"\0asm\x01\0\0\0":
        fail("not a WebAssembly 1 module")
    i, abi, exports, memories, customs = 8, None, [], [], []
    while i < len(data):
        sid = data[i]
        size, j = leb(data, i + 1)
        end = j + size
        if sid == 0:
            cname, k = name(data, j)
            customs.append(cname)
            if cname == "drishti.abi":
                if abi is not None:
                    fail("two drishti.abi sections")
                abi = data[k:end]
        elif sid == 2:
            count, _ = leb(data, j)
            if count:
                fail(f"it has {count} imports")
        elif sid == 8:
            fail("it has a start section")
        elif sid == 5:
            count, k = leb(data, j)
            for _ in range(count):
                flags, k = leb(data, k)
                lo, k = leb(data, k)
                hi = None
                if flags & 1:
                    hi, k = leb(data, k)
                if flags & 2:
                    fail("its memory is shared")
                memories.append((lo, hi))
        elif sid == 7:
            count, k = leb(data, j)
            for _ in range(count):
                ename, k = name(data, k)
                k += 1
                _, k = leb(data, k)
                exports.append(ename)
        i = end
    if len(memories) != 1:
        fail(f"it has {len(memories)} memories")
    lo, hi = memories[0]
    if hi is None:
        fail("its memory has no declared maximum")
    if hi * PAGE > MAX_MEMORY:
        fail(f"its declared maximum {hi * PAGE} bytes is above {MAX_MEMORY}")
    missing = EXPORTS - set(exports)
    foreign = set(exports) - EXPORTS - TOLERATED
    if missing or foreign:
        fail(f"exports missing {sorted(missing)} or foreign {sorted(foreign)}")
    if abi is None:
        fail("no drishti.abi section")
    doc = json.loads(abi.decode("utf-8"))
    if doc.get("abi") != 1 or not doc.get("functions"):
        fail("drishti.abi is not ABI 1 or names no function")
    return abi.decode("utf-8"), {"initialPages": lo, "maximumPages": hi, "customSections": customs, "exports": exports}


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
