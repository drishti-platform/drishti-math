// Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
// Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
//
// A small Node host for ABI 1 (FD-1 section 3): loads kernel.wasm with an empty import object, writes request blocks, reads response
// blocks, frees every block it or the file allocated. No package is needed (Node's own WebAssembly, fs and crypto).

import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

export const MAGIC = 0x31425244;
const TYPES = { 'f64[]': 1, 'i64[]': 2, 'i32[]': 3, 'u32[]': 4, 'bool[]': 5, 'f64[][]': 6, number: 16, integer: 17, boolean: 18 };
const NAMES = Object.fromEntries(Object.entries(TYPES).map(([k, v]) => [v, k]));
const ELEMENT = { 1: 8, 2: 8, 3: 4, 4: 4, 5: 1, 6: 8 };

/** Loads a kernel file: refuses imports, reads drishti.abi, instantiates with an empty import object. */
export async function loadKernel(path) {
  const bytes = readFileSync(path);
  const module = await WebAssembly.compile(bytes);
  const imports = WebAssembly.Module.imports(module);
  if (imports.length) throw new Error(`the kernel file has ${imports.length} imports`);
  const sections = WebAssembly.Module.customSections(module, 'drishti.abi');
  if (sections.length !== 1) throw new Error('the kernel file has no single drishti.abi section');
  const abi = JSON.parse(new TextDecoder().decode(sections[0]));
  const instance = await WebAssembly.instantiate(module, {});
  return new Kernel(instance, abi, createHash('sha256').update(bytes).digest('hex'));
}

export class Kernel {
  constructor(instance, abi, sha256) {
    this.x = instance.exports;
    this.abi = abi;
    this.sha256 = sha256;
    this.index = new Map(abi.functions.map((f, i) => [f.name, i]));
  }

  get memoryBytes() { return this.x.memory.buffer.byteLength; }

  alloc(len) {
    const p = this.x.dr_alloc(len, 8);
    if (p === 0) throw new Error(`dr_alloc(${len}) gave no memory`);
    return p >>> 0;
  }

  free(ptr, len) { if (ptr) this.x.dr_free(ptr, len, 8); }

  /** Copies bytes into a block of the memory that stays until freed; returns {ptr, len}. */
  put(bytes) {
    if (bytes.byteLength === 0) return { ptr: 0, len: 0 };
    const ptr = this.alloc(bytes.byteLength);
    new Uint8Array(this.x.memory.buffer, ptr, bytes.byteLength).set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
    return { ptr, len: bytes.byteLength };
  }

  /**
   * Calls a function by name. Arguments follow the function's `in` list: arrays as {values, validity?} (values a typed array or an
   * array; a resident block as {ptr, length}), matrices as {values, rows, width}, numbers, integers (number or BigInt), booleans.
   * Returns {status, message, items} with arrays copied out (Float64Array, BigInt64Array, Uint32Array, Uint8Array).
   */
  call(name, args) {
    const f = this.index.get(name);
    if (f === undefined) throw new Error(`no function ${name}`);
    return this.callIndex(f, args, this.abi.functions[f].in.map((i) => i.type));
  }

  callIndex(f, args, types) {
    const owned = [];
    const descs = [];
    try {
      types.forEach((type, i) => {
        const code = TYPES[type];
        const a = args[i];
        const d = { code, hasValidity: 0, length: 0, width: 0, values: 0, validity: 0, scalar: 0n };
        if (code === 16) d.scalar = new BigUint64Array(new Float64Array([a]).buffer)[0];
        else if (code === 17) d.scalar = BigInt.asUintN(64, BigInt(a));
        else if (code === 18) d.scalar = a ? 1n : 0n;
        else {
          let bytes;
          if (a.ptr !== undefined) {
            d.values = a.ptr; d.length = a.length; d.width = a.width ?? 0;
          } else {
            const v = a.values;
            if (code === 1 || code === 6) bytes = v instanceof Float64Array ? v : Float64Array.from(v);
            else if (code === 2) bytes = v instanceof BigInt64Array ? v : BigInt64Array.from(v, BigInt);
            else if (code === 3) bytes = v instanceof Int32Array ? v : Int32Array.from(v);
            else if (code === 4) bytes = v instanceof Uint32Array ? v : Uint32Array.from(v);
            else bytes = v instanceof Uint8Array ? v : Uint8Array.from(v);
            const b = this.put(bytes);
            if (b.ptr) owned.push(b);
            d.values = b.ptr;
            d.length = code === 6 ? a.rows : bytes.length;
            d.width = code === 6 ? a.width : 0;
          }
          if (a.validity) {
            const vb = this.put(a.validity instanceof Uint8Array ? a.validity : Uint8Array.from(a.validity));
            if (vb.ptr) owned.push(vb);
            d.hasValidity = 1; d.validity = vb.ptr;
          }
        }
        descs.push(d);
      });
      const len = 32 + 32 * descs.length;
      const req = this.alloc(len);
      owned.push({ ptr: req, len });
      const dv = new DataView(this.x.memory.buffer);
      for (let k = 0; k < len; k++) dv.setUint8(req + k, 0);
      dv.setUint32(req, MAGIC, true);
      dv.setUint32(req + 8, len, true);
      dv.setUint32(req + 12, descs.length, true);
      descs.forEach((d, i) => {
        const o = req + 32 + 32 * i;
        dv.setUint8(o, d.code); dv.setUint8(o + 1, d.hasValidity);
        dv.setUint32(o + 4, d.length, true); dv.setUint32(o + 8, d.width, true);
        dv.setUint32(o + 12, d.values, true); dv.setUint32(o + 16, d.validity, true);
        dv.setBigUint64(o + 24, d.scalar, true);
      });
      const at = this.x.dr_call(f, req, len) >>> 0;
      if (at === 0) return { status: 2, message: 'no memory for the response block', items: [] };
      const out = this.read(at);
      this.free(at, out.totalLen);
      delete out.totalLen;
      return out;
    } finally {
      for (const b of owned) this.free(b.ptr, b.len);
    }
  }

  read(at) {
    const buf = this.x.memory.buffer;
    const dv = new DataView(buf);
    if (dv.getUint32(at, true) !== MAGIC) throw new Error('the kernel answered a malformed block');
    const status = dv.getUint32(at + 4, true);
    const totalLen = dv.getUint32(at + 8, true);
    const n = dv.getUint32(at + 12, true);
    const moff = dv.getUint32(at + 16, true);
    const mlen = dv.getUint32(at + 20, true);
    if (at + totalLen > buf.byteLength || n > 64 || 32 + 32 * n > totalLen) throw new Error('the kernel answered a block outside its memory');
    const inside = (off, len) => len === 0 || (off >= at + 32 + 32 * n && off + len <= at + totalLen);
    if (!inside(moff, mlen)) throw new Error('the kernel answered a message outside its block');
    const message = mlen ? new TextDecoder().decode(new Uint8Array(buf, moff, mlen)) : '';
    const items = [];
    for (let i = 0; i < n; i++) {
      const o = at + 32 + 32 * i;
      const code = dv.getUint8(o);
      const length = dv.getUint32(o + 4, true);
      const width = dv.getUint32(o + 8, true);
      const off = dv.getUint32(o + 12, true);
      const count = code === 6 ? length * width : length;
      const byteLen = count * (ELEMENT[code] ?? 0);
      if (!inside(off, byteLen)) throw new Error(`item ${i} of the answer lies outside its block`);
      const bytes = buf.slice(off, off + byteLen);
      if (code === 1) items.push(new Float64Array(bytes));
      else if (code === 2) items.push(new BigInt64Array(bytes));
      else if (code === 3) items.push(new Int32Array(bytes));
      else if (code === 4) items.push(new Uint32Array(bytes));
      else if (code === 5) items.push(new Uint8Array(bytes));
      else if (code === 6) items.push({ values: new Float64Array(bytes), rows: length, width });
      else if (code === 16) items.push(dv.getFloat64(o + 24, true));
      else if (code === 17) items.push(dv.getBigInt64(o + 24, true));
      else if (code === 18) items.push(dv.getBigUint64(o + 24, true) !== 0n);
      else throw new Error(`the kernel answered the unknown type ${code}`);
      void NAMES;
    }
    return { status, message, items, totalLen };
  }
}

// ---- the encoding of kernel.bits.json and of the Java vector files: doubles as 16 hex digits of their bits

const f64 = new Float64Array(1);
const u64 = new BigUint64Array(f64.buffer);

export function hex(x) { f64[0] = x; return u64[0].toString(16).padStart(16, '0'); }
export function unhex(h) { u64[0] = BigInt('0x' + h); return f64[0]; }

/** The shared input generator of the Java vector writer (SplitMix64, then (u - 0.4) * 2^((z & 63) - 32)). */
export function gen(seed, n) {
  const out = new Float64Array(n);
  let s = BigInt.asUintN(64, BigInt(seed));
  const M = (1n << 64n) - 1n;
  for (let i = 0; i < n; i++) {
    s = (s + 0x9E3779B97F4A7C15n) & M;
    let z = s;
    z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & M;
    z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & M;
    z ^= z >> 31n;
    const u = Number(z >> 11n) / 2 ** 53;
    const e = Number(z & 63n) - 32;
    out[i] = (u - 0.4) * 2 ** e;
  }
  return out;
}

export function doubles(v) {
  if (Array.isArray(v)) return Float64Array.from(v, unhex);
  return gen(v.seed, v.n);
}

export function hexBytes(s) {
  const out = new Uint8Array(s.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(s.substr(2 * i, 2), 16);
  return out;
}

export function bytesHex(b) { return Array.from(b, (x) => x.toString(16).padStart(2, '0')).join(''); }

/** An Arrow-layout bitmap of n rows to one byte per row. */
export function bitmapToBools(bits, n) {
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = (bits[i >> 3] >> (i & 7)) & 1;
  return out;
}

export function boolsToBitmap(b) {
  const out = new Uint8Array(Math.ceil(b.length / 8));
  b.forEach((v, i) => { if (v) out[i >> 3] |= 1 << (i & 7); });
  return out;
}
