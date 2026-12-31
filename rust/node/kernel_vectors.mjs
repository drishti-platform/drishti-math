// Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
// Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
//
// The committed kernel file in Node (FD-1 section 7 as amended by GF0; FD-2b section 9, tiers 1 and 2):
//   node rust/node/kernel_vectors.mjs            check: (a) the Java-written vectors (rust/vectors) through the file, bit for bit;
//                                                (a2) the Java-written AN-K vectors (rust/vectors/kernel), bit for bit;
//                                                (b) dist/kernel.bits.json against a fresh run of the file, bit for bit;
//                                                (c) resident use: 10 000 calls leave the memory size unchanged after the first 100;
//                                                (d) an allocation the memory cannot hold is status 2, never a trap
//   node rust/node/kernel_vectors.mjs --write    write dist/kernel.bits.json from the file (Node is the only writer of bits)

import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadKernel, hex, unhex, doubles, hexBytes, bytesHex, bitmapToBools } from './kernel.mjs';

const RUST = join(dirname(fileURLToPath(import.meta.url)), '..');
const VECTORS = join(RUST, 'vectors');
const S7 = join(RUST, '..', 'java/math-core/src/test/resources/tables/s7.jsonl');
const BITS = join(RUST, 'dist', 'kernel.bits.json');

const rows = (file) => readFileSync(file, 'utf8').split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
let failures = 0;
let checked = 0;
function fail(what) { failures++; if (failures <= 20) console.error('FAIL ' + what); }
function sameBits(want, got, what) {
  checked++;
  if (Number.isNaN(want) ? !Number.isNaN(got) : hex(want) !== hex(got)) fail(`${what}: expected ${want}, got ${got}`);
}
function sameArray(want, got, what) {
  if (want.length !== got.length) return fail(`${what}: ${want.length} values expected, ${got.length} given`);
  for (let i = 0; i < want.length; i++) sameBits(want[i], got[i], `${what}[${i}]`);
}
function expectOk(r, what) { if (r.status !== 0) { fail(`${what}: status ${r.status} ${r.message}`); return false; } return true; }

const k = await loadKernel(join(RUST, 'dist', 'drishti_kernel.wasm'));
const committed = readFileSync(join(RUST, 'dist', 'drishti_kernel.wasm.sha256'), 'utf8').split(/\s+/)[0];
if (k.sha256 !== committed) fail(`kernel.wasm is ${k.sha256}, kernel.wasm.sha256 says ${committed}`);

// ---------- the cases of kernel.bits.json: inputs given by the Java vector files and the s7 tables

const f64arg = (values, validity) => ({ values, validity });
function cases() {
  const out = [];
  for (const r of rows(join(VECTORS, 'reduce.bits.jsonl'))) {
    if (r.fn === 'sum') out.push({ fn: 'sum', args: [{ values: r.x }] });
    else out.push({ fn: 'dot', args: [{ values: r.x }, { values: r.y }] });
  }
  const q = rows(join(VECTORS, 'quantiles.bits.jsonl'));
  const data = q.filter((r) => r.data !== undefined);
  for (const r of q.filter((r) => r.of !== undefined)) {
    if (data[r.of].x.length > 10 && data[r.of].name !== '1 to 100') continue; // the file stays small; tier 2 covers every set
    out.push({ fn: 'quantiles', args: [{ values: data[r.of].x }, { values: r.p }, String(Number(r.rule.slice(1)))] });
  }
  for (const r of rows(join(VECTORS, 'histogram.bits.jsonl'))) {
    out.push({ fn: 'histogram', args: [{ values: r.x }, String(r.bins), r.lo, r.hi] });
  }
  for (const r of rows(join(VECTORS, 'group_sum.bits.jsonl'))) {
    const n = Array.isArray(r.values) ? r.values.length : r.values.n;
    out.push({ fn: 'group_agg', args: [
      { values: r.keys, validity: r.key_validity }, String(r.groups), { values: r.values, validity: r.value_validity },
      r.weights ? { values: r.weights, validity: r.weight_validity } : { values: [] },
      { values: r.mask ? bytesHex(bitmapToBools(hexBytes(r.mask), n)) : '' }, r.weights ? '6' : '1'] });
  }
  for (const r of rows(join(VECTORS, 'filter.jsonl'))) {
    const v = { values: r.values, validity: r.validity };
    for (const [key] of Object.entries(r)) {
      const [op, x] = key.split(' ');
      const code = ['lt', 'le', 'gt', 'ge', 'eq', 'ne'].indexOf(op);
      if (code >= 0 && x && x.length === 16 && (r.n <= 9 || code === 0 || code === 5)) out.push({ fn: 'mask_compare', args: [v, String(code), x] });
    }
    out.push({ fn: 'mask_between', args: [v, hex(-1), hex(1)] });
    out.push({ fn: 'mask_in', args: [{ values: r.keys, validity: r.key_validity }, { values: [4, 1, 4] }] });
  }
  for (const r of rows(join(VECTORS, 'positions.bits.jsonl'))) {
    if (r.columns.length > 129) continue;
    const width = r.columns[0].length;
    const block = { values: r.columns.flat(), rows: r.columns.length, width };
    out.push({ fn: 'matrix_total', args: [block] });
    out.push({ fn: 'matrix_scaled', args: [block, { values: r.scale }] });
    out.push({ fn: 'matrix_kept', args: [block, { values: bytesHex(bitmapToBools(hexBytes(r.keep), r.columns.length)) }] });
    out.push({ fn: 'wsum', args: [{ values: r.columns[0] }, { values: r.columns[1] }, { values: '' }] });
  }
  const s7 = [...rows(S7).filter((r) => r.k === 'age' || (r.k === 'var' && r.n === 97)), ...rows(join(VECTORS, 's7-additions.jsonl'))];
  for (const r of s7) {
    if (r.k === 'var' && r.pnl.length > 200) continue;
    if (r.k === 'var') out.push({ fn: 'tail', args: [{ values: r.pnl.map(hex) }, hex(r.c)] });
    if (r.k === 'wvar') out.push({ fn: 'weighted_tail', args: [{ values: r.pnl.map(hex) }, { values: r.w.map(hex) }, hex(r.c)] });
    if (r.k === 'age') out.push({ fn: 'age_weights', args: [String(r.n), hex(r.lam)] });
    if (r.k === 'comp') {
      const block = [];
      for (let j = 0; j < r.m; j++) for (let i = 0; i < r.n; i++) block.push(hex(r.p[i * r.m + j]));
      out.push({ fn: 'component_tail', args: [{ values: block, rows: r.m, width: r.n }, hex(r.c)] });
    }
  }
  // refusals and edges through the blocks
  out.push({ fn: 'quantiles', args: [{ values: [] }, { values: [hex(0.5)] }, '7'] });
  out.push({ fn: 'quantiles', args: [{ values: [hex(1)] }, { values: [hex(0.5)] }, '10'] });
  out.push({ fn: 'histogram', args: [{ values: [hex(1)] }, String(2 ** 21), hex(0), hex(1)] });
  out.push({ fn: 'group_agg', args: [{ values: [] }, String(2 ** 21), { values: [] }, { values: [] }, { values: '' }, '1'] });
  out.push(...anCases());
  out.push({ fn: 'mask_compare', args: [{ values: [hex(1)] }, '9', hex(0)] });
  out.push({ fn: 'matrix_total', args: [{ values: [], rows: 0, width: 4 }] });
  out.push({ fn: 'age_weights', args: ['-1', hex(0.5)] });
  return out;
}

// small hand-made cases of the analytics functions (the Java-written AN-K vectors are run in tier 2 below when present)
function anCases() {
  const H = (a) => a.map(hex);
  const x = H([3, -1, 2, Number.NaN, -0, 0, 7.5, 2]);
  const xv = 'bf'; // row 6 missing
  const e = { values: [] };
  const eb = { values: '' };
  const order = (kinds, flags, slots, mask = '') => {
    const a = [{ values: kinds }, String(flags)];
    for (let s = 0; s < 4; s++) {
      const slot = [e, e, e];
      if (slots[s]) slot[slots[s][0]] = slots[s][1];
      a.push(...slot);
    }
    a.push({ values: mask });
    return a;
  };
  // join key slots: [kind, column] per key (1 f64, 2 i64, 3 u32), left then right, each kind in its place of the slot
  const slots = (keys) => {
    const a = [];
    for (let s = 0; s < 4; s++) {
      const slot = [e, e, e];
      if (keys[s]) slot[keys[s][0] - 1] = keys[s][1];
      a.push(...slot);
    }
    return a;
  };
  const kindsOf = (keys) => ({ values: keys.map((k) => k[0]) });
  const join = (how, cap, left, right) => [String(how), String(cap), kindsOf(left), kindsOf(right), ...slots(left), ...slots(right)];
  // as-of: [on kind, on column] a side (1 f64, 2 i64), the tolerance as hex bits, then the by keys as for a join
  const on = ([kind, column]) => (kind === '2' ? [kind, e, column] : [kind, column, e]);
  const asof = (l, r, tolerance, left, right) => [...on(l), ...on(r), tolerance, kindsOf(left), kindsOf(right), ...slots(left), ...slots(right)];
  const codes = [1, 0, 2, 0, 1, 1, 2, 0];
  const out = [
    { fn: 'mask_present', args: [{ values: x, validity: xv }] },
    { fn: 'mask_and', args: [{ values: '0101010001' }, { values: '0001010100' }] },
    { fn: 'mask_or', args: [{ values: '0101010001' }, { values: '0001010100' }] },
    { fn: 'mask_not', args: [{ values: '0101010001' }] },
    { fn: 'mask_count', args: [{ values: '0101010001' }] },
    { fn: 'minmax', args: [{ values: x, validity: xv }, eb] },
    { fn: 'minmax', args: [{ values: H([0, -0, 4]) }, { values: '010100' }] },
    { fn: 'moments', args: [{ values: H([2, 4, 4, 4, 5, 5, 7, 9]) }, eb] },
    { fn: 'moments', args: [{ values: { seed: 11, n: 300 } }, eb] },
    { fn: 'key_combine', args: [{ values: codes }, { values: [3, 1, 0, 2, 3, 1, 0, 2], validity: 'ef' }, e, e, { values: [3, 4] }] },
    { fn: 'key_compact', args: [{ values: [70, 5, 70, 9, 5, 1000, 9], validity: '5f' }] },
    { fn: 'group_agg', args: [{ values: codes }, '3', { values: x, validity: xv }, e, eb, '5'] },
    { fn: 'group_agg', args: [{ values: codes }, '3', { values: x, validity: xv }, { values: H([1, 2, 3, 4, 5, 6, 7, 8]) }, eb, '6'] },
    { fn: 'group_agg', args: [{ values: codes }, '3', { values: x, validity: xv }, e, eb, '2'] },
    { fn: 'group_pivot', args: [{ values: codes }, '3', { values: [0, 1, 0, 1, 0, 1, 0, 1] }, '2', { values: x, validity: xv }, eb] },
    { fn: 'argsort', args: order([1], 0, [[0, { values: x, validity: xv }]]) },
    { fn: 'argsort', args: order([3, 1], 0b0110, [[2, { values: codes }], [0, { values: x, validity: xv }]], '0101010101010101') },
    { fn: 'argsort', args: order([2], 1, [[1, { values: ['5', '-9', '5', '0'] }]]) },
    { fn: 'topk', args: [...order([1], 1, [[0, { values: x, validity: xv }]]), '3'] },
    { fn: 'gather_f64', args: [{ values: x, validity: xv }, { values: [6, 0, 3, 3] }] },
    { fn: 'gather_i64', args: [{ values: ['5', '-9', '5', '0'] }, { values: [1, 3] }] },
    { fn: 'gather_u32', args: [{ values: codes }, { values: [7, 2] }] },
    { fn: 'matrix_group_sum', args: [{ values: { seed: 5, n: 7 * 129 }, rows: 7, width: 129 }, { values: [2, 0, 2, 1, 0, 2, 1], validity: '3f' }, '3'] },
    { fn: 'cumulate', args: [{ values: { seed: 6, n: 300 } }, '0', e, e] },
    { fn: 'cumulate', args: [{ values: x, validity: xv }, '1', { values: codes }, { values: [7, 6, 5, 4, 3, 2, 1, 0] }] },
    { fn: 'rolling', args: [{ values: { seed: 7, n: 300 } }, '129', '3', e, e] },
    { fn: 'rolling', args: [{ values: x, validity: xv }, '2', '2', { values: codes }, e] },
    { fn: 'lag_diff', args: [{ values: x, validity: xv }, '1', true, { values: codes }, e] },
    { fn: 'lag_diff', args: [{ values: x, validity: xv }, '2', false, e, e] },
    { fn: 'rank', args: [{ values: H([10, 20, 10, 30, 20, 10]) }, false, '4', e] },
    { fn: 'rank', args: [{ values: x, validity: xv }, true, '2', { values: codes }] },
    { fn: 'join_pairs', args: join(0, 0, [[3, { values: [1, 2, 2, 7, 1], validity: '17' }]], [[3, { values: [2, 1, 2, 9] }]]) },
    { fn: 'join_pairs', args: join(1, 0, [[3, { values: [1, 2, 2, 7, 1], validity: '17' }]], [[3, { values: [2, 1, 2, 9] }]]) },
    { fn: 'join_pairs', args: join(0, 0, [[1, { values: H([0, 1.5, Number.NaN]) }], [2, { values: ['5', '6', '7'] }]],
      [[1, { values: H([1.5, -0, Number.NaN]) }], [2, { values: ['6', '5', '7'] }]]) },
    { fn: 'join_asof', args: asof(['2', { values: ['10', '20', '30', '40'] }], ['2', { values: ['8', '12', '19', '39'] }], hex(5),
      [[3, { values: [0, 1, 0, 1] }]], [[3, { values: [0, 0, 1, 0] }]]) },
    { fn: 'join_asof', args: asof(['1', { values: H([1, 2.5, 9]) }], ['1', { values: H([2, 3]) }], hex(Infinity), [], []) },
    // refusals in words
    { fn: 'join_pairs', args: join(0, 2, [[3, { values: [1, 2, 2, 7, 1], validity: '17' }]], [[3, { values: [2, 1, 2, 9] }]]) },
    { fn: 'join_pairs', args: join(0, 0, [[3, { values: [1] }]], [[1, { values: H([1]) }]]) },
    { fn: 'join_asof', args: asof(['1', { values: H([2, 1]) }], ['1', { values: H([1]) }], hex(Infinity), [], []) },
    { fn: 'argsort', args: order([5], 0, []) },
    { fn: 'rolling', args: [{ values: H([1, 2]) }, '3', '0', e, e] },
    { fn: 'key_combine', args: [{ values: [70000] }, { values: [70000] }, e, e, { values: [70000, 70000] }] },
    { fn: 'mask_and', args: [{ values: '01' }, { values: '0100' }] },
  ];
  return out;
}

// decode a case's arguments for the call, using the function's declared types
function decodeArgs(fn, args) {
  const types = k.abi.functions[k.index.get(fn)].in.map((i) => i.type);
  return types.map((t, i) => {
    const a = args[i];
    switch (t) {
      case 'f64[]': return f64arg(doubles(a.values), a.validity ? hexBytes(a.validity) : undefined);
      case 'u32[]': return { values: Uint32Array.from(a.values), validity: a.validity ? hexBytes(a.validity) : undefined };
      case 'i64[]': return { values: BigInt64Array.from(a.values, (x) => BigInt(x)), validity: a.validity ? hexBytes(a.validity) : undefined };
      case 'bool[]': return { values: hexBytes(a.values), validity: a.validity ? hexBytes(a.validity) : undefined };
      case 'f64[][]': return { values: doubles(a.values), rows: a.rows, width: a.width };
      case 'number': return unhex(a);
      case 'integer': return BigInt(a);
      case 'boolean': return a;
      default: throw new Error(`type ${t}`);
    }
  });
}

function encodeItems(fn, items) {
  const types = k.abi.functions[k.index.get(fn)].out.map((o) => o.type);
  return items.map((v, i) => {
    switch (types[i]) {
      case 'f64[]': return Array.from(v, hex);
      case 'i64[]': return Array.from(v, String);
      case 'u32[]': return Array.from(v);
      case 'bool[]': return bytesHex(v);
      case 'f64[][]': return { values: Array.from(v.values, hex), rows: v.rows, width: v.width };
      case 'number': return hex(v);
      case 'integer': return String(v);
      case 'boolean': return v;
      default: throw new Error(`type ${types[i]}`);
    }
  });
}

function run(c) {
  const r = k.call(c.fn, decodeArgs(c.fn, c.args));
  return { status: r.status, message: r.message, items: encodeItems(c.fn, r.items) };
}

if (process.argv.includes('--write')) {
  const all = cases().map((c) => ({ ...c, ...run(c) }));
  const doc = { abi: 1, wasm: k.sha256, writtenBy: 'node rust/node/kernel_vectors.mjs --write', functions: k.abi.functions.map((f) => f.name), cases: all };
  writeFileSync(BITS, JSON.stringify(doc) + '\n');
  const missing = k.abi.functions.map((f) => f.name).filter((n) => !all.some((c) => c.fn === n && c.status === 0));
  console.log(`wrote ${all.length} cases to dist/kernel.bits.json` + (missing.length ? `; functions without an answered case: ${missing}` : ''));
  if (missing.length) process.exit(1);
  process.exit(0);
}

// ---------- (a) the Java-written vectors through the file
for (const r of rows(join(VECTORS, 'reduce.bits.jsonl'))) {
  const res = r.fn === 'sum' ? k.call('sum', [{ values: doubles(r.x) }]) : k.call('dot', [{ values: doubles(r.x) }, { values: doubles(r.y) }]);
  if (expectOk(res, `V1 ${r.fn} ${r.name}`)) sameBits(unhex(r.expect), res.items[0], `V1 ${r.fn} ${r.name}`);
}
{
  const q = rows(join(VECTORS, 'quantiles.bits.jsonl'));
  const data = q.filter((r) => r.data !== undefined).map((r) => doubles(r.x));
  for (const r of q.filter((r) => r.of !== undefined)) {
    const res = k.call('quantiles', [{ values: data[r.of] }, { values: doubles(r.p) }, BigInt(r.rule.slice(1))]);
    if (expectOk(res, `V2 ${r.of} ${r.rule}`)) sameArray(doubles(r.quantiles), res.items[0], `V2 data ${r.of} ${r.rule}`);
  }
}
for (const r of rows(join(VECTORS, 'histogram.bits.jsonl'))) {
  const res = k.call('histogram', [{ values: doubles(r.x) }, BigInt(r.bins), unhex(r.lo), unhex(r.hi)]);
  if (r.refused !== undefined) { checked++; if (res.status !== 4 || res.message !== r.refused) fail(`V3 ${r.name}: ${res.status} ${res.message}`); continue; }
  if (!expectOk(res, `V3 ${r.name}`)) continue;
  sameArray(doubles(r.edges), res.items[0], `V3 ${r.name} edges`);
  checked++;
  if (Array.from(res.items[1], Number).join() !== r.counts.join() || Number(res.items[2]) !== r.outside) fail(`V3 ${r.name} counts`);
}
for (const r of rows(join(VECTORS, 'group_sum.bits.jsonl'))) {
  const values = doubles(r.values);
  const n = values.length;
  const res = k.call('group_agg', [
    { values: Uint32Array.from(r.keys), validity: r.key_validity && hexBytes(r.key_validity) }, BigInt(r.groups),
    { values, validity: r.value_validity && hexBytes(r.value_validity) },
    r.weights ? { values: doubles(r.weights), validity: r.weight_validity && hexBytes(r.weight_validity) } : { values: new Float64Array(0) },
    { values: r.mask ? bitmapToBools(hexBytes(r.mask), n) : new Uint8Array(0) }, r.weights ? 6n : 1n]);
  if (r.refused !== undefined) { checked++; if (res.status !== 4 || res.message !== r.refused) fail(`V4 ${r.name}: ${res.message}`); continue; }
  if (!expectOk(res, `V4 ${r.name}`)) continue;
  sameArray(doubles(r.sums), res.items[0], `V4 ${r.name} sums`);
  checked++;
  if (Array.from(res.items[1], Number).join() !== r.counts.join()) fail(`V4 ${r.name} counts`);
}
for (const r of rows(join(VECTORS, 'filter.jsonl'))) {
  const v = { values: doubles(r.values), validity: hexBytes(r.validity) };
  const cmp = (key, res) => { checked++; if (res.status !== 0 || bytesHex(boolsBits(res.items[0])) !== r[key]) fail(`V5 n=${r.n} ${key}`); };
  for (const key of Object.keys(r)) {
    const [op, x] = key.split(' ');
    const code = ['lt', 'le', 'gt', 'ge', 'eq', 'ne'].indexOf(op);
    if (code >= 0 && x && x.length === 16) cmp(key, k.call('mask_compare', [v, BigInt(code), unhex(x)]));
  }
  cmp('between -1 1', k.call('mask_between', [v, -1, 1]));
  cmp('keys_in 4 1 4', k.call('mask_in', [{ values: Uint32Array.from(r.keys), validity: hexBytes(r.key_validity) }, { values: Uint32Array.from([4, 1, 4]) }]));
}
function boolsBits(b) {
  const out = new Uint8Array(Math.ceil(b.length / 8));
  b.forEach((v, i) => { if (v) out[i >> 3] |= 1 << (i & 7); });
  return out;
}
for (const r of rows(join(VECTORS, 'positions.bits.jsonl'))) {
  const width = r.columns[0].length;
  const block = { values: Float64Array.from(r.columns.flat(), unhex), rows: r.columns.length, width };
  const tot = k.call('matrix_total', [block]);
  if (expectOk(tot, `V6 ${r.name}`)) sameArray(doubles(r.total), tot.items[0], `V6 ${r.name} total`);
  const sc = k.call('matrix_scaled', [block, { values: doubles(r.scale) }]);
  if (expectOk(sc, `V6 ${r.name}`)) sameArray(doubles(r.scaled_total), sc.items[0], `V6 ${r.name} scaled`);
  const kp = k.call('matrix_kept', [block, { values: bitmapToBools(hexBytes(r.keep), r.columns.length) }]);
  if (expectOk(kp, `V6 ${r.name}`)) sameArray(doubles(r.kept_total), kp.items[0], `V6 ${r.name} kept`);
}
// ---------- (a2) the Java-written AN-K vectors (rust/vectors/kernel) through the file, bit for bit
{
  const dir = join(VECTORS, 'kernel');
  if (!existsSync(join(dir, 'SHA256SUMS'))) {
    fail('rust/vectors/kernel is not written yet (the Java generator GenK): tier 2 of the analytics functions did not run');
  } else {
    const E = new Float64Array(0);
    const NONE = new Uint8Array(0);
    const f64 = (x, vb) => ({ values: doubles(x), validity: vb ? hexBytes(vb) : undefined });
    const u32 = (x, vb) => ({ values: Uint32Array.from(x), validity: vb ? hexBytes(vb) : undefined });
    const i64 = (x, vb) => ({ values: BigInt64Array.from(x, (v) => BigInt(v)), validity: vb ? hexBytes(vb) : undefined });
    const boolsOf = (vb, n) => ({ values: vb ? bitmapToBools(hexBytes(vb), n) : NONE });
    const bitsOf = (b) => bytesHex(Uint8Array.from((function* () { for (let i = 0; i < Math.ceil(b.length / 8); i++) { let x = 0; for (let q = 0; q < 8 && 8 * i + q < b.length; q++) if (b[8 * i + q]) x |= 1 << q; yield x; } })()));
    const len = (x) => (Array.isArray(x) ? x.length : x.n);
    const sameInts = (want, got, what) => { checked++; if (Array.from(got, Number).join() !== want.map(Number).join()) fail(`${what}: ${Array.from(got).slice(0, 8)} vs ${want.slice(0, 8)}`); };
    const samePresent = (want, got, what) => { checked++; if (bitsOf(got) !== want) fail(`${what}: present flags`); };
    const someWhere = (want, got, present, what) => { for (let i = 0; i < want.length; i++) if (present[i]) sameBits(want[i], got[i], `${what}[${i}]`); };
    const orderArgs = (keys, mask) => {
      const n = len(keys[0].values);
      const kinds = keys.map((k) => ({ f64: 1, i64: 2, u32: 3 })[k.kind]);
      let flags = 0n;
      keys.forEach((k, s) => { if (k.descending) flags |= 1n << BigInt(2 * s); if (k.nulls_first) flags |= 1n << BigInt(2 * s + 1); });
      const a = [{ values: Uint32Array.from(kinds) }, flags];
      for (let s = 0; s < 4; s++) {
        const k = keys[s];
        a.push(k && k.kind === 'f64' ? f64(k.values, k.validity) : { values: E });
        a.push(k && k.kind === 'i64' ? i64(k.values, k.validity) : { values: new BigInt64Array(0) });
        a.push(k && k.kind === 'u32' ? u32(k.values, k.validity) : { values: new Uint32Array(0) });
      }
      a.push(boolsOf(mask, n));
      return a;
    };
    const files = ['moments.bits.jsonl', 'group.bits.jsonl', 'order.bits.jsonl', 'rank.bits.jsonl', 'keys.jsonl', 'window.bits.jsonl', 'refusals.jsonl'];
    let rowsRun = 0;
    for (const file of files) {
      for (const r of rows(join(dir, file))) {
        const i = r.in;
        const e = r.expect;
        const what = `AN-K ${r.fn} ${r.name}`;
        const n = i.x !== undefined ? len(i.x) : 0;
        const window = (fn, extra) => k.call(fn, [f64(i.x, i.validity), ...extra, i.partition ? { values: Uint32Array.from(i.partition) } : { values: new Uint32Array(0) }, i.order ? { values: Uint32Array.from(i.order) } : { values: new Uint32Array(0) }]);
        let res;
        switch (r.fn) {
          case 'moments': res = k.call('moments', [f64(i.x, i.validity), boolsOf(i.mask, n)]); break;
          case 'minmax': res = k.call('minmax', [f64(i.x, i.validity), i.mask_rows !== undefined ? { values: bitmapToBools(hexBytes(i.mask), i.mask_rows) } : boolsOf(i.mask, n)]); break;
          case 'group_agg': res = k.call('group_agg', [u32(i.keys, i.key_validity), BigInt(i.groups), f64(i.x, i.validity), i.w ? f64(i.w, i.w_validity) : { values: E }, boolsOf(i.mask, n), BigInt(i.agg)]); break;
          case 'group_pivot': res = k.call('group_pivot', [u32(i.row_keys, i.row_validity), BigInt(i.rows), u32(i.column_keys), BigInt(i.columns), f64(i.x, i.validity), boolsOf(i.mask, n)]); break;
          case 'matrix_group_sum': res = k.call('matrix_group_sum', [{ values: doubles(i.block.values), rows: i.block.rows, width: i.block.width }, u32(i.codes, i.code_validity), BigInt(i.groups)]); break;
          case 'argsort': res = k.call('argsort', orderArgs(i.keys, i.mask)); break;
          case 'topk': res = k.call('topk', [...orderArgs(i.keys, i.mask), BigInt(i.k)]); break;
          case 'rank': res = k.call('rank', [f64(i.x, i.validity), !!i.descending, BigInt(i.method ?? 0), i.partition ? { values: Uint32Array.from(i.partition) } : { values: new Uint32Array(0) }]); break;
          case 'key_combine': {
            const cols = i.columns.map((c, j) => u32(c, i.validity ? i.validity[j] : undefined));
            if (cols.length > 4) { res = k.call('key_combine', [cols[0], cols[1], cols[2], cols[3], { values: Uint32Array.from(i.sizes) }]); break; }
            while (cols.length < 4) cols.push({ values: new Uint32Array(0) });
            res = k.call('key_combine', [...cols, { values: Uint32Array.from(i.sizes) }]);
            break;
          }
          case 'key_compact': res = k.call('key_compact', [u32(i.codes, i.validity)]); break;
          case 'gather_f64': res = k.call('gather_f64', [f64(i.x, i.validity), { values: Uint32Array.from(i.index) }]); break;
          case 'gather_i64': res = k.call('gather_i64', [i64(i.x, i.validity), { values: Uint32Array.from(i.index) }]); break;
          case 'gather_u32': res = k.call('gather_u32', [u32(i.x, i.validity), { values: Uint32Array.from(i.index) }]); break;
          case 'cumulate': res = window('cumulate', [BigInt(i.op)]); break;
          case 'rolling': res = window('rolling', [BigInt(i.window), BigInt(i.op)]); break;
          case 'lag_diff': res = window('lag_diff', [BigInt(i.lag), i.diff !== false]); break;
          default: fail(`${what}: no mapping`); continue;
        }
        rowsRun++;
        if (r.refused !== undefined) {
          // at the ABI, five code columns cannot be named: the wrapper refuses the sizes in its own words
          const words = r.fn === 'key_combine' && i.columns.length > 4 ? 'sizes names the 1 to 4 code columns used: 5' : r.refused;
          checked++;
          if (res.status !== 4 || res.message !== words) fail(`${what}: status ${res.status} "${res.message}"`);
          continue;
        }
        if (!expectOk(res, what)) continue;
        const it = res.items;
        switch (r.fn) {
          case 'moments':
            sameInts([e.count], [it[0]], what);
            ['mean', 'min', 'max', 'var_sample', 'var_population'].forEach((key, j) => sameBits(unhex(e[key]), it[j + 1], `${what} ${key}`));
            break;
          case 'minmax': sameBits(unhex(e.min), it[0], what); sameBits(unhex(e.max), it[1], what); sameInts([e.count], [it[2]], what); break;
          case 'group_agg': sameArray(doubles(e.values), it[0], what); sameInts(e.counts, it[1], what); break;
          case 'group_pivot': sameArray(doubles(e.sums), it[0].values, what); sameInts(e.counts, it[1], what); break;
          case 'matrix_group_sum': sameArray(doubles(e.values), it[0].values, what); break;
          case 'argsort': case 'topk': sameInts(e.index, it[0], what); break;
          case 'key_combine': sameInts(e.codes, it[0], what); samePresent(e.present, it[1], what); break;
          case 'key_compact': sameInts(e.codes, it[0], what); samePresent(e.present, it[1], what); sameInts(e.first_rows, it[2], what); break;
          case 'gather_i64': case 'gather_u32': sameInts(e.values, it[0], what); samePresent(e.present, it[1], what); break;
          default: samePresent(e.present, it[1], what); someWhere(doubles(e.values), it[0], it[1], what);
        }
      }
    }
    console.log(`AN-K vectors: ${rowsRun} rows through the file`);
  }
}
const javaChecked = checked;

// ---------- (b) kernel.bits.json against a fresh run
const doc = JSON.parse(readFileSync(BITS, 'utf8'));
if (doc.wasm !== k.sha256) fail(`kernel.bits.json was written by ${doc.wasm}, the file is ${k.sha256}: write it again`);
for (const c of doc.cases) {
  const got = run(c);
  checked++;
  if (JSON.stringify([got.status, got.message, got.items]) !== JSON.stringify([c.status, c.message, c.items])) fail(`bits ${c.fn} ${JSON.stringify(c.args).slice(0, 80)}`);
}
for (const f of k.abi.functions) if (!doc.cases.some((c) => c.fn === f.name && c.status === 0)) fail(`kernel.bits.json has no answered case of ${f.name}`);

// ---------- (c) resident use: one column put once, 10 000 calls, every block freed
{
  const col = k.put(doubles({ seed: 7, n: 100000 }));
  const codes = k.put(Uint32Array.from({ length: 100000 }, (_, i) => (i * 7919) % 1000));
  let after100 = 0;
  for (let i = 1; i <= 10000; i++) {
    const res = i % 3 === 0
      ? k.call('quantiles', [{ ptr: col.ptr, length: 100000 }, { values: [0.01, 0.5, 0.99] }, 7n])
      : i % 3 === 1
        ? k.call('sum', [{ ptr: col.ptr, length: 100000 }])
        : k.call('group_agg', [{ ptr: codes.ptr, length: 100000 }, 1000n, { ptr: col.ptr, length: 100000 }, { values: [] }, { values: [] }, 1n]);
    if (res.status !== 0) { fail(`resident call ${i}: ${res.message}`); break; }
    if (i === 100) after100 = k.memoryBytes;
  }
  checked++;
  if (k.memoryBytes !== after100) fail(`memory grew from ${after100} to ${k.memoryBytes} bytes between call 100 and call 10 000`);
  console.log(`resident: 10 000 calls on one instance; memory ${after100} bytes after call 100, ${k.memoryBytes} after call 10 000`);
  k.free(col.ptr, col.len);
  k.free(codes.ptr, codes.len);
}

// ---------- (d) more than the memory can hold: status 2 in words, and the instance still answers
{
  const res = k.call('age_weights', [200000000n, 0.5]);
  checked++;
  if (res.status !== 2) fail(`an allocation of 1.6 GB answered status ${res.status} (${res.message}), not 2`);
  const again = k.call('sum', [{ values: [1, 2, 3] }]);
  checked++;
  if (again.status !== 0 || again.items[0] !== 6) fail('the instance no longer answers after status 2');
  console.log(`out of memory: status ${res.status} "${res.message}"; the instance answers after it`);
}

console.log(`kernel.wasm ${k.sha256}: ${javaChecked} values against the Java vectors, ${doc.cases.length} cases of kernel.bits.json, ${checked} checks`);
if (failures) { console.error(`${failures} failures`); process.exit(1); }
console.log('all equal');
