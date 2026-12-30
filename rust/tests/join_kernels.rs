/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! The join kernels (AN-J) against a plain nested-loop restatement of the Java `Tables.join` / `Tables.joinAsof` (math-frame), on
//! generated tables: lengths 0, 1, 2, 127 to 129, 257 and 1 000; duplicate keys; missing rows; NaN, `±0.0` and infinite `f64` keys;
//! `u32`, `i64` and composite keys. `hash_join` and `merge_join` must give the same pairs as the restatement, pair for pair.
//!
//! **Waiting for the Java twin vectors (no JVM in this lane):** `join_pairs_equal_the_java_twin_vectors` reads
//! `vectors/join/join.bits.jsonl`, pinned by `vectors/join/SHA256SUMS`, both written by `JoinVectorsGen` (math-frame test scope)
//! from `JavaFrameEngine`, and is ignored until they exist. Everything else here runs now.

mod common;

use common::{doubles, hex_bytes, kernel_dir, kernel_rows, sha256, Json};
use drishti_math_kernel::column::{Column, Ints, Keys};
use drishti_math_kernel::join::{asof_join, hash_join, merge_join, JoinHow, JoinKey, JoinPairs, OnValues, MAX_JOIN_PAIRS};

/// SplitMix64: a fixed stream for the tests.
struct Gen(u64);

impl Gen {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn bitmap(&mut self, n: usize, null_in: u64) -> Option<Vec<u8>> {
        if null_in == 0 {
            return None;
        }
        let mut b = vec![0u8; n.div_ceil(8)];
        for i in 0..n {
            if self.below(null_in) != 0 {
                b[i >> 3] |= 1 << (i & 7);
            }
        }
        Some(b)
    }
}

/// The f64 keys the tables draw from: both zeros, two NaN patterns, infinities, ordinary numbers.
const F64_POOL: [f64; 8] = [0.0, -0.0, f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.5, -2.25];

/// One side: per key column its values (all three kinds kept, one used) and bitmap.
struct Side {
    u: Vec<Vec<u32>>,
    i: Vec<Vec<i64>>,
    f: Vec<Vec<f64>>,
    bits: Vec<Option<Vec<u8>>>,
}

#[derive(Clone, Copy)]
enum Kind {
    U,
    I,
    F,
}

fn side(g: &mut Gen, n: usize, kinds: &[Kind], distinct: u64, null_in: u64) -> Side {
    let mut s = Side {
        u: vec![],
        i: vec![],
        f: vec![],
        bits: vec![],
    };
    for _ in kinds {
        s.u.push((0..n).map(|_| g.below(distinct) as u32).collect());
        s.i.push((0..n).map(|_| (g.below(distinct) as i64) - (distinct as i64 / 2)).collect());
        s.f.push((0..n).map(|_| F64_POOL[g.below(distinct.min(8)) as usize]).collect());
        s.bits.push(g.bitmap(n, null_in));
    }
    s
}

fn keys<'a>(s: &'a Side, kinds: &[Kind]) -> Vec<JoinKey<'a>> {
    kinds
        .iter()
        .enumerate()
        .map(|(j, k)| {
            let b = s.bits[j].as_deref();
            match k {
                Kind::U => JoinKey::U32(Keys::new(&s.u[j], b).unwrap()),
                Kind::I => JoinKey::I64(Ints::new(&s.i[j], b).unwrap()),
                Kind::F => JoinKey::F64(Column::new(&s.f[j], b).unwrap()),
            }
        })
        .collect()
}

/// `Keys.normal` of the Java engine: the boxed key of one cell, `None` for null.
fn normal(s: &Side, kinds: &[Kind], j: usize, r: usize) -> Option<i128> {
    if let Some(b) = &s.bits[j] {
        if (b[r >> 3] >> (r & 7)) & 1 == 0 {
            return None;
        }
    }
    Some(match kinds[j] {
        Kind::U => i128::from(s.u[j][r]),
        Kind::I => i128::from(s.i[j][r]),
        Kind::F => {
            let d = s.f[j][r];
            // d == 0 ? 0L : Double.doubleToLongBits(d) (which makes every NaN 0x7ff8000000000000)
            if d == 0.0 {
                0
            } else if d.is_nan() {
                0x7ff8_0000_0000_0000
            } else {
                i128::from(d.to_bits())
            }
        }
    })
}

fn row_key(s: &Side, kinds: &[Kind], r: usize) -> Option<Vec<i128>> {
    (0..kinds.len()).map(|j| normal(s, kinds, j, r)).collect()
}

/// `Tables.join` restated: left rows in order, each with its matching right rows in order; -1 (None) for an unmatched left row.
fn java_join(l: &Side, r: &Side, kinds: &[Kind], nl: usize, nr: usize, left: bool) -> Vec<(u32, Option<u32>)> {
    let rkeys: Vec<Option<Vec<i128>>> = (0..nr).map(|j| row_key(r, kinds, j)).collect();
    let mut out = vec![];
    for i in 0..nl {
        let lk = row_key(l, kinds, i);
        let m: Vec<u32> = match &lk {
            None => vec![],
            Some(k) => (0..nr).filter(|&j| rkeys[j].as_ref() == Some(k)).map(|j| j as u32).collect(),
        };
        if m.is_empty() {
            if left {
                out.push((i as u32, None));
            }
        } else {
            out.extend(m.into_iter().map(|j| (i as u32, Some(j))));
        }
    }
    out
}

fn pairs(p: &JoinPairs) -> Vec<(u32, Option<u32>)> {
    (0..p.len())
        .map(|t| (p.left[t], p.right_present.get(t).then_some(p.right[t])))
        .collect()
}

const LENGTHS: [usize; 9] = [0, 1, 2, 127, 128, 129, 257, 300, 1000];

#[test]
fn equi_joins_equal_the_java_restatement() {
    let shapes: [&[Kind]; 6] = [
        &[Kind::U],
        &[Kind::I],
        &[Kind::F],
        &[Kind::U, Kind::I],
        &[Kind::F, Kind::U],
        &[Kind::U, Kind::I, Kind::F, Kind::U],
    ];
    let mut g = Gen(0x5eed_0001);
    let mut cases = 0;
    for kinds in shapes {
        for &nl in &LENGTHS {
            for &nr in &[0usize, 1, 129, 257] {
                for (distinct, null_in) in [(3u64, 0u64), (8, 5), (50, 0), (200, 9)] {
                    let l = side(&mut g, nl, kinds, distinct, null_in);
                    let r = side(&mut g, nr, kinds, distinct, null_in);
                    let (lk, rk) = (keys(&l, kinds), keys(&r, kinds));
                    for how in [JoinHow::Inner, JoinHow::Left] {
                        let want = java_join(&l, &r, kinds, nl, nr, how == JoinHow::Left);
                        let h = hash_join(&lk, &rk, how, MAX_JOIN_PAIRS).unwrap();
                        let m = merge_join(&lk, &rk, how, MAX_JOIN_PAIRS).unwrap();
                        assert_eq!(pairs(&h), want, "hash {nl}x{nr} distinct {distinct} nulls 1/{null_in} {how:?}");
                        assert_eq!(h, m, "merge {nl}x{nr} distinct {distinct} nulls 1/{null_in} {how:?}");
                        cases += 1;
                    }
                }
            }
        }
    }
    assert_eq!(cases, 6 * 9 * 4 * 4 * 2);
}

#[test]
fn caps_refuse_at_one_below_the_count() {
    let mut g = Gen(7);
    let kinds = [Kind::U];
    let l = side(&mut g, 300, &kinds, 4, 0);
    let r = side(&mut g, 300, &kinds, 4, 0);
    let (lk, rk) = (keys(&l, &kinds), keys(&r, &kinds));
    let n = java_join(&l, &r, &kinds, 300, 300, false).len();
    for f in [hash_join, merge_join] {
        assert_eq!(f(&lk, &rk, JoinHow::Inner, n).unwrap().len(), n);
        let e = f(&lk, &rk, JoinHow::Inner, n - 1).unwrap_err();
        assert!(e.is_over_cap());
        assert_eq!(e.message(), format!("the join gives {n} pairs, above the cap of {}", n - 1));
    }
}

/// `Tables.joinAsof` restated (the binary search over each key's candidate list as Java writes it).
fn java_asof(lo: &[f64], ro: &[f64], l: &Side, r: &Side, kinds: &[Kind], tol: f64) -> Vec<Option<u32>> {
    let rkeys: Vec<Option<Vec<i128>>> = (0..ro.len()).map(|j| row_key(r, kinds, j)).collect();
    (0..lo.len())
        .map(|i| {
            let k = row_key(l, kinds, i)?;
            let cand: Vec<usize> = (0..ro.len()).filter(|&j| rkeys[j].as_ref() == Some(&k)).collect();
            if cand.is_empty() {
                return None;
            }
            let x = lo[i];
            let (mut a, mut b, mut best) = (0i64, cand.len() as i64 - 1, -1i64);
            while a <= b {
                let mid = (a + b) / 2;
                if ro[cand[mid as usize]] <= x {
                    best = cand[mid as usize] as i64;
                    a = mid + 1;
                } else {
                    b = mid - 1;
                }
            }
            (best >= 0 && x - ro[best as usize] <= tol).then_some(best as u32)
        })
        .collect()
}

fn sorted_times(g: &mut Gen, n: usize, step: u64) -> Vec<f64> {
    let mut t = -(n as f64);
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        t += g.below(step) as f64; // repeats when the step is 0
        v.push(if t == 0.0 && g.below(2) == 0 { -0.0 } else { t });
    }
    v
}

#[test]
fn asof_joins_equal_the_java_restatement() {
    let shapes: [&[Kind]; 4] = [&[], &[Kind::U], &[Kind::I, Kind::F], &[Kind::F]];
    let mut g = Gen(0x5eed_0002);
    let mut cases = 0;
    for kinds in shapes {
        for &nl in &LENGTHS {
            for &nr in &[0usize, 1, 128, 257] {
                for (distinct, null_in, step) in [(3u64, 0u64, 3u64), (8, 4, 2), (60, 0, 5)] {
                    let l = side(&mut g, nl, kinds, distinct, null_in);
                    let r = side(&mut g, nr, kinds, distinct, null_in);
                    let lo = sorted_times(&mut g, nl, step);
                    let mut ro = sorted_times(&mut g, nr, step);
                    if nr > 2 {
                        ro[0] = f64::NEG_INFINITY;
                        ro[nr - 1] = f64::INFINITY;
                    }
                    let (lk, rk) = (keys(&l, kinds), keys(&r, kinds));
                    for tol in [f64::INFINITY, 0.0, 2.5, f64::NAN] {
                        let want = java_asof(&lo, &ro, &l, &r, kinds, tol);
                        let m = asof_join(
                            OnValues::F64(Column::dense(&lo)),
                            OnValues::F64(Column::dense(&ro)),
                            &lk,
                            &rk,
                            tol,
                            "on",
                        )
                        .unwrap();
                        let got: Vec<Option<u32>> = (0..nl).map(|i| m.present.get(i).then_some(m.right[i])).collect();
                        assert_eq!(got, want, "asof {nl}x{nr} {} keys tol {tol}", kinds.len());
                        cases += 1;
                    }
                }
            }
        }
    }
    assert_eq!(cases, 4 * 9 * 4 * 3 * 4);
}

/// The key columns of one side of a vector row, owned.
struct TwinSide {
    u: Vec<Vec<u32>>,
    i: Vec<Vec<i64>>,
    f: Vec<Vec<f64>>,
    valid: Vec<Option<Vec<u8>>>,
}

fn twin_side(j: &Json, kinds: &[String]) -> TwinSide {
    let mut s = TwinSide {
        u: vec![],
        i: vec![],
        f: vec![],
        valid: vec![],
    };
    let cols = j.at("cols").arr();
    let valid = j.at("valid").arr();
    assert_eq!(cols.len(), kinds.len());
    for (c, k) in cols.iter().zip(kinds) {
        let (mut u, mut i, mut f) = (vec![], vec![], vec![]);
        match k.as_str() {
            "u32" => u = c.nums().into_iter().map(|v| v as u32).collect(),
            "i64" => i = c.arr().iter().map(|v| v.str().parse::<i64>().unwrap()).collect(),
            "f64" => f = doubles(c),
            other => panic!("unknown kind {other}"),
        }
        s.u.push(u);
        s.i.push(i);
        s.f.push(f);
    }
    for v in valid {
        s.valid.push(match v {
            Json::Null => None,
            b => Some(hex_bytes(b)),
        });
    }
    s
}

fn twin_keys<'a>(s: &'a TwinSide, kinds: &[String]) -> Vec<JoinKey<'a>> {
    kinds
        .iter()
        .enumerate()
        .map(|(j, k)| {
            let b = s.valid[j].as_deref();
            match k.as_str() {
                "u32" => JoinKey::U32(Keys::new(&s.u[j], b).unwrap()),
                "i64" => JoinKey::I64(Ints::new(&s.i[j], b).unwrap()),
                _ => JoinKey::F64(Column::new(&s.f[j], b).unwrap()),
            }
        })
        .collect()
}

fn twin_pairs(e: &Json) -> Vec<(u32, Option<u32>)> {
    let l = e.at("left").nums();
    let r = e.at("right").nums();
    let present = hex_bytes(e.at("present"));
    (0..l.len())
        .map(|t| (l[t] as u32, ((present[t >> 3] >> (t & 7)) & 1 == 1).then_some(r[t] as u32)))
        .collect()
}

/// The `on` column of one side: f64 bits or i64 strings, with its bitmap (owned).
enum TwinOn {
    F(Vec<f64>, Option<Vec<u8>>),
    I(Vec<i64>, Option<Vec<u8>>),
}

fn twin_on(j: &Json, kind: &str) -> TwinOn {
    let valid = match j.at("on_valid") {
        Json::Null => None,
        b => Some(hex_bytes(b)),
    };
    let on = j.at("on");
    match kind {
        "f64" => TwinOn::F(doubles(on), valid),
        _ => TwinOn::I(on.arr().iter().map(|v| v.str().parse::<i64>().unwrap()).collect(), valid),
    }
}

fn on_values(t: &TwinOn) -> OnValues<'_> {
    match t {
        TwinOn::F(v, b) => OnValues::F64(Column::new(v, b.as_deref()).unwrap()),
        TwinOn::I(v, b) => OnValues::I64(Ints::new(v, b.as_deref()).unwrap()),
    }
}

#[test]
#[ignore = "needs rust/vectors/join/join.bits.jsonl from the Java twin (JoinVectorsGen in math-frame test scope, a JVM run); no JVM in this lane"]
fn join_pairs_equal_the_java_twin_vectors() {
    let dir = kernel_dir().join("join");
    let sums = std::fs::read_to_string(dir.join("SHA256SUMS")).expect("vectors/join/SHA256SUMS");
    let (digest, file) = sums.trim().split_once("  ").expect("<digest>  <file>");
    assert_eq!(file, "join.bits.jsonl");
    let bytes = std::fs::read(dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert_eq!(sha256(&bytes), digest, "join.bits.jsonl differs from its pinned digest");
    let (mut joins, mut asofs, mut refused) = (0, 0, 0);
    for r in kernel_rows("join/join.bits.jsonl") {
        let name = format!("{} {}", r.at("fn").str(), r.at("name").str());
        let kinds: Vec<String> = r.at("kinds").arr().iter().map(|k| k.str().to_string()).collect();
        let l = twin_side(r.at("left"), &kinds);
        let rt = twin_side(r.at("right"), &kinds);
        let (lk, rk) = (twin_keys(&l, &kinds), twin_keys(&rt, &kinds));
        match r.at("fn").str() {
            "join" => {
                let how = match r.at("how").str() {
                    "inner" => JoinHow::Inner,
                    "left" => JoinHow::Left,
                    other => panic!("{name}: how {other}"),
                };
                let want = twin_pairs(r.at("expect"));
                let h = hash_join(&lk, &rk, how, MAX_JOIN_PAIRS).unwrap();
                assert_eq!(pairs(&h), want, "{name} (hash)");
                assert_eq!(merge_join(&lk, &rk, how, MAX_JOIN_PAIRS).unwrap(), h, "{name} (merge)");
                joins += 1;
            }
            "asof_join" => {
                let side_on = |j: &Json| twin_on(j, j.at("on_kind").str());
                let (lo, ro) = (side_on(r.at("left")), side_on(r.at("right")));
                let tol = match r.at("tolerance") {
                    Json::Null => f64::INFINITY,
                    t => common::bits(t),
                };
                let got = asof_join(on_values(&lo), on_values(&ro), &lk, &rk, tol, r.at("on_name").str());
                match r.get("refused") {
                    Some(words) => {
                        assert_eq!(got.unwrap_err().message(), words.str(), "{name}");
                        refused += 1;
                    }
                    None => {
                        let m = got.unwrap_or_else(|e| panic!("{name}: {e}"));
                        let want: Vec<Option<u32>> = twin_pairs(r.at("expect")).into_iter().map(|(_, r)| r).collect();
                        let have: Vec<Option<u32>> = (0..m.right.len()).map(|i| m.present.get(i).then_some(m.right[i])).collect();
                        assert_eq!(have, want, "{name}");
                        asofs += 1;
                    }
                }
            }
            other => panic!("unknown fn {other}"),
        }
    }
    assert_eq!(joins, 4 * 5 * 3 * 2 * 2, "join rows");
    assert!(asofs >= 3 * 4 * 4 * 2 * 3 + 3, "as-of rows: {asofs}");
    assert_eq!(refused, 5, "Java refusals");
}
