/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! The analytics kernels (AN-K) against `vectors/kernel/*.jsonl`, written by the Java generator from the drishti-math classes
//! (`Moments`, `Ranks`, `Sorting`, `Series`, `Reduce`; each row names its source). Every file is pinned by its SHA-256 in
//! `vectors/kernel/SHA256SUMS`; every test counts its rows. Doubles bit for bit (any NaN equals any NaN), codes and flags exactly.

mod common;

use common::{doubles, hex_bytes, kernel_dir, same_bits, sha256, Json};
use drishti_math_kernel::column::{Column, Ints, Keys, Mask};
use drishti_math_kernel::group::{group_agg, group_pivot, Agg};
use drishti_math_kernel::keys::{key_combine, key_compact};
use drishti_math_kernel::moments::{minmax, moments};
use drishti_math_kernel::order::{argsort, gather_f64, gather_i64, gather_u32, rank, topk, KeyValues, RankMethod, SortKey};
use drishti_math_kernel::positions::Positions;
use drishti_math_kernel::window::{cumulate, lag_diff, rolling, Running};

fn rows(name: &str) -> Vec<Json> {
    let path = kernel_dir().join("kernel").join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    text.lines().filter(|l| !l.trim().is_empty()).map(common::parse).collect()
}

fn u32s(j: &Json) -> Vec<u32> {
    j.nums().into_iter().map(|v| v as u32).collect()
}

fn i64s(j: &Json) -> Vec<i64> {
    j.nums().into_iter().map(|v| v as i64).collect()
}

fn opt_bits(r: &Json, key: &str) -> Option<Vec<u8>> {
    match r.get(key) {
        None | Some(Json::Null) => None,
        Some(j) => Some(hex_bytes(j)),
    }
}

fn mask_of(r: &Json, n: usize) -> Option<Mask> {
    opt_bits(r, "mask").map(|b| Mask::from_bitmap(&b, n).unwrap())
}

fn same_all(want: &[f64], got: &[f64], what: &str) {
    assert_eq!(want.len(), got.len(), "{what}: lengths");
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        same_bits(*w, *g, &format!("{what}[{i}]"));
    }
}

fn same_present(want: &Json, got: &Mask, what: &str) {
    assert_eq!(hex_bytes(want), got.as_bytes(), "{what}: present flags");
}

fn name(r: &Json) -> String {
    format!("{} {}", r.at("fn").str(), r.at("name").str())
}

#[test]
fn every_kernel_vector_file_matches_its_digest() {
    let dir = kernel_dir().join("kernel");
    let sums = std::fs::read_to_string(dir.join("SHA256SUMS")).expect("vectors/kernel/SHA256SUMS");
    let mut checked = 0;
    for line in sums.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let (digest, file) = line.split_once("  ").expect("<digest>  <file>");
        let bytes = std::fs::read(dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(sha256(&bytes), digest, "{file} differs from its pinned digest");
        checked += 1;
    }
    assert_eq!(checked, 7, "files pinned in vectors/kernel/SHA256SUMS");
}

#[test]
fn moments_and_minmax_equal_java() {
    let all = rows("moments.bits.jsonl");
    let mut seen = (0, 0);
    for r in &all {
        let what = name(r);
        let i = r.at("in");
        let x = doubles(i.at("x"));
        let vb = opt_bits(i, "validity");
        let col = Column::new(&x, vb.as_deref()).unwrap();
        let m = mask_of(i, x.len());
        let e = r.at("expect");
        if r.at("fn").str() == "moments" {
            let s = moments(col, m.as_ref()).unwrap();
            assert_eq!(s.count, e.at("count").num() as u64, "{what}");
            for (k, v) in [
                ("mean", s.mean),
                ("min", s.min),
                ("max", s.max),
                ("var_sample", s.var_sample),
                ("var_population", s.var_population),
            ] {
                same_bits(common::bits(e.at(k)), v, &format!("{what} {k}"));
            }
            seen.0 += 1;
        } else {
            let (lo, hi, n) = minmax(col, m.as_ref()).unwrap();
            same_bits(common::bits(e.at("min")), lo, &format!("{what} min"));
            same_bits(common::bits(e.at("max")), hi, &format!("{what} max"));
            assert_eq!(n, e.at("count").num() as u64, "{what}");
            seen.1 += 1;
        }
    }
    assert_eq!(seen, (36, 36));
}

#[test]
fn group_aggregates_pivots_and_block_sums_equal_their_java_definitions() {
    let all = rows("group.bits.jsonl");
    let mut seen = [0; 3];
    for r in &all {
        let what = name(r);
        let i = r.at("in");
        let e = r.at("expect");
        match r.at("fn").str() {
            "group_agg" => {
                let x = doubles(i.at("x"));
                let (kc, kb, vb) = (u32s(i.at("keys")), opt_bits(i, "key_validity"), opt_bits(i, "validity"));
                let w = i.get("w").map(doubles);
                let wb = opt_bits(i, "w_validity");
                let weights = w.as_ref().map(|w| Column::new(w, wb.as_deref()).unwrap());
                let agg = Agg::ALL[i.at("agg").num() as usize];
                let (vals, counts) = group_agg(
                    Keys::new(&kc, kb.as_deref()).unwrap(),
                    i.at("groups").num() as usize,
                    Column::new(&x, vb.as_deref()).unwrap(),
                    weights,
                    mask_of(i, x.len()).as_ref(),
                    agg,
                )
                .unwrap();
                same_all(&doubles(e.at("values")), &vals, &what);
                assert_eq!(
                    counts,
                    e.at("counts").nums().into_iter().map(|c| c as u64).collect::<Vec<_>>(),
                    "{what}"
                );
                seen[0] += 1;
            }
            "group_pivot" => {
                let x = doubles(i.at("x"));
                let (rk, ck) = (u32s(i.at("row_keys")), u32s(i.at("column_keys")));
                let (rb, vb) = (opt_bits(i, "row_validity"), opt_bits(i, "validity"));
                let g = group_pivot(
                    Keys::new(&rk, rb.as_deref()).unwrap(),
                    i.at("rows").num() as usize,
                    Keys::dense(&ck),
                    i.at("columns").num() as usize,
                    Column::new(&x, vb.as_deref()).unwrap(),
                    mask_of(i, x.len()).as_ref(),
                )
                .unwrap();
                same_all(&doubles(e.at("sums")), &g.sums, &what);
                assert_eq!(
                    g.counts,
                    e.at("counts").nums().into_iter().map(|c| c as u64).collect::<Vec<_>>(),
                    "{what}"
                );
                seen[1] += 1;
            }
            _ => {
                let b = i.at("block");
                let block = doubles(b.at("values"));
                let p = Positions::from_block(&block, b.at("rows").num() as usize, b.at("width").num() as usize).unwrap();
                let (codes, cb) = (u32s(i.at("codes")), opt_bits(i, "code_validity"));
                let got = p
                    .group_sum(Keys::new(&codes, cb.as_deref()).unwrap(), i.at("groups").num() as usize)
                    .unwrap();
                same_all(&doubles(e.at("values")), &got, &what);
                seen[2] += 1;
            }
        }
    }
    assert_eq!(seen, [5 * 13, 5, 4]);
}

/// The values of each key of an order row: f64, i64 or u32 values (one of them filled) and the validity bitmap.
type KeyStore = Vec<(Vec<f64>, Vec<i64>, Vec<u32>, Option<Vec<u8>>)>;

fn sort_keys(j: &Json, store: &mut KeyStore) {
    for k in j.arr() {
        let kind = k.at("kind").str();
        let vb = opt_bits(k, "validity");
        match kind {
            "f64" => store.push((doubles(k.at("values")), vec![], vec![], vb)),
            "i64" => store.push((vec![], i64s(k.at("values")), vec![], vb)),
            _ => store.push((vec![], vec![], u32s(k.at("values")), vb)),
        }
    }
}

/// Rows of topk: per size and key set, the k values 0, 1, 5, 128, 129, n that are at most n.
const TOPK_ROWS: usize = (2 + 3 + 3 + 4 + 5 + 6 + 6 + 6) * 8;

#[test]
fn orders_ranks_keys_and_gathers_equal_their_java_definitions() {
    let mut seen = [0; 3];
    for r in &rows("order.bits.jsonl") {
        let what = name(r);
        let i = r.at("in");
        let mut store = Vec::new();
        sort_keys(i.at("keys"), &mut store);
        let keys: Vec<SortKey<'_>> = i
            .at("keys")
            .arr()
            .iter()
            .zip(&store)
            .map(|(k, (f, l, u, vb))| SortKey {
                values: match k.at("kind").str() {
                    "f64" => KeyValues::F64(Column::new(f, vb.as_deref()).unwrap()),
                    "i64" => KeyValues::I64(Ints::new(l, vb.as_deref()).unwrap()),
                    _ => KeyValues::U32(Keys::new(u, vb.as_deref()).unwrap()),
                },
                descending: matches!(k.at("descending"), Json::Bool(true)),
                nulls_first: matches!(k.at("nulls_first"), Json::Bool(true)),
            })
            .collect();
        let n = store[0].0.len().max(store[0].1.len()).max(store[0].2.len());
        let m = mask_of(i, n);
        let got = if r.at("fn").str() == "argsort" {
            seen[0] += 1;
            argsort(&keys, m.as_ref()).unwrap()
        } else {
            seen[1] += 1;
            topk(&keys, m.as_ref(), i.at("k").num() as usize).unwrap()
        };
        assert_eq!(got, u32s(r.at("expect").at("index")), "{what}");
    }
    for r in &rows("rank.bits.jsonl") {
        let what = name(r);
        let i = r.at("in");
        let x = doubles(i.at("x"));
        let vb = opt_bits(i, "validity");
        let part = i.get("partition").map(u32s);
        let (vals, present) = rank(
            Column::new(&x, vb.as_deref()).unwrap(),
            matches!(i.at("descending"), Json::Bool(true)),
            RankMethod::ALL[i.at("method").num() as usize],
            part.as_deref().map(Keys::dense),
        )
        .unwrap();
        same_all(&doubles(r.at("expect").at("values")), &vals, &what);
        same_present(r.at("expect").at("present"), &present, &what);
        seen[2] += 1;
    }
    assert_eq!(seen, [64, TOPK_ROWS, 200]);

    let mut kseen = [0; 5];
    for r in &rows("keys.jsonl") {
        let what = name(r);
        let i = r.at("in");
        let e = r.at("expect");
        match r.at("fn").str() {
            "key_combine" => {
                let cols: Vec<Vec<u32>> = i.at("columns").arr().iter().map(u32s).collect();
                let vbs: Vec<Option<Vec<u8>>> = i
                    .at("validity")
                    .arr()
                    .iter()
                    .map(|v| if let Json::Null = v { None } else { Some(hex_bytes(v)) })
                    .collect();
                let keys: Vec<Keys<'_>> = cols.iter().zip(&vbs).map(|(c, v)| Keys::new(c, v.as_deref()).unwrap()).collect();
                let (codes, present) = key_combine(&keys, &u32s(i.at("sizes"))).unwrap();
                let want = u32s(e.at("codes"));
                assert_eq!(codes, want, "{what}");
                same_present(e.at("present"), &present, &what);
                kseen[0] += 1;
            }
            "key_compact" => {
                let (c, vb) = (u32s(i.at("codes")), opt_bits(i, "validity"));
                let k = key_compact(Keys::new(&c, vb.as_deref()).unwrap()).unwrap();
                assert_eq!(k.codes, u32s(e.at("codes")), "{what}");
                same_present(e.at("present"), &k.present, &what);
                assert_eq!(k.first_rows, u32s(e.at("first_rows")), "{what}");
                kseen[1] += 1;
            }
            f => {
                let idx = u32s(i.at("index"));
                let vb = opt_bits(i, "validity");
                let present = match f {
                    "gather_f64" => {
                        let x = doubles(i.at("x"));
                        let (v, p) = gather_f64(Column::new(&x, vb.as_deref()).unwrap(), &idx).unwrap();
                        same_all(&doubles(e.at("values")), &v, &what);
                        kseen[2] += 1;
                        p
                    }
                    "gather_i64" => {
                        let x = i64s(i.at("x"));
                        let (v, p) = gather_i64(Ints::new(&x, vb.as_deref()).unwrap(), &idx).unwrap();
                        assert_eq!(v, i64s(e.at("values")), "{what}");
                        kseen[3] += 1;
                        p
                    }
                    _ => {
                        let x = u32s(i.at("x"));
                        let (v, p) = gather_u32(Keys::new(&x, vb.as_deref()).unwrap(), &idx).unwrap();
                        assert_eq!(v, u32s(e.at("values")), "{what}");
                        kseen[4] += 1;
                        p
                    }
                };
                same_present(e.at("present"), &present, &what);
            }
        }
    }
    assert_eq!(kseen, [8; 5]);
}

#[test]
fn running_figures_equal_their_java_definitions() {
    let mut seen = [0; 3];
    for r in &rows("window.bits.jsonl") {
        let what = name(r);
        let i = r.at("in");
        let x = doubles(i.at("x"));
        let vb = opt_bits(i, "validity");
        let col = Column::new(&x, vb.as_deref()).unwrap();
        let part = i.get("partition").map(u32s);
        let ord = i.get("order").map(u32s);
        let p = part.as_deref().map(Keys::dense);
        let o = ord.as_deref();
        let (vals, present) = match r.at("fn").str() {
            "cumulate" => {
                seen[0] += 1;
                cumulate(col, Running::ALL[i.at("op").num() as usize], p, o).unwrap()
            }
            "rolling" => {
                seen[1] += 1;
                rolling(col, i.at("window").num() as usize, Running::ALL[i.at("op").num() as usize], p, o).unwrap()
            }
            _ => {
                seen[2] += 1;
                lag_diff(col, i.at("lag").num() as usize, matches!(i.at("diff"), Json::Bool(true)), p, o).unwrap()
            }
        };
        let e = r.at("expect");
        same_present(e.at("present"), &present, &what);
        let want = doubles(e.at("values"));
        for (k, w) in want.iter().enumerate() {
            if present.get(k) {
                same_bits(*w, vals[k], &format!("{what}[{k}]"));
            }
        }
    }
    assert_eq!(seen, [4 * 3 * 3, 3 * 4 * (1 + 2 + 3 + 5 + 5), 4 * 3 * 6]);
}

#[test]
fn refusals_are_the_stated_words() {
    let all = rows("refusals.jsonl");
    for r in &all {
        let what = name(r);
        let i = r.at("in");
        let x = i.get("x").map(doubles).unwrap_or_default();
        let col = Column::dense(&x);
        let num = |k: &str| i.at(k).num() as usize;
        let err = match r.at("fn").str() {
            "group_agg" => {
                let k = u32s(i.at("keys"));
                group_agg(Keys::dense(&k), num("groups"), col, None, None, Agg::ALL[num("agg")]).map(|_| ())
            }
            "group_pivot" => {
                let (rk, ck) = (u32s(i.at("row_keys")), u32s(i.at("column_keys")));
                group_pivot(Keys::dense(&rk), num("rows"), Keys::dense(&ck), num("columns"), col, None).map(|_| ())
            }
            "key_combine" => {
                let cols: Vec<Vec<u32>> = i.at("columns").arr().iter().map(u32s).collect();
                let keys: Vec<Keys<'_>> = cols.iter().map(|c| Keys::dense(c)).collect();
                key_combine(&keys, &u32s(i.at("sizes"))).map(|_| ())
            }
            "gather_f64" => gather_f64(col, &u32s(i.at("index"))).map(|_| ()),
            "rolling" => rolling(col, num("window"), Running::ALL[num("op")], None, None).map(|_| ()),
            "lag_diff" => lag_diff(col, num("lag"), true, None, None).map(|_| ()),
            "cumulate" => {
                let ord = i.get("order").map(u32s);
                cumulate(col, Running::ALL[num("op")], None, ord.as_deref()).map(|_| ())
            }
            "matrix_group_sum" => {
                let b = i.at("block");
                let block = doubles(b.at("values"));
                let p = Positions::from_block(&block, b.at("rows").num() as usize, b.at("width").num() as usize).unwrap();
                p.group_sum(Keys::dense(&u32s(i.at("codes"))), num("groups")).map(|_| ())
            }
            "minmax" => minmax(col, Some(&Mask::from_bitmap(&hex_bytes(i.at("mask")), num("mask_rows")).unwrap())).map(|_| ()),
            "rank" => rank(col, false, RankMethod::Min, Some(Keys::dense(&u32s(i.at("partition"))))).map(|_| ()),
            f => panic!("{f}: no refusal case"),
        };
        let e = err.expect_err(&what);
        assert_eq!(e.message(), r.at("refused").str(), "{what}");
    }
    assert_eq!(all.len(), 16);
}
