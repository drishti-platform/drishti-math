/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! The kernels against the vector files in `rust/vectors/`, written by a Java generator that calls the real drishti-math `Reduce`,
//! `Quantiles` and `Moments` (see `vectors/README.md`). Every file is pinned by its SHA-256 in `vectors/SHA256SUMS`; a missing or
//! changed file fails, and every test counts its rows, so nothing is skipped silently. Doubles are compared bit for bit.

mod common;

use common::{bits, doubles, hex_bytes, kernel_dir, kernel_rows, same_bits, sha256, Json};
use drishti_math_kernel::column::{Column, Keys, Mask};
use drishti_math_kernel::filter::{between, compare, keys_in, present, Cmp};
use drishti_math_kernel::group::{group_agg, Agg, GroupSums};
use drishti_math_kernel::histogram::histogram;
use drishti_math_kernel::positions::Positions;
use drishti_math_kernel::quantile::{quantile, quantiles, QuantileRule};
use drishti_math_kernel::sum::{dot, sum};
use drishti_math_kernel::tail::{age_weights, tail, weighted_tail};

#[test]
fn every_vector_file_matches_its_digest() {
    let sums = std::fs::read_to_string(kernel_dir().join("SHA256SUMS")).expect("vectors/SHA256SUMS");
    let mut checked = 0;
    for line in sums.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let (digest, name) = line.split_once("  ").expect("<digest>  <file>");
        let bytes = std::fs::read(kernel_dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(sha256(&bytes), digest, "{name} differs from its pinned digest");
        checked += 1;
    }
    assert_eq!(checked, 8, "files pinned in SHA256SUMS");
}

#[test]
fn v1_sums_and_dots_equal_java_reduce() {
    let rows = kernel_rows("reduce.bits.jsonl");
    assert_eq!(rows.len(), 47);
    for r in &rows {
        let name = format!("{} {}", r.at("fn").str(), r.at("name").str());
        let x = doubles(r.at("x"));
        let got = match r.at("fn").str() {
            "sum" => sum(&x),
            "dot" => dot(&x, &doubles(r.at("y"))).unwrap(),
            other => panic!("unknown fn {other}"),
        };
        same_bits(bits(r.at("expect")), got, &name);
    }
}

fn rule(name: &str) -> QuantileRule {
    QuantileRule::ALL[name[1..].parse::<usize>().unwrap() - 1]
}

#[test]
fn v2_quantiles_equal_java_quantiles_for_all_nine_rules() {
    let rows = kernel_rows("quantiles.bits.jsonl");
    let data: Vec<(String, Vec<f64>)> = rows
        .iter()
        .filter(|r| r.get("data").is_some())
        .map(|r| (r.at("name").str().to_string(), doubles(r.at("x"))))
        .collect();
    let mut checked = 0;
    for r in rows.iter().filter(|r| r.get("of").is_some()) {
        let (name, x) = &data[r.at("of").num() as usize];
        let rl = rule(r.at("rule").str());
        let p = doubles(r.at("p"));
        let one = doubles(r.at("quantile"));
        let many = doubles(r.at("quantiles"));
        let got_many = quantiles(x, &p, rl).unwrap();
        for i in 0..p.len() {
            let what = format!("{name} {rl:?} p={}", p[i]);
            same_bits(one[i], quantile(x, p[i], rl).unwrap(), &what);
            same_bits(many[i], got_many[i], &format!("several: {what}"));
        }
        checked += 1;
    }
    assert_eq!(data.len(), 31);
    assert_eq!(checked, 31 * 9);
}

#[test]
fn v3_histograms_equal_java_moments_histogram() {
    let rows = kernel_rows("histogram.bits.jsonl");
    assert_eq!(rows.len(), 22);
    for r in &rows {
        let name = r.at("name").str();
        let got = histogram(&doubles(r.at("x")), r.at("bins").num() as usize, bits(r.at("lo")), bits(r.at("hi")));
        if let Some(words) = r.get("refused") {
            assert_eq!(got.unwrap_err().message(), words.str(), "{name}");
            continue;
        }
        let h = got.unwrap_or_else(|e| panic!("{name}: {e}"));
        let edges = doubles(r.at("edges"));
        assert_eq!(edges.len(), h.edges.len(), "{name}: edges");
        for (i, (e, g)) in edges.iter().zip(&h.edges).enumerate() {
            same_bits(*e, *g, &format!("{name}: edge {i}"));
        }
        let counts: Vec<u64> = r.at("counts").arr().iter().map(|c| c.num() as u64).collect();
        assert_eq!(counts, h.counts, "{name}: counts");
        assert_eq!(r.at("outside").num() as u64, h.outside, "{name}: outside");
    }
}

fn optional_bitmap(r: &Json, key: &str) -> Option<Vec<u8>> {
    r.get(key).map(hex_bytes)
}

#[test]
fn v4_group_sums_equal_java_reduce_per_group() {
    let rows = kernel_rows("group_sum.bits.jsonl");
    assert_eq!(rows.len(), 7);
    for r in &rows {
        let name = r.at("name").str();
        let codes: Vec<u32> = r.at("keys").arr().iter().map(|k| k.num() as u32).collect();
        let kv = optional_bitmap(r, "key_validity");
        let values = doubles(r.at("values"));
        let vv = optional_bitmap(r, "value_validity");
        let weights = r.get("weights").map(doubles);
        let wv = optional_bitmap(r, "weight_validity");
        let mask = r.get("mask").map(|m| Mask::from_bitmap(&hex_bytes(m), values.len()).unwrap());
        let got = gsum(
            Keys::new(&codes, kv.as_deref()).unwrap(),
            r.at("groups").num() as usize,
            Column::new(&values, vv.as_deref()).unwrap(),
            weights.as_deref().map(|w| Column::new(w, wv.as_deref()).unwrap()),
            mask.as_ref(),
        );
        if let Some(words) = r.get("refused") {
            assert_eq!(got.unwrap_err().message(), words.str(), "{name}");
            continue;
        }
        let g = got.unwrap_or_else(|e| panic!("{name}: {e}"));
        let sums = doubles(r.at("sums"));
        let counts: Vec<u64> = r.at("counts").arr().iter().map(|c| c.num() as u64).collect();
        assert_eq!(counts, g.counts, "{name}: counts");
        for (k, (e, a)) in sums.iter().zip(&g.sums).enumerate() {
            same_bits(*e, *a, &format!("{name}: group {k}"));
        }
    }
}

#[test]
fn v5_filter_masks_equal_the_java_comparisons() {
    let rows = kernel_rows("filter.jsonl");
    assert_eq!(rows.len(), 6);
    let mut checked = 0;
    for r in &rows {
        let n = r.at("n").num() as usize;
        let values = doubles(r.at("values"));
        let validity = hex_bytes(r.at("validity"));
        let codes: Vec<u32> = r.at("keys").arr().iter().map(|k| k.num() as u32).collect();
        let kv = hex_bytes(r.at("key_validity"));
        let col = Column::new(&values, Some(&validity)).unwrap();
        let keys = Keys::new(&codes, Some(&kv)).unwrap();
        let Json::Obj(members) = r else { panic!("a row is an object") };
        let btw = between(col, -1.0, 1.0).unwrap();
        let kin = keys_in(keys, &[4, 1, 4]).unwrap();
        for (key, want) in members {
            let got = match key.as_str() {
                "n" | "values" | "validity" | "keys" | "key_validity" => continue,
                "between -1 1" => btw.clone(),
                "present" => present(col).unwrap(),
                "keys_in 4 1 4" => kin.clone(),
                "not between" => btw.not().unwrap(),
                "between and keys_in" => btw.and(&kin).unwrap(),
                "between or keys_in" => btw.or(&kin).unwrap(),
                other => {
                    let (op, x) = other.split_once(' ').unwrap();
                    let op = match op {
                        "lt" => Cmp::Lt,
                        "le" => Cmp::Le,
                        "gt" => Cmp::Gt,
                        "ge" => Cmp::Ge,
                        "eq" => Cmp::Eq,
                        "ne" => Cmp::Ne,
                        _ => panic!("unknown key {other}"),
                    };
                    compare(col, op, f64::from_bits(u64::from_str_radix(x, 16).unwrap())).unwrap()
                }
            };
            assert_eq!(got.len(), n);
            assert_eq!(got.as_bytes(), hex_bytes(want).as_slice(), "n={n} {key}");
            checked += 1;
        }
    }
    assert_eq!(checked, 6 * (5 * 6 + 6));
}

#[test]
fn v6_position_totals_equal_java_reduce_per_scenario() {
    let rows = kernel_rows("positions.bits.jsonl");
    assert_eq!(rows.len(), 4);
    for r in &rows {
        let name = r.at("name").str();
        let cols: Vec<Vec<f64>> = r.at("columns").arr().iter().map(doubles).collect();
        let p = Positions::new(cols.iter().map(Vec::as_slice).collect()).unwrap();
        let keep = Mask::from_bitmap(&hex_bytes(r.at("keep")), cols.len()).unwrap();
        for (key, got) in [
            ("total", p.total().unwrap()),
            ("scaled_total", p.scaled_total(&doubles(r.at("scale"))).unwrap()),
            ("kept_total", p.kept_total(&keep).unwrap()),
        ] {
            let want = doubles(r.at(key));
            assert_eq!(want.len(), got.len());
            for (i, (e, a)) in want.iter().zip(&got).enumerate() {
                same_bits(*e, *a, &format!("{name}: {key} scenario {i}"));
            }
        }
    }
}

#[test]
fn v8_refusals_say_the_stated_words() {
    let rows = kernel_rows("refusals.jsonl");
    assert_eq!(rows.len(), 27);
    for r in &rows {
        let kernel = r.at("kernel").str();
        let err = match kernel {
            "quantile" => quantile(&doubles(r.at("x")), bits(r.at("p")), QuantileRule::R7).unwrap_err(),
            "quantiles" => quantiles(&doubles(r.at("x")), &doubles(r.at("p")), QuantileRule::R7).unwrap_err(),
            "dot" => dot(&doubles(r.at("x")), &doubles(r.at("y"))).unwrap_err(),
            "tail" => tail(&doubles(r.at("x")), bits(r.at("c"))).unwrap_err(),
            "weighted_tail" => weighted_tail(&doubles(r.at("x")), &doubles(r.at("w")), bits(r.at("c"))).unwrap_err(),
            "age_weights" => age_weights(r.at("n").num() as usize, bits(r.at("lam"))).unwrap_err(),
            "group_agg" => {
                let codes: Vec<u32> = r
                    .get("keys")
                    .map(|k| k.arr().iter().map(|c| c.num() as u32).collect())
                    .unwrap_or_default();
                let values = r.get("values").map(doubles).unwrap_or_default();
                gsum(
                    Keys::dense(&codes),
                    r.at("groups").num() as usize,
                    Column::dense(&values),
                    None,
                    None,
                )
                .unwrap_err()
            }
            "histogram" => histogram(&[], r.at("bins").num() as usize, 0.0, 1.0).unwrap_err(),
            "positions" => {
                let cols: Vec<Vec<f64>> = r.at("columns").arr().iter().map(doubles).collect();
                Positions::new(cols.iter().map(Vec::as_slice).collect()).unwrap_err()
            }
            "scaled_total" => {
                let cols: Vec<Vec<f64>> = r.at("columns").arr().iter().map(doubles).collect();
                Positions::new(cols.iter().map(Vec::as_slice).collect())
                    .unwrap()
                    .scaled_total(&doubles(r.at("scale")))
                    .unwrap_err()
            }
            "mask_and" => Mask::all(r.at("a").num() as usize)
                .and(&Mask::all(r.at("b").num() as usize))
                .unwrap_err(),
            "column" => {
                let values = vec![0.0; r.at("n").num() as usize];
                Column::new(&values, Some(&hex_bytes(r.at("validity")))).unwrap_err()
            }
            other => panic!("unknown kernel {other}"),
        };
        assert_eq!(err.message(), r.at("words").str(), "{kernel} ({})", r.at("source").str());
    }
}

/// The sum (or weighted sum) per group with the term counts, as `group_agg` answers them (V4 and its refusals).
fn gsum(
    keys: Keys<'_>,
    groups: usize,
    values: Column<'_>,
    weights: Option<Column<'_>>,
    mask: Option<&Mask>,
) -> drishti_math_kernel::Result<GroupSums> {
    let agg = if weights.is_some() { Agg::Wsum } else { Agg::Sum };
    let (sums, counts) = group_agg(keys, groups, values, weights, mask, agg)?;
    Ok(GroupSums { sums, counts })
}
