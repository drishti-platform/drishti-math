/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! The Rust kernels against the vector files the Java reference is tested against, read in place from `java/`:
//! - `tables/s7.jsonl` (tail quantile and mean, weighted tail, age weights, tail split by position);
//! - `vectors/additions.json` (histograms), when the checkout has it.
//!
//! Tolerance: 1e-12 relative (scaled by `max(1, |expected|)`), as the Java table tests use; the selected order statistics are exact.

mod common;

use common::{near, table, vectors, Json};
use drishti_math_kernel::histogram::histogram;
use drishti_math_kernel::positions::Positions;
use drishti_math_kernel::tail::{age_weights, tail, weighted_tail};

const REL: f64 = 1e-12;

fn rows(kind: &str) -> Vec<Json> {
    table("s7.jsonl").into_iter().filter(|r| r.at("k").str() == kind).collect()
}

#[test]
fn tail_of_a_sample_matches_s7() {
    let rows = rows("var");
    assert_eq!(rows.len(), 16);
    for r in &rows {
        let pnl = r.at("pnl").nums();
        let c = r.at("c").num();
        let what = format!("n={} c={c}", pnl.len());
        let t = tail(&pnl, c).unwrap();
        assert_eq!(t.kth.to_bits(), r.at("kth").num().to_bits(), "k-th {what}");
        near(r.at("interp").num(), t.interp, REL, &format!("interpolated {what}"));
        near(r.at("esk").num(), t.mean_kth, REL, &format!("k-th mean {what}"));
        near(r.at("esf").num(), t.mean_fractional, REL, &format!("fractional mean {what}"));
    }
}

#[test]
fn weighted_tail_matches_s7() {
    let rows = rows("wvar");
    assert_eq!(rows.len(), 6);
    for r in &rows {
        let what = format!("{} c={}", r.at("name").str(), r.at("c").num());
        let t = weighted_tail(&r.at("pnl").nums(), &r.at("w").nums(), r.at("c").num()).unwrap();
        assert_eq!(t.quantile.to_bits(), r.at("var").num().to_bits(), "quantile {what}");
        near(r.at("es").num(), t.mean, REL, &format!("mean {what}"));
    }
}

#[test]
fn age_weights_match_s7() {
    let rows = rows("age");
    assert_eq!(rows.len(), 1);
    let r = &rows[0];
    let w = age_weights(r.at("n").num() as usize, r.at("lam").num()).unwrap();
    let want = r.at("w").nums();
    assert_eq!(w.len(), want.len());
    for (i, (a, b)) in want.iter().zip(&w).enumerate() {
        near(*a, *b, REL, &format!("weight {i}"));
    }
}

#[test]
fn tail_split_by_position_matches_s7() {
    let rows = rows("comp");
    assert_eq!(rows.len(), 3);
    for r in &rows {
        let n = r.at("n").num() as usize;
        let m = r.at("m").num() as usize;
        let c = r.at("c").num();
        let p = r.at("p").nums(); // n x m, row-major (one row per scenario)
        let cols: Vec<Vec<f64>> = (0..m).map(|j| (0..n).map(|i| p[i * m + j]).collect()).collect();
        let positions = Positions::new(cols.iter().map(Vec::as_slice).collect()).unwrap();
        let ct = positions.component_tail(c).unwrap();
        for (key, got) in [
            ("kth", &ct.kth),
            ("interp", &ct.interp),
            ("esk", &ct.mean_kth),
            ("esf", &ct.mean_fractional),
        ] {
            let want = r.at(key).nums();
            for j in 0..m {
                near(want[j], got[j], REL, &format!("{key} position {j} n={n} c={c}"));
            }
        }
    }
}

#[test]
fn histograms_match_the_shared_vectors_when_present() {
    let Some(file) = vectors("additions.json") else {
        eprintln!("vectors/additions.json is not in this checkout (it comes with Drishti Math 0.4.0): histogram vectors skipped");
        return;
    };
    let tol = file.at("tolerance").at("rel").num();
    let mut checked = 0;
    for case in file.at("cases").arr() {
        if case.at("fn").str() != "histogram" {
            continue;
        }
        let name = case.at("name").str();
        let a = case.at("args").arr();
        let got = histogram(&a[0].nums(), a[1].num() as usize, a[2].num(), a[3].num());
        if case.get("throws").is_some() {
            assert!(got.is_err(), "{name}: expected a refusal");
        } else {
            let h = got.unwrap_or_else(|e| panic!("{name}: {e}"));
            let want = case.at("expect");
            let edges = want.at("edges").nums();
            assert_eq!(edges.len(), h.edges.len(), "{name}: edges");
            for (i, (e, g)) in edges.iter().zip(&h.edges).enumerate() {
                near(*e, *g, tol, &format!("{name}: edge {i}"));
            }
            let counts: Vec<u64> = want.at("counts").nums().iter().map(|&c| c as u64).collect();
            assert_eq!(counts, h.counts, "{name}: counts");
            assert_eq!(want.at("outside").num() as u64, h.outside, "{name}: outside");
        }
        checked += 1;
    }
    assert_eq!(checked, 5, "histogram cases in additions.json");
}
