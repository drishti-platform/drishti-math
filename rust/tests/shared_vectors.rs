/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! The tail kernels against the shared s7 table (written by numpy from the definitions in `tools/math_tables.py s7`; the tail
//! kernels have no Java twin in drishti-math), read in place from `java/math-core/src/test/resources/tables/s7.jsonl`, plus the edge
//! rows of `rust/vectors/s7-additions.jsonl` from the same formulations.
//!
//! Tolerance: 1e-12 relative (scaled by `max(1, |expected|)`), as the Java table tests use; the selected order statistics are exact.
//! Native results are never compared bit for bit here (`age_weights` calls the system's `powf`).

mod common;

use common::{kernel_rows, near, table, Json};
use drishti_math_kernel::positions::Positions;
use drishti_math_kernel::tail::{age_weights, tail, weighted_tail};

const REL: f64 = 1e-12;

/// The rows of one kind from the shared s7 table and from the edge rows in `rust/vectors/s7-additions.jsonl` (same numpy formulations).
fn rows(kind: &str) -> Vec<Json> {
    table("s7.jsonl")
        .into_iter()
        .chain(kernel_rows("s7-additions.jsonl"))
        .filter(|r| r.at("k").str() == kind)
        .collect()
}

#[test]
fn tail_of_a_sample_matches_s7() {
    let rows = rows("var");
    assert_eq!(rows.len(), 16 + 8);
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
    assert_eq!(rows.len(), 6 + 4);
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
    assert_eq!(rows.len(), 3 + 2);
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
