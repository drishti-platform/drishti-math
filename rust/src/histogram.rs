/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Equal-width histograms, as the Java `Moments.histogram` computes them: the same edges, the same bin of every value, the same
//! refusals.

use crate::error::{alloc, refuse, Result};
use crate::quantile::java_double;

/// A histogram of equal-width bins.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    /// The `bins + 1` edges, ascending; edge `i` is `lo + i (hi - lo) / bins` and the last is `hi`.
    pub edges: Vec<f64>,
    /// The number of values in each bin.
    pub counts: Vec<u64>,
    /// The number of values below the first edge or above the last.
    pub outside: u64,
}

/// The most bins a histogram may ask for; more is refused before anything is allocated.
pub const MAX_BINS: usize = 1 << 20;

/// A histogram of `bins` equal-width bins over `[lo, hi]`; NaN for `lo` or `hi` takes the values' own minimum or maximum. Bin `i`
/// counts the values with `edge_i <= v < edge_{i+1}`, the last bin also holding `hi`; values outside the range are counted only in
/// `outside`. A single repeated value with no range given gets `[v - 0.5, v + 0.5]`; with one bound given and equal to the data's,
/// the other is set 1 beyond it: a given bound is never changed. Bounds of opposite sign whose distance overflows a double take the
/// `huge` path (width `hi/bins - lo/bins`, edges `lo (1-t) + hi t`), so every edge stays finite. NaN in the values is refused, as are
/// no values without both bounds and more than [`MAX_BINS`] bins.
pub fn histogram(x: &[f64], bins: usize, lo: f64, hi: f64) -> Result<Histogram> {
    if bins < 1 {
        return refuse(format!("bins must be at least 1: {bins}"));
    }
    if bins > MAX_BINS {
        return refuse(format!("bins must be at most {MAX_BINS}: {bins}"));
    }
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v.is_nan() {
            return refuse(format!("a histogram of data with a NaN is refused (index {i})"));
        }
        min = java_min(min, v);
        max = java_max(max, v);
    }
    let own = lo.is_nan() || hi.is_nan();
    if own && x.is_empty() {
        return refuse("a histogram of no values needs lo and hi");
    }
    let mut from = if lo.is_nan() { min } else { lo };
    let mut to = if hi.is_nan() { max } else { hi };
    if !from.is_finite() || !to.is_finite() || to < from {
        return refuse(format!(
            "the histogram range must be finite with lo <= hi: {}, {}",
            java_double(from),
            java_double(to)
        ));
    }
    if from == to {
        if !own {
            return refuse(format!("the histogram range is empty: {}", java_double(from)));
        }
        if !lo.is_nan() {
            to += 1.0;
        } else if !hi.is_nan() {
            from -= 1.0;
        } else {
            from -= 0.5;
            to += 0.5;
        }
    }
    let nb = bins as f64;
    let huge = !(to - from).is_finite(); // bounds of opposite sign near the largest double
    let width = if huge { to / nb - from / nb } else { (to - from) / nb };
    let mut edges = alloc(bins + 1, 0.0)?;
    for (i, e) in edges.iter_mut().enumerate() {
        let t = i as f64 / nb;
        *e = if i == bins {
            to
        } else if huge {
            from * (1.0 - t) + to * t
        } else {
            from + i as f64 * width
        };
    }
    let mut counts = alloc(bins, 0u64)?;
    let mut outside = 0u64;
    let last = bins as i64 - 1;
    for &v in x {
        if v < from || v > to {
            outside += 1;
            continue;
        }
        // as Java: (int) Math.min(bins - 1, Math.floor(...)), then walked to the bin the edges give (the start may be -1 on the huge path)
        let mut b: i64 = if v == to {
            last
        } else {
            let pos = if huge { v / width - from / width } else { (v - from) / width };
            (last as f64).min(pos.floor()) as i32 as i64
        };
        while b > 0 && v < edges[b as usize] {
            b -= 1;
        }
        while b < last && v >= edges[(b + 1) as usize] {
            b += 1;
        }
        counts[b as usize] += 1;
    }
    Ok(Histogram { edges, counts, outside })
}

/// `Math.min` of Java: `-0.0` is smaller than `0.0` (NaN cannot reach here).
fn java_min(a: f64, b: f64) -> f64 {
    if a.total_cmp(&b).is_le() {
        a
    } else {
        b
    }
}

/// `Math.max` of Java: `0.0` is larger than `-0.0`.
fn java_max(a: f64, b: f64) -> f64 {
    if a.total_cmp(&b).is_ge() {
        a
    } else {
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_cases_of_the_shared_vectors() {
        let h = histogram(&[2.0, 2.0, 2.0], 2, f64::NAN, f64::NAN).unwrap();
        assert_eq!((h.edges, h.counts, h.outside), (vec![1.5, 2.0, 2.5], vec![0, 3], 0));
        let h = histogram(&[0.0, 4.0, 8.0], 2, 0.0, 8.0).unwrap();
        assert_eq!((h.edges, h.counts, h.outside), (vec![0.0, 4.0, 8.0], vec![1, 2], 0));
        assert!(histogram(&[1.0, f64::NAN], 2, f64::NAN, f64::NAN).is_err());
    }

    #[test]
    fn outside_and_refusals() {
        let h = histogram(&[-1.0, 0.0, 0.5, 1.0, 2.0], 4, 0.0, 1.0).unwrap();
        assert_eq!(h.counts, vec![1, 0, 1, 1]);
        assert_eq!(h.outside, 2);
        assert!(histogram(&[1.0], 0, 0.0, 1.0).is_err());
        assert!(histogram(&[], 3, f64::NAN, 1.0).is_err());
        assert!(histogram(&[1.0], 3, 2.0, 1.0).is_err());
        assert!(histogram(&[1.0], 3, 1.0, 1.0).unwrap_err().message().contains("empty"));
        assert_eq!(histogram(&[], 2, 0.0, 1.0).unwrap().counts, vec![0, 0]);
    }

    #[test]
    fn every_value_lands_between_its_edges() {
        let x: Vec<f64> = (0..10_000)
            .map(|i| ((i as f64) * 0.618_033_988_749_895).fract() * 7.3 - 2.1)
            .collect();
        let h = histogram(&x, 37, f64::NAN, f64::NAN).unwrap();
        assert_eq!(h.counts.iter().sum::<u64>(), 10_000);
        assert_eq!(h.outside, 0);
    }
}
