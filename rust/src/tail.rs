/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! The lower tail of a sample: its quantile and its mean, reported as positive losses. Applied to a vector of scenario P&L (gains
//! positive) at confidence `c` these are the historical value at risk and expected shortfall; the definitions are those of the shared
//! table `s7.jsonl` of the Java reference.
//!
//! With `n` values sorted ascending `s[0] <= ... <= s[n-1]` (worst first) and the tail size `t = n (1 - c)` (snapped to the nearest
//! integer when within `1e-9 max(1, t)` of it, ties to even):
//! - **k-th** quantile: `-s[k-1]` with `k = max(1, ceil t)`;
//! - **interpolated** quantile: `-s[0]` when `floor t < 1`; else with `f = t - floor t`, `-((1-f) s[fl-1] + f s[min(fl, n-1)])`
//!   (`-s[fl-1]` when `f = 0`);
//! - **k-th** tail mean: `-(s[0] + ... + s[k-1]) / k`;
//! - **fractional** tail mean (the mean of the empirical quantile function over `(0, 1-c)`): `-(s[0] + ... + s[fl-1] + f s[fl]) / t`,
//!   `-s[0]` when `t < 1`.
//!
//! Weighted samples: the values sorted ascending (stable), cumulative weights summed left to right, the tail mass `m = (1-c) W`; the
//! quantile is the first value whose cumulative weight reaches `m (1 - 1e-12)`, the tail mean takes the whole weight of the values
//! before it and the rest of the mass from it. Sums follow the library order ([`crate::sum`]).

use crate::error::{refuse, Result};
use crate::quantile::java_double;
use crate::sum::Summer;

/// The four tail figures of one sample at one confidence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tail {
    /// The k-th worst value as a loss.
    pub kth: f64,
    /// The interpolated quantile as a loss.
    pub interp: f64,
    /// The mean of the k worst values as a loss.
    pub mean_kth: f64,
    /// The fractional tail mean as a loss.
    pub mean_fractional: f64,
}

/// The tail size `n (1 - c)`, snapped to an integer when within `1e-9 max(1, t)` of one.
pub fn tail_size(n: usize, c: f64) -> Result<f64> {
    check_confidence(c)?;
    let t = n as f64 * (1.0 - c);
    let r = t.round_ties_even();
    Ok(if (t - r).abs() <= 1e-9 * t.max(1.0) { r } else { t })
}

pub(crate) fn check_confidence(c: f64) -> Result<()> {
    if !(c > 0.0 && c < 1.0) {
        return refuse(format!("the confidence must lie strictly between 0 and 1: {}", java_double(c)));
    }
    Ok(())
}

pub(crate) fn check_values(x: &[f64]) -> Result<()> {
    if x.is_empty() {
        return refuse("a tail needs at least one value");
    }
    if let Some(i) = x.iter().position(|v| !v.is_finite()) {
        return refuse(format!("the values must be finite (index {i}: {})", java_double(x[i])));
    }
    Ok(())
}

/// The positions of the k-th / interpolated rows in a worst-first order of `n` values: `(k, fl, f)`.
pub(crate) fn ranks(n: usize, t: f64) -> (usize, usize, f64) {
    let k = (t.ceil() as usize).clamp(1, n);
    let fl = t.floor() as usize;
    (k, fl, t - fl as f64)
}

/// The four tail figures of values already sorted ascending (worst first); the order is trusted, not checked.
pub fn tail_sorted(s: &[f64], c: f64) -> Result<Tail> {
    check_values(s)?;
    let n = s.len();
    let t = tail_size(n, c)?;
    let (k, fl, f) = ranks(n, t);
    let kth = -s[k - 1];
    let interp = if fl < 1 {
        -s[0]
    } else if f != 0.0 {
        -((1.0 - f) * s[fl - 1] + f * s[fl.min(n - 1)])
    } else {
        -s[fl - 1]
    };
    let mut worst = Summer::new();
    for &v in &s[..k] {
        worst.push(v);
    }
    let mean_kth = -(worst.value() / k as f64);
    let mean_fractional = if t < 1.0 {
        -s[0]
    } else {
        let mut acc = Summer::new();
        for &v in &s[..fl] {
            acc.push(v);
        }
        if f != 0.0 && fl < n {
            acc.push(f * s[fl]);
        }
        -(acc.value() / t)
    };
    Ok(Tail {
        kth,
        interp,
        mean_kth,
        mean_fractional,
    })
}

/// The four tail figures of the values at confidence `c`; empty, non-finite values and a confidence outside (0, 1) are refused.
pub fn tail(x: &[f64], c: f64) -> Result<Tail> {
    check_values(x)?;
    check_confidence(c)?;
    tail_sorted(&crate::quantile::sorted(x), c)
}

/// The quantile and tail mean of a weighted sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightedTail {
    /// The quantile as a loss.
    pub quantile: f64,
    /// The tail mean as a loss.
    pub mean: f64,
}

/// The weighted tail at confidence `c`. Weights must be finite and not negative, with a positive total.
pub fn weighted_tail(x: &[f64], w: &[f64], c: f64) -> Result<WeightedTail> {
    check_values(x)?;
    check_confidence(c)?;
    if w.len() != x.len() {
        return refuse(format!("the values and the weights differ in length: {} and {}", x.len(), w.len()));
    }
    if let Some(i) = w.iter().position(|v| !(v.is_finite() && *v >= 0.0)) {
        return refuse(format!(
            "the weights must be finite and not negative (index {i}: {})",
            java_double(w[i])
        ));
    }
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut total = Summer::new();
    for &v in w {
        total.push(v);
    }
    let total = total.value();
    if total <= 0.0 {
        return refuse("the weights add up to zero: a weighted tail needs a positive total");
    }
    let mass = (1.0 - c) * total;
    let target = mass * (1.0 - 1e-12);
    // cumulative weights left to right; the first that reaches the mass (less a hair) marks the quantile
    let mut cums = Vec::with_capacity(order.len());
    let mut cum = 0.0;
    for &i in &order {
        cum += w[i];
        cums.push(cum);
    }
    let j = cums.iter().position(|&c| c >= target).unwrap_or(order.len() - 1);
    let before = if j > 0 { cums[j - 1] } else { 0.0 };
    let mut acc = Summer::new();
    for &i in &order[..j] {
        acc.push(w[i] * x[i]);
    }
    acc.push((mass - before) * x[order[j]]);
    Ok(WeightedTail {
        quantile: -x[order[j]],
        mean: -(acc.value() / mass),
    })
}

/// Exponential age weights for `n` scenarios, the newest last: `w_i = lam^(n-1-i) (1 - lam) / (1 - lam^n)`, adding up to one.
pub fn age_weights(n: usize, lam: f64) -> Result<Vec<f64>> {
    if !(lam > 0.0 && lam < 1.0) {
        return refuse(format!("the decay must lie strictly between 0 and 1: {}", java_double(lam)));
    }
    let norm = (1.0 - lam) / (1.0 - lam.powf(n as f64));
    Ok((0..n).map(|i| lam.powf((n - 1 - i) as f64) * norm).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hundred_scenarios_by_hand() {
        let pnl: Vec<f64> = (1..=100).map(|i| -(i as f64)).collect(); // losses 1..100
        let t = tail(&pnl, 0.95).unwrap();
        assert_eq!(t.kth, 96.0); // the 5th worst
        assert_eq!(t.interp, 96.0);
        assert_eq!(t.mean_kth, 98.0); // (100 + 99 + 98 + 97 + 96) / 5
        assert_eq!(t.mean_fractional, 98.0);
        let t = tail(&pnl, 0.975).unwrap(); // t = 2.5
        assert_eq!(t.kth, 98.0);
        assert_eq!(t.interp, 98.5);
        assert_eq!(t.mean_kth, 99.0);
        assert_eq!(t.mean_fractional, (100.0 + 99.0 + 0.5 * 98.0) / 2.5);
    }

    #[test]
    fn a_tail_thinner_than_one_value_is_the_worst() {
        let t = tail(&[3.0, -7.0, 1.0], 0.9).unwrap(); // t = 0.3
        assert_eq!((t.kth, t.interp, t.mean_kth, t.mean_fractional), (7.0, 7.0, 7.0, 7.0));
    }

    #[test]
    fn snapping_avoids_an_off_by_one() {
        // 1000 * (1 - 0.99) is 10.000000000000009 in doubles; it is taken as 10
        assert_eq!(tail_size(1000, 0.99).unwrap(), 10.0);
        assert_eq!(tail_size(97, 0.975).unwrap(), 97.0 * (1.0 - 0.975));
    }

    #[test]
    fn equal_weights_give_the_unweighted_kth_figures() {
        let pnl: Vec<f64> = (0..200).map(|i| ((i * 37) % 200) as f64 - 120.0).collect();
        let w = vec![1.0; 200];
        let u = tail(&pnl, 0.95).unwrap();
        let wt = weighted_tail(&pnl, &w, 0.95).unwrap();
        assert_eq!(wt.quantile, u.kth);
        assert!((wt.mean - u.mean_kth).abs() < 1e-12 * u.mean_kth.abs());
    }

    #[test]
    fn refusals() {
        assert!(tail(&[], 0.99).is_err());
        assert!(tail(&[1.0, f64::NAN], 0.99).unwrap_err().message().contains("index 1"));
        assert!(tail(&[1.0], 1.0).is_err());
        assert!(tail(&[1.0], 0.0).is_err());
        assert!(weighted_tail(&[1.0, 2.0], &[1.0], 0.9).is_err());
        assert!(weighted_tail(&[1.0, 2.0], &[1.0, -1.0], 0.9).is_err());
        assert!(weighted_tail(&[1.0, 2.0], &[0.0, 0.0], 0.9).is_err());
        assert!(age_weights(3, 1.0).is_err());
    }
}
