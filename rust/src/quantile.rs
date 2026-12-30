/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Exact sample quantiles under the nine rules of Hyndman and Fan (1996), as the Java `Quantiles` computes them: the same positions,
//! the same fuzz, the same blend, the same refusals. Values are ordered by the IEEE total order (`-0.0` before `0.0`); a NaN among the
//! values is refused.

use crate::error::{refuse, Result};

const FUZZ: f64 = 4.0 * f64::EPSILON;

/// The nine sample quantile definitions, numbered as in Hyndman and Fan and in R's `quantile(type = )`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantileRule {
    /// Inverse of the empirical distribution function: `x(ceil(n p))`.
    R1,
    /// As R1 but the average of the two neighbours where `n p` is an integer.
    R2,
    /// Nearest even order statistic.
    R3,
    /// Linear interpolation of the empirical distribution function: `h = n p`.
    R4,
    /// `h = n p + 1/2`.
    R5,
    /// `h = (n + 1) p`.
    R6,
    /// `h = (n - 1) p + 1` (the default of R and NumPy).
    R7,
    /// `h = (n + 1/3) p + 1/3`.
    R8,
    /// `h = (n + 1/4) p + 3/8`.
    R9,
}

impl QuantileRule {
    /// All nine rules in order.
    pub const ALL: [QuantileRule; 9] = [
        QuantileRule::R1,
        QuantileRule::R2,
        QuantileRule::R3,
        QuantileRule::R4,
        QuantileRule::R5,
        QuantileRule::R6,
        QuantileRule::R7,
        QuantileRule::R8,
        QuantileRule::R9,
    ];

    fn params(self) -> (f64, f64, u8) {
        match self {
            QuantileRule::R1 => (0.0, 0.0, 1),
            QuantileRule::R2 => (0.0, 0.0, 2),
            QuantileRule::R3 => (0.0, 0.0, 3),
            QuantileRule::R4 => (0.0, 1.0, 0),
            QuantileRule::R5 => (0.5, 0.5, 0),
            QuantileRule::R6 => (0.0, 0.0, 0),
            QuantileRule::R7 => (1.0, 1.0, 0),
            QuantileRule::R8 => (1.0 / 3.0, 1.0 / 3.0, 0),
            QuantileRule::R9 => (3.0 / 8.0, 3.0 / 8.0, 0),
        }
    }
}

/// The position of a quantile: order statistics `j` and `j + 1` (1-based, clamped later) and the weight `h` of the second.
fn plan(n: usize, p: f64, rule: QuantileRule) -> Result<(i64, f64)> {
    if n < 1 {
        return refuse("a quantile needs at least one value");
    }
    if !(0.0..=1.0).contains(&p) {
        return refuse(format!("the probability must lie in [0, 1]: {}", java_double(p)));
    }
    let nf = n as f64;
    let (a, b, discrete) = rule.params();
    if discrete != 0 {
        let nppm = if rule == QuantileRule::R3 { nf * p - 0.5 } else { nf * p };
        let j = (nppm + FUZZ).floor();
        let h = match discrete {
            1 => {
                if nppm > j {
                    1.0
                } else {
                    0.0
                }
            }
            2 => ((if nppm > j { 1.0 } else { 0.0 }) + 1.0) / 2.0,
            _ => {
                if nppm != j || (j as i64) & 1 == 1 {
                    1.0
                } else {
                    0.0
                }
            }
        };
        return Ok((j as i64, h));
    }
    let nppm = a + p * ((n as i64 + 1) as f64 - a - b);
    let j = (nppm + FUZZ).floor();
    let mut h = nppm - j;
    if h.abs() < FUZZ {
        h = 0.0;
    }
    Ok((j as i64, h))
}

fn blend(j: i64, h: f64, n: usize, order: impl Fn(usize) -> f64) -> f64 {
    let n = n as i64;
    let lo = j.clamp(1, n);
    let hi = (j + 1).clamp(1, n);
    if h == 0.0 || lo == hi {
        return order(lo as usize);
    }
    if h == 1.0 {
        return order(hi as usize);
    }
    let a = order(lo as usize);
    let b = order(hi as usize);
    if a == b {
        a
    } else {
        (1.0 - h) * a + h * b
    }
}

fn refuse_nan(x: &[f64]) -> Result<()> {
    if x.iter().any(|v| v.is_nan()) {
        return refuse("the values contain NaN: a quantile of data with a hole is refused");
    }
    Ok(())
}

/// A copy of the values sorted ascending in the IEEE total order.
pub fn sorted(x: &[f64]) -> Vec<f64> {
    let mut s = x.to_vec();
    s.sort_unstable_by(f64::total_cmp);
    s
}

/// The quantile of `p` (0..1) of the values under the rule.
pub fn quantile(x: &[f64], p: f64, rule: QuantileRule) -> Result<f64> {
    let (j, h) = plan(x.len(), p, rule)?;
    refuse_nan(x)?;
    let s = sorted(x);
    Ok(blend(j, h, s.len(), |k| s[k - 1]))
}

/// Several quantiles of the same values, from one sort.
pub fn quantiles(x: &[f64], p: &[f64], rule: QuantileRule) -> Result<Vec<f64>> {
    refuse_nan(x)?;
    let s = sorted(x);
    p.iter()
        .map(|&q| {
            let (j, h) = plan(s.len(), q, rule)?;
            Ok(blend(j, h, s.len(), |k| s[k - 1]))
        })
        .collect()
}

/// The quantile of values already sorted ascending; the order is trusted, not checked.
pub fn quantile_sorted(sorted: &[f64], p: f64, rule: QuantileRule) -> Result<f64> {
    let (j, h) = plan(sorted.len(), p, rule)?;
    Ok(blend(j, h, sorted.len(), |k| sorted[k - 1]))
}

/// The median: the quantile of 0.5 under R7.
pub fn median(x: &[f64]) -> Result<f64> {
    quantile(x, 0.5, QuantileRule::R7)
}

/// A double written as Java writes it in messages, for the few cases a message carries a value (NaN, infinities, plain numbers).
pub(crate) fn java_double(v: f64) -> String {
    if v.is_nan() {
        "NaN".into()
    } else if v == f64::INFINITY {
        "Infinity".into()
    } else if v == f64::NEG_INFINITY {
        "-Infinity".into()
    } else {
        format!("{v:?}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values_by_hand() {
        // the same cases as QuantilesTest.knownValuesByHand of the Java reference
        let x = [10.0, 20.0, 30.0, 40.0];
        assert_eq!(quantile(&x, 0.5, QuantileRule::R1).unwrap(), 20.0);
        assert_eq!(quantile(&x, 0.5, QuantileRule::R2).unwrap(), 25.0);
        assert_eq!(quantile(&x, 0.5, QuantileRule::R3).unwrap(), 20.0);
        assert_eq!(quantile(&x, 0.5, QuantileRule::R4).unwrap(), 20.0);
        assert_eq!(quantile(&x, 0.5, QuantileRule::R7).unwrap(), 25.0);
        assert_eq!(quantile(&x, 0.0, QuantileRule::R7).unwrap(), 10.0);
        assert_eq!(quantile(&x, 1.0, QuantileRule::R7).unwrap(), 40.0);
        assert_eq!(quantile(&x, 1.0, QuantileRule::R6).unwrap(), 40.0);
        assert_eq!(median(&x).unwrap(), 25.0);
        let pnl: Vec<f64> = (1..=100).map(|i| i as f64).collect();
        assert_eq!(quantile(&pnl, 0.05, QuantileRule::R1).unwrap(), 5.0);
        assert!((quantile(&pnl, 0.05, QuantileRule::R7).unwrap() - 5.95).abs() < 1e-12);
    }

    #[test]
    fn several_and_sorted_agree_with_one() {
        let x: Vec<f64> = (0..501).map(|i| ((i * 7919) % 1009) as f64 * 0.37 - 150.0).collect();
        let p = [0.0, 0.001, 0.01, 0.25, 0.5, 0.975, 0.999, 1.0];
        let s = sorted(&x);
        for rule in QuantileRule::ALL {
            let many = quantiles(&x, &p, rule).unwrap();
            for (i, &q) in p.iter().enumerate() {
                let one = quantile(&x, q, rule).unwrap();
                assert_eq!(one.to_bits(), many[i].to_bits(), "{rule:?} p={q}");
                assert_eq!(one.to_bits(), quantile_sorted(&s, q, rule).unwrap().to_bits());
            }
        }
    }

    #[test]
    fn total_order_puts_negative_zero_first() {
        assert_eq!(
            quantile(&[0.0, -0.0], 0.0, QuantileRule::R1).unwrap().to_bits(),
            (-0.0f64).to_bits()
        );
        assert_eq!(quantile(&[0.0, -0.0], 1.0, QuantileRule::R1).unwrap().to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn refusals_in_words() {
        assert_eq!(
            quantile(&[1.0, f64::NAN], 0.5, QuantileRule::R7).unwrap_err().message(),
            "the values contain NaN: a quantile of data with a hole is refused"
        );
        assert_eq!(
            quantile(&[], 0.5, QuantileRule::R7).unwrap_err().message(),
            "a quantile needs at least one value"
        );
        assert!(quantile(&[1.0, 2.0], 1.5, QuantileRule::R7).is_err());
        assert!(quantile(&[1.0, 2.0], f64::NAN, QuantileRule::R7)
            .unwrap_err()
            .message()
            .contains("NaN"));
        assert!(quantile(&[1.0, 2.0], -0.1, QuantileRule::R7)
            .unwrap_err()
            .message()
            .contains("[0, 1]"));
    }
}
