/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Exact sample quantiles under the nine rules of Hyndman and Fan (1996), as the Java `Quantiles` computes them: the same positions,
//! the same fuzz, the same blend, the same refusals. Values are ordered by the IEEE total order (`-0.0` before `0.0`); a NaN among the
//! values is refused.

use crate::canonical;
use crate::error::{refuse, room, Result};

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

/// A copy of the values sorted ascending in the IEEE total order, every NaN made canonical first (so NaNs, last, never differ by
/// payload). The quantile functions refuse NaN; this sort keeps them.
pub fn sorted(x: &[f64]) -> Result<Vec<f64>> {
    let mut s = room(x.len())?;
    s.extend(x.iter().map(|&v| canonical(v)));
    s.sort_unstable_by(f64::total_cmp);
    Ok(s)
}

/// The quantile of `p` (0..1) of the values under the rule. Selects the one or two order statistics it needs (O(n) expected), with
/// the same bits a full sort gives: values equal in the total order have equal bits.
pub fn quantile(x: &[f64], p: f64, rule: QuantileRule) -> Result<f64> {
    let n = x.len();
    let (j, h) = plan(n, p, rule)?;
    refuse_nan(x)?;
    let lo = j.clamp(1, n as i64) as usize;
    let hi = (j + 1).clamp(1, n as i64) as usize;
    let mut s = room(n)?;
    s.extend_from_slice(x);
    let (_, &mut a, right) = s.select_nth_unstable_by(lo - 1, f64::total_cmp);
    let b = if hi > lo {
        right.iter().copied().min_by(f64::total_cmp).unwrap_or(a)
    } else {
        a
    };
    Ok(canonical(blend(j, h, n, |k| if k == lo { a } else { b })))
}

/// Several quantiles of the same values, from one sort.
pub fn quantiles(x: &[f64], p: &[f64], rule: QuantileRule) -> Result<Vec<f64>> {
    refuse_nan(x)?;
    let s = sorted(x)?;
    let mut out = room(p.len())?;
    for &q in p {
        let (j, h) = plan(s.len(), q, rule)?;
        out.push(canonical(blend(j, h, s.len(), |k| s[k - 1])));
    }
    Ok(out)
}

/// The quantile of values already sorted ascending; the order is trusted, not checked. A NaN read or made (`-inf` blended with
/// `+inf`) comes out canonical.
pub fn quantile_sorted(sorted: &[f64], p: f64, rule: QuantileRule) -> Result<f64> {
    let (j, h) = plan(sorted.len(), p, rule)?;
    Ok(canonical(blend(j, h, sorted.len(), |k| sorted[k - 1])))
}

/// The median: the quantile of 0.5 under R7.
pub fn median(x: &[f64]) -> Result<f64> {
    quantile(x, 0.5, QuantileRule::R7)
}

/// A double written as Java's `Double.toString` writes it (shortest digits that read back to the same double; plain decimal for
/// `1e-3 <= |v| < 1e7`, else `d.dddE±n`), so refusal words carry the value as the Java twin's words do.
pub(crate) fn java_double(v: f64) -> String {
    if v.is_nan() {
        return "NaN".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let sign = if v < 0.0 { "-" } else { "" };
    let mut sci = format!("{:e}", v.abs()); // shortest round-trip digits: d[.ddd]e[-]n
    if !sci.contains('.') {
        // Java writes at least two digits, the two-digit decimal nearest the exact value (4.9E-324, not 5.0E-324)
        let two = format!("{:.1e}", v.abs());
        if two.parse::<f64>() == Ok(v.abs()) {
            sci = two;
        }
    }
    let (mant, exp) = sci.split_once('e').expect("LowerExp writes an exponent");
    let exp: i32 = exp.parse().expect("a decimal exponent");
    let mut digits: String = mant.chars().filter(|c| *c != '.').collect();
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop(); // "1.0" from the two-digit form is the digit 1; the layout below adds ".0" where Java does
    }
    let a = v.abs();
    if (1e-3..1e7).contains(&a) {
        if exp >= 0 {
            let int_len = exp as usize + 1;
            let (int_part, frac) = if digits.len() > int_len {
                (digits[..int_len].to_string(), digits[int_len..].to_string())
            } else {
                (format!("{digits:0<int_len$}"), "0".to_string())
            };
            format!("{sign}{int_part}.{frac}")
        } else {
            format!("{sign}0.{}{digits}", "0".repeat((-exp - 1) as usize))
        }
    } else {
        let frac = if digits.len() > 1 { &digits[1..] } else { "0" };
        format!("{sign}{}.{frac}E{exp}", &digits[..1])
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
        let s = sorted(&x).unwrap();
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
    fn doubles_are_written_as_java_writes_them() {
        for (v, w) in [
            (1e-7, "1.0E-7"),
            (-1e16, "-1.0E16"),
            (1.5, "1.5"),
            (100.0, "100.0"),
            (1e7, "1.0E7"),
            (9999999.0, "9999999.0"),
            (0.001, "0.001"),
            (0.0001, "1.0E-4"),
            (12345678.9, "1.23456789E7"),
            (-0.0, "-0.0"),
            (f64::NAN, "NaN"),
            (f64::NEG_INFINITY, "-Infinity"),
            (1.7976931348623157e308, "1.7976931348623157E308"),
            (4.9e-324, "4.9E-324"),
        ] {
            assert_eq!(java_double(v), w);
        }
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
