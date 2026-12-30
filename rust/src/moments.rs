/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Count, mean, minimum, maximum and variances, as the Java `MomentsAccumulator` computes them (so `Moments.summary` is the twin, bit
//! for bit): the values are taken in blocks of 128; the first value is the shift (0 when it is not finite); each block gives its count,
//! mean about the shift (`sum (v - shift)` left to right, divided by the count) and `M2 = sum (v - shift - mean_b)^2` left to right;
//! blocks are combined in arrival order by Pébay's formulas (`delta = mean_b - mean`, `M2 += M2_b + delta^2 n_a n_b / n`,
//! `mean += delta n_b / n`). Sample variance `M2 / (n - 1)` (NaN for fewer than two values), population variance `M2 / n`. A NaN
//! among the values makes every figure NaN; no values make every figure NaN with count 0. Minimum and maximum order `-0.0` before
//! `0.0` (Java's `Math.min` / `Math.max`).

use crate::column::{Column, Mask};
use crate::error::{refuse, Result};
use crate::sum::BLOCK;

/// The figures of a set of values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moments {
    /// The number of values.
    pub count: u64,
    /// The arithmetic mean.
    pub mean: f64,
    /// The smallest value.
    pub min: f64,
    /// The largest value.
    pub max: f64,
    /// `M2 / (n - 1)`.
    pub var_sample: f64,
    /// `M2 / n`.
    pub var_population: f64,
}

/// `Math.min` of Java: NaN wins; `-0.0` is below `0.0`.
#[inline]
pub(crate) fn java_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a.total_cmp(&b).is_le() {
        a
    } else {
        b
    }
}

/// `Math.max` of Java: NaN wins; `0.0` is above `-0.0`.
#[inline]
pub(crate) fn java_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a.total_cmp(&b).is_ge() {
        a
    } else {
        b
    }
}

/// The running accumulator (Java `MomentsAccumulator` without the third and fourth moments, which change nothing here).
#[derive(Debug, Clone)]
pub struct MomentsAcc {
    n: u64,
    shift: f64,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
    nan: bool,
    pending: [f64; BLOCK],
    np: usize,
}

impl Default for MomentsAcc {
    fn default() -> Self {
        Self::new()
    }
}

impl MomentsAcc {
    /// An empty accumulator.
    pub fn new() -> Self {
        MomentsAcc {
            n: 0,
            shift: 0.0,
            mean: 0.0,
            m2: 0.0,
            min: f64::NAN,
            max: f64::NAN,
            nan: false,
            pending: [0.0; BLOCK],
            np: 0,
        }
    }

    /// Adds one value.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.pending[self.np] = x;
        self.np += 1;
        if self.np == BLOCK {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.np == 0 {
            return;
        }
        let m = self.np;
        self.np = 0;
        let p = &self.pending[..m];
        if self.n == 0 {
            self.shift = if p[0].is_finite() { p[0] } else { 0.0 };
        }
        let shift = self.shift;
        let mut s = 0.0;
        let mut lo = p[0];
        let mut hi = p[0];
        for &v in p {
            s += v - shift;
            if v.is_nan() {
                self.nan = true;
            }
            lo = java_min(lo, v);
            hi = java_max(hi, v);
        }
        let bm = s / m as f64;
        let mut b2 = 0.0;
        for &v in p {
            let d = v - shift - bm;
            b2 += d * d;
        }
        self.combine(m as u64, bm, b2, lo, hi);
    }

    fn combine(&mut self, nb: u64, mean_b: f64, m2_b: f64, lo: f64, hi: f64) {
        if self.n == 0 {
            self.n = nb;
            self.mean = mean_b;
            self.m2 = m2_b;
            self.min = lo;
            self.max = hi;
            return;
        }
        let na = self.n as f64;
        let nbd = nb as f64;
        let nn = na + nbd;
        let d = mean_b - self.mean;
        let d2 = d * d;
        let nm2 = self.m2 + m2_b + d2 * na * nbd / nn;
        self.mean += d * nbd / nn;
        self.m2 = nm2;
        self.n += nb;
        self.min = java_min(self.min, lo);
        self.max = java_max(self.max, hi);
    }

    /// The figures of the values added so far (the accumulator is left unchanged).
    pub fn result(&self) -> Moments {
        let mut c = self.clone();
        c.flush();
        let nan = f64::NAN;
        if c.n == 0 {
            return Moments {
                count: 0,
                mean: nan,
                min: nan,
                max: nan,
                var_sample: nan,
                var_population: nan,
            };
        }
        if c.nan {
            return Moments {
                count: c.n,
                mean: nan,
                min: nan,
                max: nan,
                var_sample: nan,
                var_population: nan,
            };
        }
        let nd = c.n as f64;
        Moments {
            count: c.n,
            mean: c.mean + c.shift,
            min: c.min,
            max: c.max,
            var_sample: if c.n > 1 { c.m2 / (nd - 1.0) } else { nan },
            var_population: c.m2 / nd,
        }
    }
}

fn check_mask(mask: Option<&Mask>, rows: usize) -> Result<()> {
    if let Some(m) = mask {
        if m.len() != rows {
            return refuse(format!("the mask has {} rows, the column {rows}", m.len()));
        }
    }
    Ok(())
}

/// The figures of the present values of a column (and of the rows a mask sets).
pub fn moments(values: Column<'_>, mask: Option<&Mask>) -> Result<Moments> {
    check_mask(mask, values.len())?;
    let mut a = MomentsAcc::new();
    for i in 0..values.len() {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        if let Some(v) = values.get(i) {
            a.push(v);
        }
    }
    Ok(a.result())
}

/// The smallest and largest present value and their count, as `Math.min` / `Math.max` fold them (a NaN gives NaN; none gives NaN
/// and count 0).
pub fn minmax(values: Column<'_>, mask: Option<&Mask>) -> Result<(f64, f64, u64)> {
    check_mask(mask, values.len())?;
    let (mut lo, mut hi, mut n) = (f64::NAN, f64::NAN, 0u64);
    for i in 0..values.len() {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        if let Some(v) = values.get(i) {
            if n == 0 {
                lo = v;
                hi = v;
            } else {
                lo = java_min(lo, v);
                hi = java_max(hi, v);
            }
            n += 1;
        }
    }
    Ok((lo, hi, n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_sets_by_hand() {
        let m = moments(Column::dense(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]), None).unwrap();
        assert_eq!((m.count, m.mean, m.min, m.max, m.var_population), (8, 5.0, 2.0, 9.0, 4.0));
        assert_eq!(m.var_sample, 32.0 / 7.0);
        let one = moments(Column::dense(&[3.5]), None).unwrap();
        assert_eq!((one.mean, one.var_population), (3.5, 0.0));
        assert!(one.var_sample.is_nan());
        let none = moments(Column::dense(&[]), None).unwrap();
        assert_eq!(none.count, 0);
        assert!(none.mean.is_nan());
        let nan = moments(Column::dense(&[1.0, f64::NAN]), None).unwrap();
        assert!(nan.mean.is_nan() && nan.min.is_nan());
    }

    #[test]
    fn large_mean_keeps_its_digits() {
        let x: Vec<f64> = (0..1000).map(|i| 1e9 + (i % 7) as f64).collect();
        let m = moments(Column::dense(&x), None).unwrap();
        let exact_mean = 1e9 + (0..1000).map(|i| (i % 7) as f64).sum::<f64>() / 1000.0;
        assert!((m.mean - exact_mean).abs() < 1e-6);
        assert!(m.var_sample > 3.9 && m.var_sample < 4.1);
    }

    #[test]
    fn minmax_signed_zeros_nulls_and_mask() {
        let v = [0.0, -0.0, 3.0, -2.0, 9.0];
        let bits = [0b0_1111u8];
        let (lo, hi, n) = minmax(Column::new(&v, Some(&bits)).unwrap(), None).unwrap();
        assert_eq!((lo, hi, n), (-2.0, 3.0, 4));
        let (lo, hi, _) = minmax(Column::dense(&v[..2]), None).unwrap();
        assert_eq!((lo.to_bits(), hi.to_bits()), ((-0.0f64).to_bits(), 0.0f64.to_bits()));
        let m = Mask::from_bools(&[false, false, false, false, true]);
        assert_eq!(minmax(Column::dense(&v), Some(&m)).unwrap(), (9.0, 9.0, 1));
        assert!(minmax(Column::dense(&[1.0, f64::NAN, 0.0]), None).unwrap().0.is_nan());
        assert!(minmax(Column::dense(&v), Some(&Mask::all(2))).is_err());
    }
}
