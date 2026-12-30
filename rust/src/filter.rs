/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Row masks: from a comparison of a column with a number, from a range, from a set of attribute codes; and the rows a mask keeps.
//! A missing row is never kept (null is false). Comparisons are IEEE: a NaN value satisfies only "not equal".

use crate::column::{Column, Keys, Mask};
use crate::error::{refuse, room, Result};

/// A comparison of a value with a number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    /// `v < x`
    Lt,
    /// `v <= x`
    Le,
    /// `v > x`
    Gt,
    /// `v >= x`
    Ge,
    /// `v == x`
    Eq,
    /// `v != x`
    Ne,
}

impl Cmp {
    #[inline]
    fn holds(self, v: f64, x: f64) -> bool {
        match self {
            Cmp::Lt => v < x,
            Cmp::Le => v <= x,
            Cmp::Gt => v > x,
            Cmp::Ge => v >= x,
            Cmp::Eq => v == x,
            Cmp::Ne => v != x,
        }
    }
}

/// The rows whose value compares with `x` as asked.
pub fn compare(values: Column<'_>, op: Cmp, x: f64) -> Result<Mask> {
    let mut m = Mask::try_none(values.len())?;
    for i in 0..values.len() {
        if values.get(i).is_some_and(|v| op.holds(v, x)) {
            m.set(i, true);
        }
    }
    Ok(m)
}

/// The rows whose value lies in `[lo, hi]` (both ends included); an empty or NaN range keeps nothing.
pub fn between(values: Column<'_>, lo: f64, hi: f64) -> Result<Mask> {
    let mut m = Mask::try_none(values.len())?;
    for i in 0..values.len() {
        if values.get(i).is_some_and(|v| v >= lo && v <= hi) {
            m.set(i, true);
        }
    }
    Ok(m)
}

/// The rows whose code is one of `wanted`.
pub fn keys_in(keys: Keys<'_>, wanted: &[u32]) -> Result<Mask> {
    let mut set: Vec<u32> = room(wanted.len())?;
    set.extend_from_slice(wanted);
    set.sort_unstable();
    set.dedup();
    let mut m = Mask::try_none(keys.len())?;
    for i in 0..keys.len() {
        if keys.get(i).is_some_and(|k| set.binary_search(&k).is_ok()) {
            m.set(i, true);
        }
    }
    Ok(m)
}

/// The rows that are present.
pub fn present(values: Column<'_>) -> Result<Mask> {
    let mut m = Mask::try_none(values.len())?;
    for i in 0..values.len() {
        if values.is_valid(i) {
            m.set(i, true);
        }
    }
    Ok(m)
}

/// The present values of the rows the mask keeps, in row order.
pub fn select(values: Column<'_>, mask: &Mask) -> Result<Vec<f64>> {
    if mask.len() != values.len() {
        return refuse(format!("the mask has {} rows, the column {}", mask.len(), values.len()));
    }
    let mut out = room(mask.count())?;
    for i in 0..values.len() {
        if mask.get(i) {
            if let Some(v) = values.get(i) {
                out.push(v);
            }
        }
    }
    Ok(out)
}

/// The row numbers the mask keeps, ascending.
pub fn indices(mask: &Mask) -> Result<Vec<usize>> {
    let mut out = room(mask.count())?;
    out.extend((0..mask.len()).filter(|&i| mask.get(i)));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparisons_treat_missing_rows_as_false() {
        let v = [1.0, 2.0, f64::NAN, 4.0, 5.0];
        let bits = [0b1_0111u8]; // row 3 missing
        let c = Column::new(&v, Some(&bits)).unwrap();
        assert_eq!(compare(c, Cmp::Gt, 1.5).unwrap().to_bools(), [false, true, false, false, true]);
        assert_eq!(compare(c, Cmp::Le, 2.0).unwrap().to_bools(), [true, true, false, false, false]);
        assert_eq!(compare(c, Cmp::Eq, 2.0).unwrap().count(), 1);
        assert_eq!(compare(c, Cmp::Ne, 2.0).unwrap().to_bools(), [true, false, true, false, true]);
        assert_eq!(compare(c, Cmp::Lt, 5.0).unwrap().count(), 2);
        assert_eq!(compare(c, Cmp::Ge, 5.0).unwrap().count(), 1);
        assert_eq!(between(c, 2.0, 5.0).unwrap().to_bools(), [false, true, false, false, true]);
        assert_eq!(present(c).unwrap().count(), 4);
    }

    #[test]
    fn select_and_keys() {
        let v = [10.0, 20.0, 30.0, 40.0];
        let codes = [3u32, 1, 3, 2];
        let kbits = [0b1011u8]; // row 2 missing
        let m = keys_in(Keys::new(&codes, Some(&kbits)).unwrap(), &[3, 2, 3]).unwrap();
        assert_eq!(m.to_bools(), [true, false, false, true]);
        assert_eq!(select(Column::dense(&v), &m).unwrap(), vec![10.0, 40.0]);
        assert_eq!(indices(&m).unwrap(), vec![0, 3]);
        assert!(select(Column::dense(&v[..3]), &m).is_err());
    }
}
