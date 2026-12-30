/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Row orders: `argsort`, `topk`, `rank` and the gathers that apply an order.
//!
//! **The order of one key.** Numbers ascend in the total order of the Java `TotalOrder` / `Sorting` (Rust `total_cmp` after every
//! NaN is made the canonical NaN): `-inf < … < -0.0 < 0.0 < … < +inf < NaN`, every NaN equal to every other; `descending` reverses
//! that order (NaN first). A missing value is placed before every value (`nulls_first`) or after every
//! value, whatever the direction. **Several keys** (at most 4) are compared in turn; rows equal on every key keep their row order
//! (the sort is stable). The sort allocates nothing beyond the answer (an unstable sort with the row number as the last key).

use std::cmp::Ordering;

use crate::column::{Column, Ints, Keys, Mask};
use crate::error::{alloc, refuse, room, Result};

/// The most keys of one order.
pub const MAX_KEYS: usize = 4;

/// The values of one key.
#[derive(Debug, Clone, Copy)]
pub enum KeyValues<'a> {
    /// `f64`
    F64(Column<'a>),
    /// `i64`
    I64(Ints<'a>),
    /// `u32` (a code or a rank: ascending by the number)
    U32(Keys<'a>),
}

impl KeyValues<'_> {
    fn len(&self) -> usize {
        match self {
            KeyValues::F64(c) => c.len(),
            KeyValues::I64(c) => c.len(),
            KeyValues::U32(c) => c.len(),
        }
    }

    fn present(&self, i: usize) -> bool {
        match self {
            KeyValues::F64(c) => c.is_valid(i),
            KeyValues::I64(c) => c.get(i).is_some(),
            KeyValues::U32(c) => c.get(i).is_some(),
        }
    }

    /// Ascending comparison of two present rows.
    fn cmp_present(&self, a: usize, b: usize) -> Ordering {
        match self {
            KeyValues::F64(c) => cmp_f64(c.values()[a], c.values()[b]),
            KeyValues::I64(c) => c.get(a).cmp(&c.get(b)),
            KeyValues::U32(c) => c.get(a).cmp(&c.get(b)),
        }
    }
}

/// The ascending order of numbers named in the module comment.
#[inline]
pub fn cmp_f64(a: f64, b: f64) -> Ordering {
    crate::canonical(a).total_cmp(&crate::canonical(b))
}

/// One key of an order.
#[derive(Debug, Clone, Copy)]
pub struct SortKey<'a> {
    /// The values.
    pub values: KeyValues<'a>,
    /// Largest first.
    pub descending: bool,
    /// Missing values before every value.
    pub nulls_first: bool,
}

impl SortKey<'_> {
    fn cmp(&self, a: usize, b: usize) -> Ordering {
        match (self.values.present(a), self.values.present(b)) {
            (false, false) => Ordering::Equal,
            (false, true) => {
                if self.nulls_first {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
            (true, false) => {
                if self.nulls_first {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            (true, true) => {
                let o = self.values.cmp_present(a, b);
                if self.descending {
                    o.reverse()
                } else {
                    o
                }
            }
        }
    }
}

fn check(keys: &[SortKey<'_>], mask: Option<&Mask>) -> Result<usize> {
    if keys.is_empty() || keys.len() > MAX_KEYS {
        return refuse(format!("an order takes 1 to {MAX_KEYS} keys: {}", keys.len()));
    }
    let n = keys[0].values.len();
    for (j, k) in keys.iter().enumerate() {
        if k.values.len() != n {
            return refuse(format!("key {j} has {} rows, key 0 has {n}", k.values.len()));
        }
    }
    if n > u32::MAX as usize {
        return refuse(format!("an order takes at most {} rows: {n}", u32::MAX));
    }
    if let Some(m) = mask {
        if m.len() != n {
            return refuse(format!("the mask has {} rows, the keys {n}", m.len()));
        }
    }
    Ok(n)
}

fn rows_of(n: usize, mask: Option<&Mask>) -> Result<Vec<u32>> {
    let mut idx = room(mask.map_or(n, Mask::count))?;
    idx.extend((0..n).filter(|&i| mask.is_none_or(|m| m.get(i))).map(|i| i as u32));
    Ok(idx)
}

fn full_cmp(keys: &[SortKey<'_>], a: u32, b: u32) -> Ordering {
    for k in keys {
        let o = k.cmp(a as usize, b as usize);
        if o != Ordering::Equal {
            return o;
        }
    }
    a.cmp(&b)
}

/// The rows (those the mask sets) in the order of the keys: a permutation of row numbers.
pub fn argsort(keys: &[SortKey<'_>], mask: Option<&Mask>) -> Result<Vec<u32>> {
    let n = check(keys, mask)?;
    let mut idx = rows_of(n, mask)?;
    idx.sort_unstable_by(|&a, &b| full_cmp(keys, a, b));
    Ok(idx)
}

/// The first `k` rows of [`argsort`] (all of them when fewer): a selection, then a sort of the selected prefix.
pub fn topk(keys: &[SortKey<'_>], mask: Option<&Mask>, k: usize) -> Result<Vec<u32>> {
    let n = check(keys, mask)?;
    let mut idx = rows_of(n, mask)?;
    if k == 0 {
        idx.clear();
        return Ok(idx);
    }
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, |&a, &b| full_cmp(keys, a, b));
        idx.truncate(k);
    }
    idx.sort_unstable_by(|&a, &b| full_cmp(keys, a, b));
    Ok(idx)
}

/// How equal values share ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankMethod {
    /// The lowest rank of the tied rows.
    Min,
    /// The highest rank of the tied rows.
    Max,
    /// Ranks 1, 2, 3… for distinct values, with no gaps.
    Dense,
    /// Tied rows ranked by row order.
    Ordinal,
    /// The mean of the lowest and highest rank of the tied rows.
    Average,
}

impl RankMethod {
    /// The methods in ABI order (0 min, 1 max, 2 dense, 3 ordinal, 4 average).
    pub const ALL: [RankMethod; 5] = [
        RankMethod::Min,
        RankMethod::Max,
        RankMethod::Dense,
        RankMethod::Ordinal,
        RankMethod::Average,
    ];
}

/// The rank of each present value (1 = first in the order of the key; values equal by `==`, or both NaN, are tied and share ranks
/// as `method`; `ordinal` numbers tied rows in the order of the key, then of the rows: the Java `Ranks.rank` for one partition), within its partition when partition codes
/// are given. A missing value, or a missing partition code, has no rank (the second answer is the present flag per row).
pub fn rank(values: Column<'_>, descending: bool, method: RankMethod, partition: Option<Keys<'_>>) -> Result<(Vec<f64>, Mask)> {
    let n = values.len();
    if let Some(p) = partition {
        if p.len() != n {
            return refuse(format!("the partition has {} rows, the values {n}", p.len()));
        }
    }
    if n > u32::MAX as usize {
        return refuse(format!("rank takes at most {} rows: {n}", u32::MAX));
    }
    let mut idx: Vec<u32> = room(n)?;
    idx.extend(
        (0..n)
            .filter(|&i| values.is_valid(i) && partition.is_none_or(|p| p.get(i).is_some()))
            .map(|i| i as u32),
    );
    let key = SortKey {
        values: KeyValues::F64(values),
        descending,
        nulls_first: false,
    };
    let part = |i: u32| partition.map_or(0, |p| p.get(i as usize).unwrap_or(0));
    idx.sort_unstable_by(|&a, &b| part(a).cmp(&part(b)).then_with(|| key.cmp(a as usize, b as usize)).then(a.cmp(&b)));
    let mut out = alloc(n, 0.0f64)?;
    let mut present = Mask::try_none(n)?;
    let mut start = 0;
    while start < idx.len() {
        let p = part(idx[start]);
        let mut end = start;
        while end < idx.len() && part(idx[end]) == p {
            end += 1;
        }
        let mut dense = 0.0;
        let mut t = start;
        while t < end {
            let mut u = t + 1;
            while u < end && tied(values.values()[idx[t] as usize], values.values()[idx[u] as usize]) {
                u += 1;
            }
            dense += 1.0;
            let lo = (t - start + 1) as f64;
            let hi = (u - start) as f64;
            for (j, &row) in idx[t..u].iter().enumerate() {
                out[row as usize] = match method {
                    RankMethod::Min => lo,
                    RankMethod::Max => hi,
                    RankMethod::Dense => dense,
                    RankMethod::Ordinal => lo + j as f64,
                    RankMethod::Average => (lo + hi) / 2.0,
                };
                present.set(row as usize, true);
            }
            t = u;
        }
        start = end;
    }
    Ok((out, present))
}

fn tied(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

fn check_index(index: &[u32], n: usize) -> Result<()> {
    if let Some((j, &i)) = index.iter().enumerate().find(|&(_, &i)| i as usize >= n) {
        return refuse(format!("the index {i} at position {j} is not below the number of rows {n}"));
    }
    Ok(())
}

fn gather<T: Copy>(n: usize, index: &[u32], zero: T, get: impl Fn(usize) -> Option<T>) -> Result<(Vec<T>, Mask)> {
    check_index(index, n)?;
    let mut out = room(index.len())?;
    let mut present = Mask::try_none(index.len())?;
    for (j, &i) in index.iter().enumerate() {
        let v = get(i as usize);
        out.push(v.unwrap_or(zero));
        present.set(j, v.is_some());
    }
    Ok((out, present))
}

/// The values at the given rows, in the given order (rows may repeat); the second answer is the present flag of each (a missing
/// value is 0 with its flag cleared). An index at or above the number of rows is refused.
pub fn gather_f64(values: Column<'_>, index: &[u32]) -> Result<(Vec<f64>, Mask)> {
    gather(values.len(), index, 0.0, |i| values.get(i))
}

/// As [`gather_f64`] for `i64` values.
pub fn gather_i64(values: Ints<'_>, index: &[u32]) -> Result<(Vec<i64>, Mask)> {
    gather(values.len(), index, 0, |i| values.get(i))
}

/// As [`gather_f64`] for `u32` codes.
pub fn gather_u32(values: Keys<'_>, index: &[u32]) -> Result<(Vec<u32>, Mask)> {
    gather(values.len(), index, 0, |i| values.get(i))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(c: Column<'_>, descending: bool, nulls_first: bool) -> SortKey<'_> {
        SortKey {
            values: KeyValues::F64(c),
            descending,
            nulls_first,
        }
    }

    #[test]
    fn one_key_nan_zeros_nulls_and_stability() {
        let v = [3.0, f64::NAN, -0.0, 0.0, f64::NEG_INFINITY, 3.0, 7.0];
        let bits = [0b101_1111u8]; // row 5 missing
        let c = Column::new(&v, Some(&bits)).unwrap();
        assert_eq!(argsort(&[f(c, false, false)], None).unwrap(), vec![4, 2, 3, 0, 6, 1, 5]);
        let z = [0.0, -0.0, 0.0];
        assert_eq!(argsort(&[f(Column::dense(&z), false, false)], None).unwrap(), vec![1, 0, 2]);
        assert_eq!(
            rank(Column::dense(&z), false, RankMethod::Min, None).unwrap().0,
            vec![1.0, 1.0, 1.0]
        );
        assert_eq!(
            rank(Column::dense(&z), false, RankMethod::Ordinal, None).unwrap().0,
            vec![2.0, 1.0, 3.0]
        );
        assert_eq!(argsort(&[f(c, false, true)], None).unwrap(), vec![5, 4, 2, 3, 0, 6, 1]);
        assert_eq!(argsort(&[f(c, true, false)], None).unwrap(), vec![1, 6, 0, 3, 2, 4, 5]);
        let m = Mask::from_bools(&[true, false, true, true, false, true, true]);
        assert_eq!(argsort(&[f(c, false, false)], Some(&m)).unwrap(), vec![2, 3, 0, 6, 5]);
    }

    #[test]
    fn several_keys_of_each_kind() {
        let a = [1u32, 0, 1, 0, 1];
        let b = [5i64, 9, 5, -3, 2];
        let c = [0.5, 0.1, 0.25, 0.1, 0.9];
        let keys = [
            SortKey {
                values: KeyValues::U32(Keys::dense(&a)),
                descending: false,
                nulls_first: false,
            },
            SortKey {
                values: KeyValues::I64(Ints::dense(&b)),
                descending: true,
                nulls_first: false,
            },
            f(Column::dense(&c), false, false),
        ];
        assert_eq!(argsort(&keys, None).unwrap(), vec![1, 3, 2, 0, 4]);
        assert!(argsort(&[], None).is_err());
        assert!(argsort(&[keys[0]; 5], None).is_err());
    }

    #[test]
    fn topk_equals_argsort_then_cut() {
        let n: usize = 3000;
        let v: Vec<f64> = (0..n).map(|i| ((i * 7919) % 211) as f64 - 100.0).collect();
        let w: Vec<u32> = (0..n).map(|i| (i % 5) as u32).collect();
        let bits: Vec<u8> = (0..n.div_ceil(8)).map(|i| if i % 9 == 0 { 0xEF } else { 0xFF }).collect();
        let keys = [
            f(Column::new(&v, Some(&bits)).unwrap(), true, true),
            SortKey {
                values: KeyValues::U32(Keys::dense(&w)),
                descending: false,
                nulls_first: false,
            },
        ];
        let m = Mask::from_bools(&(0..n).map(|i| i % 4 != 1).collect::<Vec<_>>());
        let all = argsort(&keys, Some(&m)).unwrap();
        for k in [0, 1, 2, 17, 128, 129, 257, 2249, 2250, 5000] {
            assert_eq!(topk(&keys, Some(&m), k).unwrap(), all[..k.min(all.len())], "k={k}");
        }
    }

    #[test]
    fn ranks_by_each_method() {
        let v = [10.0, 20.0, 10.0, 30.0, 20.0, 10.0];
        let c = Column::dense(&v);
        let r = |m| rank(c, false, m, None).unwrap().0;
        assert_eq!(r(RankMethod::Min), vec![1.0, 4.0, 1.0, 6.0, 4.0, 1.0]);
        assert_eq!(r(RankMethod::Max), vec![3.0, 5.0, 3.0, 6.0, 5.0, 3.0]);
        assert_eq!(r(RankMethod::Dense), vec![1.0, 2.0, 1.0, 3.0, 2.0, 1.0]);
        assert_eq!(r(RankMethod::Ordinal), vec![1.0, 4.0, 2.0, 6.0, 5.0, 3.0]);
        assert_eq!(r(RankMethod::Average), vec![2.0, 4.5, 2.0, 6.0, 4.5, 2.0]);
        assert_eq!(rank(c, true, RankMethod::Min, None).unwrap().0, vec![4.0, 2.0, 4.0, 1.0, 2.0, 4.0]);
        let p = [0u32, 0, 1, 1, 0, 1];
        assert_eq!(
            rank(c, false, RankMethod::Ordinal, Some(Keys::dense(&p))).unwrap().0,
            vec![1.0, 2.0, 1.0, 3.0, 3.0, 2.0]
        );
        let bits = [0b11_1101u8];
        let (_, present) = rank(Column::new(&v, Some(&bits)).unwrap(), false, RankMethod::Min, None).unwrap();
        assert!(!present.get(1) && present.get(0));
    }

    #[test]
    fn gathers() {
        let v = [1.5, 2.5, 3.5];
        let bits = [0b101u8];
        let (g, p) = gather_f64(Column::new(&v, Some(&bits)).unwrap(), &[2, 1, 0, 2]).unwrap();
        assert_eq!(g, vec![3.5, 0.0, 1.5, 3.5]);
        assert_eq!(p.to_bools(), vec![true, false, true, true]);
        assert_eq!(gather_i64(Ints::dense(&[4, 5]), &[1, 1]).unwrap().0, vec![5, 5]);
        assert_eq!(gather_u32(Keys::dense(&[4, 5]), &[]).unwrap().0, Vec::<u32>::new());
        assert!(gather_f64(Column::dense(&v), &[3])
            .unwrap_err()
            .message()
            .contains("index 3 at position 0"));
    }
}
