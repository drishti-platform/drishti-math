/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Sums per group: each row carries a group code `0..groups`; the sum of a group is the library-order sum ([`crate::sum`]) of its
//! terms in row order, so it equals the plain sum of the same terms bit for bit. Rows with a missing code, value or weight, or a row
//! the mask clears, add nothing.

use crate::column::{Column, Keys, Mask};
use crate::error::{alloc, refuse, room, Result};
use crate::moments::{java_max, java_min};
use crate::sum::Summer;

/// The most groups a grouped sum may ask for; more is refused before anything is allocated (about 40 bytes a group).
pub const MAX_GROUPS: usize = 1 << 20;

/// The sums and term counts of every group.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupSums {
    /// The sum of each group (`0.0` for a group with no term).
    pub sums: Vec<f64>,
    /// The number of terms of each group.
    pub counts: Vec<u64>,
}

/// The sum per group of `v` (or of `w * v` when weights are given). A code at or above `groups` is refused, as are columns of
/// different lengths.
pub fn grouped_sum(
    keys: Keys<'_>,
    groups: usize,
    values: Column<'_>,
    weights: Option<Column<'_>>,
    mask: Option<&Mask>,
) -> Result<GroupSums> {
    let n = values.len();
    if keys.len() != n {
        return refuse(format!("the keys have {} rows, the values {n}", keys.len()));
    }
    if let Some(w) = weights {
        if w.len() != n {
            return refuse(format!("the weights have {} rows, the values {n}", w.len()));
        }
    }
    if let Some(m) = mask {
        if m.len() != n {
            return refuse(format!("the mask has {} rows, the values {n}", m.len()));
        }
    }
    if groups > MAX_GROUPS {
        return refuse(format!("groups must be at most {MAX_GROUPS}: {groups}"));
    }
    let mut acc = alloc(groups, Summer::new())?;
    let mut counts = alloc(groups, 0u64)?;
    for i in 0..n {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        let Some(k) = keys.get(i) else { continue };
        let k = k as usize;
        if k >= groups {
            return refuse(format!("the group code {k} at row {i} is not below the number of groups {groups}"));
        }
        let Some(v) = values.get(i) else { continue };
        let term = match weights {
            None => v,
            Some(w) => match w.get(i) {
                Some(wv) => wv * v,
                None => continue,
            },
        };
        acc[k].push(term);
        counts[k] += 1;
    }
    Ok(GroupSums {
        sums: acc.iter().map(Summer::value).collect(),
        counts,
    })
}

/// An aggregate of [`group_agg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agg {
    /// The number of terms.
    Count,
    /// The library-order sum of the terms in row order.
    Sum,
    /// The smallest term (Java `Math.min`: NaN wins, `-0.0` below `0.0`); NaN for a group with no term.
    Min,
    /// The largest term; NaN for a group with no term.
    Max,
    /// `Sum / Count`; NaN for a group with no term.
    Mean,
    /// The sample variance in two passes: `m = Sum / Count`, then `M2` = the library-order sum of `(v - m)^2` in row order,
    /// `M2 / (Count - 1)`; NaN for fewer than two terms.
    Var,
    /// The library-order sum of `w * v` (weights required).
    Wsum,
}

impl Agg {
    /// The aggregates in ABI order (0 count, 1 sum, 2 min, 3 max, 4 mean, 5 var, 6 wsum).
    pub const ALL: [Agg; 7] = [Agg::Count, Agg::Sum, Agg::Min, Agg::Max, Agg::Mean, Agg::Var, Agg::Wsum];
}

/// One aggregate per group, in one pass (two for `Var`). The terms of a group are its rows with a code, a value (and a weight for
/// `Wsum`; weights given with another aggregate only decide which rows count) that the mask sets, in row order. Answers the
/// aggregate and the term count of each group.
pub fn group_agg(
    keys: Keys<'_>,
    groups: usize,
    values: Column<'_>,
    weights: Option<Column<'_>>,
    mask: Option<&Mask>,
    agg: Agg,
) -> Result<(Vec<f64>, Vec<u64>)> {
    if agg == Agg::Wsum && weights.is_none() {
        return refuse("wsum needs weights");
    }
    match agg {
        Agg::Sum | Agg::Wsum | Agg::Count | Agg::Mean | Agg::Var => {
            let w = if agg == Agg::Wsum { weights } else { None };
            let gate = if agg == Agg::Wsum { None } else { weights };
            let terms = |i: usize| -> Option<(usize, f64)> {
                let k = keys.get(i)? as usize;
                let v = values.get(i)?;
                if let Some(g) = gate {
                    g.get(i)?;
                }
                match w {
                    None => Some((k, v)),
                    Some(w) => Some((k, w.get(i)? * v)),
                }
            };
            let g = grouped_terms(keys, groups, values, weights, mask, &terms, |_, v| v)?;
            let out: Vec<f64> = match agg {
                Agg::Count => g.counts.iter().map(|&c| c as f64).collect(),
                Agg::Sum | Agg::Wsum => g.sums,
                Agg::Mean => g
                    .sums
                    .iter()
                    .zip(&g.counts)
                    .map(|(&s, &c)| if c == 0 { f64::NAN } else { s / c as f64 })
                    .collect(),
                _ => {
                    let means: Vec<f64> = g
                        .sums
                        .iter()
                        .zip(&g.counts)
                        .map(|(&s, &c)| if c == 0 { 0.0 } else { s / c as f64 })
                        .collect();
                    let m2 = grouped_terms(keys, groups, values, weights, mask, &terms, |k, v| {
                        let d = v - means[k];
                        d * d
                    })?;
                    m2.sums
                        .iter()
                        .zip(&g.counts)
                        .map(|(&s, &c)| if c < 2 { f64::NAN } else { s / (c - 1) as f64 })
                        .collect()
                }
            };
            Ok((out, g.counts))
        }
        Agg::Min | Agg::Max => {
            check_shapes(keys, groups, values, weights, mask)?;
            let mut out = alloc(groups, f64::NAN)?;
            let mut counts = alloc(groups, 0u64)?;
            for i in 0..values.len() {
                if mask.is_some_and(|m| !m.get(i)) {
                    continue;
                }
                let Some(k) = keys.get(i) else { continue };
                let k = code(k, i, groups)?;
                let Some(v) = values.get(i) else { continue };
                if weights.is_some_and(|w| w.get(i).is_none()) {
                    continue;
                }
                out[k] = if counts[k] == 0 {
                    v
                } else if agg == Agg::Min {
                    java_min(out[k], v)
                } else {
                    java_max(out[k], v)
                };
                counts[k] += 1;
            }
            Ok((out, counts))
        }
    }
}

fn code(k: u32, i: usize, groups: usize) -> Result<usize> {
    let k = k as usize;
    if k >= groups {
        return refuse(format!("the group code {k} at row {i} is not below the number of groups {groups}"));
    }
    Ok(k)
}

fn check_shapes(keys: Keys<'_>, groups: usize, values: Column<'_>, weights: Option<Column<'_>>, mask: Option<&Mask>) -> Result<()> {
    let n = values.len();
    if keys.len() != n {
        return refuse(format!("the keys have {} rows, the values {n}", keys.len()));
    }
    if let Some(w) = weights {
        if w.len() != n {
            return refuse(format!("the weights have {} rows, the values {n}", w.len()));
        }
    }
    if let Some(m) = mask {
        if m.len() != n {
            return refuse(format!("the mask has {} rows, the values {n}", m.len()));
        }
    }
    if groups > MAX_GROUPS {
        return refuse(format!("groups must be at most {MAX_GROUPS}: {groups}"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn grouped_terms(
    keys: Keys<'_>,
    groups: usize,
    values: Column<'_>,
    weights: Option<Column<'_>>,
    mask: Option<&Mask>,
    terms: &dyn Fn(usize) -> Option<(usize, f64)>,
    map: impl Fn(usize, f64) -> f64,
) -> Result<GroupSums> {
    check_shapes(keys, groups, values, weights, mask)?;
    let mut acc = alloc(groups, Summer::new())?;
    let mut counts = alloc(groups, 0u64)?;
    for i in 0..values.len() {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        if let Some(k) = keys.get(i) {
            code(k, i, groups)?;
        }
        let Some((k, v)) = terms(i) else { continue };
        acc[k].push(map(k, v));
        counts[k] += 1;
    }
    let mut sums = room(groups)?;
    sums.extend(acc.iter().map(Summer::value));
    Ok(GroupSums { sums, counts })
}

/// Sums and counts over two codes: the cell `(r, c)` of a row-major `rows × columns` answer holds the library-order sum of the
/// values of the rows with row code `r` and column code `c` (in row order) and their count. Rows with either code or the value
/// missing, or that the mask clears, add nothing. `rows * columns` above [`MAX_GROUPS`] is refused.
pub fn group_pivot(
    row_keys: Keys<'_>,
    rows: usize,
    column_keys: Keys<'_>,
    columns: usize,
    values: Column<'_>,
    mask: Option<&Mask>,
) -> Result<GroupSums> {
    let cells = rows.saturating_mul(columns);
    if cells > MAX_GROUPS {
        return refuse(format!("{rows} rows by {columns} columns are more than {MAX_GROUPS} cells"));
    }
    let n = values.len();
    if column_keys.len() != n {
        return refuse(format!("the column keys have {} rows, the values {n}", column_keys.len()));
    }
    check_shapes(row_keys, cells, values, None, mask)?;
    let mut acc = alloc(cells, Summer::new())?;
    let mut counts = alloc(cells, 0u64)?;
    for i in 0..n {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        let (Some(r), Some(c)) = (row_keys.get(i), column_keys.get(i)) else {
            continue;
        };
        let (r, c) = (r as usize, c as usize);
        if r >= rows {
            return refuse(format!("the row code {r} at row {i} is not below the number of rows {rows}"));
        }
        if c >= columns {
            return refuse(format!(
                "the column code {c} at row {i} is not below the number of columns {columns}"
            ));
        }
        let Some(v) = values.get(i) else { continue };
        acc[r * columns + c].push(v);
        counts[r * columns + c] += 1;
    }
    let mut sums = room(cells)?;
    sums.extend(acc.iter().map(Summer::value));
    Ok(GroupSums { sums, counts })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sum::sum;

    #[test]
    fn each_group_equals_the_plain_sum_of_its_terms() {
        let n = 5000;
        let codes: Vec<u32> = (0..n).map(|i| ((i * 31 + 7) % 13) as u32).collect();
        let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.754_877_666).fract() * 1e3 - 400.0).collect();
        let g = grouped_sum(Keys::dense(&codes), 13, Column::dense(&v), None, None).unwrap();
        for k in 0..13u32 {
            let terms: Vec<f64> = (0..n).filter(|&i| codes[i] == k).map(|i| v[i]).collect();
            assert_eq!(g.sums[k as usize].to_bits(), sum(&terms).to_bits(), "group {k}");
            assert_eq!(g.counts[k as usize], terms.len() as u64);
        }
    }

    #[test]
    fn weights_mask_and_missing_rows() {
        let codes = [0u32, 1, 0, 2, 1, 0];
        let v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let w = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
        let vbits = [0b11_1011u8]; // value of row 2 missing
        let kbits = [0b01_1111u8]; // code of row 5 missing
        let m = Mask::from_bools(&[true, true, true, true, false, true]);
        let g = grouped_sum(
            Keys::new(&codes, Some(&kbits)).unwrap(),
            4,
            Column::new(&v, Some(&vbits)).unwrap(),
            Some(Column::dense(&w)),
            Some(&m),
        )
        .unwrap();
        assert_eq!(g.sums, vec![2.0, 4.0, 8.0, 0.0]);
        assert_eq!(g.counts, vec![1, 1, 1, 0]);
    }

    #[test]
    fn refusals() {
        let v = [1.0, 2.0];
        assert!(grouped_sum(Keys::dense(&[0, 5]), 2, Column::dense(&v), None, None)
            .unwrap_err()
            .message()
            .contains("group code 5"));
        assert!(grouped_sum(Keys::dense(&[0]), 2, Column::dense(&v), None, None).is_err());
        assert!(grouped_sum(Keys::dense(&[0, 1]), 2, Column::dense(&v), Some(Column::dense(&[1.0])), None).is_err());
    }

    #[test]
    fn aggregates_against_their_definitions() {
        let n: usize = 777;
        let codes: Vec<u32> = (0..n).map(|i| ((i * 17 + 3) % 6) as u32).collect();
        let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.414_213_562).fract() * 50.0 - 20.0).collect();
        let w: Vec<f64> = (0..n).map(|i| 0.5 + (i % 3) as f64).collect();
        let vbits: Vec<u8> = (0..n.div_ceil(8)).map(|i| if i % 5 == 0 { 0x7F } else { 0xFF }).collect();
        let col = Column::new(&v, Some(&vbits)).unwrap();
        let m = Mask::from_bools(&(0..n).map(|i| i % 11 != 0).collect::<Vec<_>>());
        let k = Keys::dense(&codes);
        let get = |a| group_agg(k, 7, col, Some(Column::dense(&w)), Some(&m), a).unwrap();
        for g in 0..7u32 {
            let rows: Vec<usize> = (0..n).filter(|&i| codes[i] == g && col.is_valid(i) && m.get(i)).collect();
            let terms: Vec<f64> = rows.iter().map(|&i| v[i]).collect();
            let gi = g as usize;
            assert_eq!(get(Agg::Count).0[gi], terms.len() as f64);
            assert_eq!(get(Agg::Sum).0[gi].to_bits(), sum(&terms).to_bits());
            let wt: Vec<f64> = rows.iter().map(|&i| w[i] * v[i]).collect();
            assert_eq!(get(Agg::Wsum).0[gi].to_bits(), sum(&wt).to_bits());
            if terms.is_empty() {
                assert!(get(Agg::Min).0[gi].is_nan() && get(Agg::Mean).0[gi].is_nan() && get(Agg::Var).0[gi].is_nan());
                continue;
            }
            assert_eq!(get(Agg::Min).0[gi], terms.iter().cloned().fold(f64::INFINITY, f64::min));
            assert_eq!(get(Agg::Max).0[gi], terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
            let mean = sum(&terms) / terms.len() as f64;
            assert_eq!(get(Agg::Mean).0[gi].to_bits(), mean.to_bits());
            let d2: Vec<f64> = terms.iter().map(|x| (x - mean) * (x - mean)).collect();
            assert_eq!(get(Agg::Var).0[gi].to_bits(), (sum(&d2) / (terms.len() - 1) as f64).to_bits());
            let mm = crate::moments::moments(Column::dense(&terms), None).unwrap();
            assert!((get(Agg::Var).0[gi] - mm.var_sample).abs() <= 1e-12 * mm.var_sample.abs().max(1.0));
        }
        assert!(group_agg(k, 7, col, None, None, Agg::Wsum).is_err());
    }

    #[test]
    fn pivot_equals_grouped_sum_of_the_combined_code() {
        let n = 1000;
        let r: Vec<u32> = (0..n).map(|i| (i % 7) as u32).collect();
        let c: Vec<u32> = (0..n).map(|i| ((i / 3) % 4) as u32).collect();
        let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.2718).fract() - 0.5).collect();
        let p = group_pivot(Keys::dense(&r), 7, Keys::dense(&c), 4, Column::dense(&v), None).unwrap();
        let combined: Vec<u32> = (0..n).map(|i| r[i] * 4 + c[i]).collect();
        let g = grouped_sum(Keys::dense(&combined), 28, Column::dense(&v), None, None).unwrap();
        assert_eq!(p, g);
        assert!(group_pivot(Keys::dense(&r), 1 << 11, Keys::dense(&c), 1 << 10, Column::dense(&v), None).is_err());
        assert!(group_pivot(Keys::dense(&r), 7, Keys::dense(&c), 3, Column::dense(&v), None)
            .unwrap_err()
            .message()
            .contains("column code 3"));
    }
}
