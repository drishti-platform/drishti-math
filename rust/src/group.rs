/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Sums per group: each row carries a group code `0..groups`; the sum of a group is the library-order sum ([`crate::sum`]) of its
//! terms in row order, so it equals the plain sum of the same terms bit for bit. Rows with a missing code, value or weight, or a row
//! the mask clears, add nothing.

use crate::column::{Column, Keys, Mask};
use crate::error::{alloc, refuse, Result};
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
}
