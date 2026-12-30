/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Group keys: several code columns combined into one code, and codes made dense.
//!
//! - `key_combine`: columns `c_0..c_{m-1}` (m ≤ 4) with sizes `s_0..s_{m-1}` give `((c_0 s_1 + c_1) s_2 + c_2) …`, the mixed-radix
//!   number of the row; a row with any code missing is missing; a code at or above its size is refused; a product of sizes above
//!   2³² is refused (the code would not fit a `u32`).
//! - `key_compact`: codes → dense codes `0..g` numbered in the order each code is first seen, plus the first row of each dense code
//!   (its representative row); missing codes stay missing. Sort-based (no hash table): O(n log n), one index vector.

use crate::column::{Keys, Mask};
use crate::error::{alloc, refuse, room, Result};

/// The most code columns of one combined key.
pub const MAX_KEY_COLUMNS: usize = 4;

/// The combined code of each row and the present flag of each.
pub fn key_combine(columns: &[Keys<'_>], sizes: &[u32]) -> Result<(Vec<u32>, Mask)> {
    if columns.is_empty() || columns.len() > MAX_KEY_COLUMNS {
        return refuse(format!(
            "a combined key takes 1 to {MAX_KEY_COLUMNS} code columns: {}",
            columns.len()
        ));
    }
    if sizes.len() != columns.len() {
        return refuse(format!("{} code columns and {} sizes", columns.len(), sizes.len()));
    }
    // four sizes below 2^32 multiply to less than 2^128: exact in u128, no wrap
    let product: u128 = sizes.iter().map(|&s| u128::from(s)).product();
    if product > 1u128 << 32 {
        return refuse(format!("the product of the sizes is {product}, above 2^32"));
    }
    let n = columns[0].len();
    if let Some((j, c)) = columns.iter().enumerate().find(|(_, c)| c.len() != n) {
        return refuse(format!("code column {j} has {} rows, column 0 has {n}", c.len()));
    }
    let mut out = room(n)?;
    let mut present = Mask::try_none(n)?;
    'rows: for i in 0..n {
        let mut code: u64 = 0;
        for (j, c) in columns.iter().enumerate() {
            let Some(v) = c.get(i) else {
                out.push(0);
                continue 'rows;
            };
            if v >= sizes[j] {
                return refuse(format!("the code {v} of column {j} at row {i} is not below its size {}", sizes[j]));
            }
            code = code * u64::from(sizes[j]) + u64::from(v);
        }
        out.push(code as u32);
        present.set(i, true);
    }
    Ok((out, present))
}

/// Dense codes in first-seen order.
#[derive(Debug, Clone, PartialEq)]
pub struct Compact {
    /// The dense code of each row (0 where the code is missing).
    pub codes: Vec<u32>,
    /// Whether the row has a code.
    pub present: Mask,
    /// The first row of each dense code, in dense-code order.
    pub first_rows: Vec<u32>,
}

/// Codes made dense, numbered in the order of first appearance.
pub fn key_compact(codes: Keys<'_>) -> Result<Compact> {
    let n = codes.len();
    if n > u32::MAX as usize {
        return refuse(format!("key_compact takes at most {} rows: {n}", u32::MAX));
    }
    let mut idx: Vec<u32> = room(n)?;
    idx.extend((0..n).filter(|&i| codes.get(i).is_some()).map(|i| i as u32));
    let code = |i: u32| codes.get(i as usize).unwrap_or(0);
    // by code, then row: each run is one code, its first entry is the code's first row
    idx.sort_unstable_by(|&a, &b| code(a).cmp(&code(b)).then(a.cmp(&b)));
    let mut firsts: Vec<u32> = room(0)?;
    let mut t = 0;
    while t < idx.len() {
        let c = code(idx[t]);
        if firsts.try_reserve(1).is_err() {
            return Err(crate::KernelError::out_of_memory(format!(
                "not enough memory for {} values",
                firsts.len() + 1
            )));
        }
        firsts.push(idx[t]);
        while t < idx.len() && code(idx[t]) == c {
            t += 1;
        }
    }
    firsts.sort_unstable();
    let mut out = alloc(n, 0u32)?;
    let mut present = Mask::try_none(n)?;
    // the dense code of a run is the position of its first row among all first rows
    let mut t = 0;
    while t < idx.len() {
        let c = code(idx[t]);
        let dense = firsts
            .binary_search(&idx[t])
            .map_err(|_| crate::KernelError::new("internal: first row not found"))? as u32;
        while t < idx.len() && code(idx[t]) == c {
            out[idx[t] as usize] = dense;
            present.set(idx[t] as usize, true);
            t += 1;
        }
    }
    Ok(Compact {
        codes: out,
        present,
        first_rows: firsts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combine_mixed_radix_and_refusals() {
        let a = [0u32, 1, 2, 1];
        let b = [3u32, 0, 4, 1];
        let bits = [0b1011u8];
        let (c, p) = key_combine(&[Keys::dense(&a), Keys::new(&b, Some(&bits)).unwrap()], &[3, 5]).unwrap();
        assert_eq!(c, vec![3, 5, 0, 6]);
        assert_eq!(p.to_bools(), vec![true, true, false, true]);
        assert!(key_combine(&[Keys::dense(&a)], &[2])
            .unwrap_err()
            .message()
            .contains("code 2 of column 0 at row 2"));
        let big = [65536u32, 65537];
        let z = [0u32];
        assert!(key_combine(&[Keys::dense(&z), Keys::dense(&z)], &big)
            .unwrap_err()
            .message()
            .contains("above 2^32"));
        assert!(key_combine(&[Keys::dense(&z), Keys::dense(&z)], &[65536, 65536]).is_ok());
        // sizes whose product wraps a u64 to 0 are refused, not merged
        let four = [Keys::dense(&z), Keys::dense(&z), Keys::dense(&z), Keys::dense(&z)];
        let e = key_combine(&four, &[65536; 4]).unwrap_err();
        assert_eq!(e.message(), "the product of the sizes is 18446744073709551616, above 2^32");
        assert!(key_combine(&four, &[u32::MAX; 4]).is_err());
        assert!(key_combine(&[], &[]).is_err());
    }

    #[test]
    fn compact_first_seen_order() {
        let codes = [70u32, 5, 70, 9, 5, 1000, 9];
        let bits = [0b101_1111u8];
        let c = key_compact(Keys::new(&codes, Some(&bits)).unwrap()).unwrap();
        assert_eq!(c.codes, vec![0, 1, 0, 2, 1, 0, 2]);
        assert_eq!(c.first_rows, vec![0, 1, 3]);
        assert!(!c.present.get(5));
        let e = key_compact(Keys::dense(&[])).unwrap();
        assert!(e.first_rows.is_empty());
    }
}
