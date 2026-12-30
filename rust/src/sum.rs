/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! The one summation order of the library, as in the Java `PairwiseSum` and `Reduce`: the terms are cut into blocks of [`BLOCK`] (128)
//! from the first term; each block is summed left to right from `0.0`; the block sums are combined like a binary counter (a new block
//! sum enters with level 0; while the two newest entries share a level they become `older + newer` one level up); at the end the
//! remaining entries are folded from the newest to the oldest, `acc = older + acc`. The result depends only on the sequence of terms.
//! Products are rounded one by one; there is no fused multiply-add.

use crate::column::{Column, Mask};
use crate::error::{refuse, Result};

/// The block length.
pub const BLOCK: usize = 128;

/// A running sum in the library's order; terms are pushed one at a time. Memory: one entry per level, allocated only when a block closes.
#[derive(Debug, Clone, Default)]
pub struct Summer {
    stack: Vec<(f64, u32)>,
    block: f64,
    in_block: usize,
}

impl Summer {
    /// An empty sum.
    pub fn new() -> Self {
        Summer {
            stack: Vec::new(),
            block: 0.0,
            in_block: 0,
        }
    }

    /// Adds the next term.
    #[inline]
    pub fn push(&mut self, term: f64) {
        self.block += term;
        self.in_block += 1;
        if self.in_block == BLOCK {
            self.close_block();
        }
    }

    fn close_block(&mut self) {
        let s = self.block;
        self.block = 0.0;
        self.in_block = 0;
        self.stack.push((s, 0));
        while self.stack.len() >= 2 {
            let n = self.stack.len();
            if self.stack[n - 1].1 != self.stack[n - 2].1 {
                break;
            }
            let (newer, _) = self.stack.pop().unwrap();
            let older = &mut self.stack[n - 2];
            older.0 += newer;
            older.1 += 1;
        }
    }

    /// The sum of the terms pushed so far (`0.0` for none). The running sum is left unchanged.
    #[allow(clippy::assign_op_pattern)] // `older + acc` is written in the Java order on purpose
    pub fn value(&self) -> f64 {
        // the open block closes as one more level-0 entry, merged as the counter merges it, on a copy of the few entries (levels
        // strictly fall from the bottom, so at most 64 entries plus the open block); the running sum itself is not touched
        let mut buf = [(0.0f64, 0u32); 65];
        let mut top = self.stack.len();
        buf[..top].copy_from_slice(&self.stack);
        if self.in_block > 0 {
            buf[top] = (self.block, 0);
            top += 1;
            while top >= 2 && buf[top - 1].1 == buf[top - 2].1 {
                buf[top - 2].0 = buf[top - 2].0 + buf[top - 1].0;
                buf[top - 2].1 += 1;
                top -= 1;
            }
        }
        match buf[..top].split_last() {
            None => 0.0,
            Some((&(last, _), rest)) => {
                let mut acc = last;
                for &(older, _) in rest.iter().rev() {
                    acc = older + acc;
                }
                acc
            }
        }
    }
}

/// The sum of the values; `0.0` for none; NaN if any value is NaN.
pub fn sum(values: &[f64]) -> f64 {
    let mut s = Summer::new();
    for &v in values {
        s.push(v);
    }
    s.value()
}

/// The dot product `sum x[i] * y[i]`; vectors of different lengths are refused.
pub fn dot(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() {
        return refuse(format!("the vectors differ in length: {} and {}", x.len(), y.len()));
    }
    let mut s = Summer::new();
    for (a, b) in x.iter().zip(y) {
        s.push(a * b);
    }
    Ok(s.value())
}

/// The sum of the present values of a column, optionally only of the rows a mask sets; also the number of terms.
pub fn sum_column(values: Column<'_>, mask: Option<&Mask>) -> Result<(f64, usize)> {
    if let Some(m) = mask {
        if m.len() != values.len() {
            return refuse(format!("the mask has {} rows, the column {}", m.len(), values.len()));
        }
    }
    let mut s = Summer::new();
    let mut n = 0;
    for i in 0..values.len() {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        if let Some(v) = values.get(i) {
            s.push(v);
            n += 1;
        }
    }
    Ok((s.value(), n))
}

/// The weighted sum `sum w[i] * v[i]` over the rows where both value and weight are present (and the mask, if any, is set); also the
/// number of terms. With no missing row and no mask it equals [`dot`] bit for bit.
pub fn weighted_sum(values: Column<'_>, weights: Column<'_>, mask: Option<&Mask>) -> Result<(f64, usize)> {
    if values.len() != weights.len() {
        return refuse(format!(
            "the values and the weights differ in length: {} and {}",
            values.len(),
            weights.len()
        ));
    }
    if let Some(m) = mask {
        if m.len() != values.len() {
            return refuse(format!("the mask has {} rows, the column {}", m.len(), values.len()));
        }
    }
    let mut s = Summer::new();
    let mut n = 0;
    for i in 0..values.len() {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        if let (Some(v), Some(w)) = (values.get(i), weights.get(i)) {
            s.push(v * w);
            n += 1;
        }
    }
    Ok((s.value(), n))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Java algorithm written out literally (block sums, then the counter), to check the streaming form against.
    #[allow(clippy::assign_op_pattern)]
    fn reference(x: &[f64]) -> f64 {
        let mut stack: Vec<(f64, u32)> = Vec::new();
        for chunk in x.chunks(BLOCK) {
            let mut s = 0.0;
            for &v in chunk {
                s += v;
            }
            stack.push((s, 0));
            while stack.len() >= 2 && stack[stack.len() - 1].1 == stack[stack.len() - 2].1 {
                let (b, _) = stack.pop().unwrap();
                let top = stack.last_mut().unwrap();
                top.0 += b;
                top.1 += 1;
            }
        }
        let mut acc = match stack.pop() {
            None => return 0.0,
            Some(e) => e.0,
        };
        while let Some((older, _)) = stack.pop() {
            acc = older + acc;
        }
        acc
    }

    fn data(n: usize) -> Vec<f64> {
        // deterministic values of mixed sign and size (an LCG; no randomness at run time)
        let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = (s >> 11) as f64 / (1u64 << 53) as f64;
                (u - 0.4) * 10f64.powi(((s >> 3) % 7) as i32 - 3)
            })
            .collect()
    }

    #[test]
    fn streaming_equals_the_block_tree_for_every_length() {
        for n in [0, 1, 2, 127, 128, 129, 255, 256, 257, 383, 384, 1000, 4096, 4097, 40_000] {
            let x = data(n);
            assert_eq!(sum(&x).to_bits(), reference(&x).to_bits(), "n = {n}");
        }
    }

    #[test]
    fn value_does_not_disturb_the_running_sum() {
        let x = data(700);
        let mut s = Summer::new();
        for (i, &v) in x.iter().enumerate() {
            s.push(v);
            if i % 97 == 0 {
                assert_eq!(s.value().to_bits(), reference(&x[..=i]).to_bits());
            }
        }
        assert_eq!(s.value().to_bits(), reference(&x).to_bits());
    }

    #[test]
    fn known_sums() {
        assert_eq!(sum(&[]), 0.0);
        assert_eq!(sum(&[1.0, 2.0, 3.5]), 6.5);
        assert!(sum(&[1.0, f64::NAN]).is_nan());
        let ones = vec![1.0; 1_000_003];
        assert_eq!(sum(&ones), 1_000_003.0);
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(), 32.0);
        assert!(dot(&[1.0], &[1.0, 2.0]).is_err());
    }

    #[test]
    fn weighted_sum_skips_missing_rows_and_equals_dot_when_dense() {
        let v = data(1000);
        let w = data(1000);
        let (ws, n) = weighted_sum(Column::dense(&v), Column::dense(&w), None).unwrap();
        assert_eq!(n, 1000);
        assert_eq!(ws.to_bits(), dot(&v, &w).unwrap().to_bits());
        let values = [1.0, 2.0, 3.0, 4.0];
        let weights = [10.0, 20.0, 30.0, 40.0];
        let vbits = [0b1101u8];
        let wbits = [0b0111u8];
        let (s, n) = weighted_sum(
            Column::new(&values, Some(&vbits)).unwrap(),
            Column::new(&weights, Some(&wbits)).unwrap(),
            None,
        )
        .unwrap();
        assert_eq!((s, n), (100.0, 2));
        let m = Mask::from_bools(&[false, true, true, true]);
        let (s, n) = weighted_sum(Column::dense(&values), Column::dense(&weights), Some(&m)).unwrap();
        assert_eq!((s, n), (290.0, 3));
        assert_eq!(sum_column(Column::new(&values, Some(&vbits)).unwrap(), None).unwrap(), (8.0, 3));
        assert!(weighted_sum(Column::dense(&values), Column::dense(&weights[..3]), None).is_err());
    }
}
