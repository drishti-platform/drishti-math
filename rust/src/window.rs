/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Running figures over an ordered sequence of rows: `cumulate`, `rolling`, `lag_diff`.
//!
//! **The sequence.** Rows are taken in the order of `order` (a permutation of every row; refused otherwise), or in row order without
//! one. With partition codes, each partition is its own sequence (in the same order) and a row whose code is missing has no answer.
//! Every answer is written at the row it belongs to, with a present flag per row (the second answer).
//!
//! - `cumulate` (sum, min, max): the figure over the present values from the start of the sequence to the row; a row whose value
//!   is missing has no answer and changes nothing. The running sum is the library-order sum of the terms so far ([`crate::sum`]),
//!   so it equals the plain sum of the same terms bit for bit.
//! - `rolling` (sum, mean, min, max; `1 ≤ window ≤ rows`): the figure over the present values among the row and the `window - 1`
//!   rows before it in its sequence (fewer at the start); no present value, no answer. Each window is summed afresh in library
//!   order (no running subtraction), so a window equals the plain sum of its terms bit for bit; the cost is O(rows × window),
//!   and rows × window above 2^30 is refused.
//! - `lag_diff` (`lag ≥ 1`): the value `lag` places earlier in the sequence (lag), or the row's value minus it (diff); no answer when
//!   either is missing or the sequence is too short.

use crate::column::{Column, Keys, Mask};
use crate::error::{alloc, refuse, room, Result};
use crate::moments::{java_max, java_min};
use crate::sum::Summer;

/// The most terms one `rolling` call may read (rows × window): each window is summed afresh, so the cost is bounded here.
pub const MAX_ROLLING_TERMS: usize = 1 << 30;

/// A running figure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Running {
    /// The library-order sum.
    Sum,
    /// The smallest value (Java `Math.min`).
    Min,
    /// The largest value (Java `Math.max`).
    Max,
    /// The sum over the count of present values (rolling only).
    Mean,
}

impl Running {
    /// The figures in ABI order (0 sum, 1 min, 2 max, 3 mean).
    pub const ALL: [Running; 4] = [Running::Sum, Running::Min, Running::Max, Running::Mean];
}

/// The rows of every sequence, one after the other: `(rows, runs)` with `runs` the end of each sequence in `rows`.
fn sequences(n: usize, partition: Option<Keys<'_>>, order: Option<&[u32]>) -> Result<(Vec<u32>, Vec<usize>)> {
    if n > u32::MAX as usize {
        return refuse(format!("a window takes at most {} rows: {n}", u32::MAX));
    }
    if let Some(p) = partition {
        if p.len() != n {
            return refuse(format!("the partition has {} rows, the values {n}", p.len()));
        }
    }
    let mut seq: Vec<u32> = room(n)?;
    match order {
        None => seq.extend(0..n as u32),
        Some(o) => {
            if o.len() != n {
                return refuse(format!("the order has {} rows, the values {n}", o.len()));
            }
            let mut seen = Mask::try_none(n)?;
            for (j, &r) in o.iter().enumerate() {
                if r as usize >= n || seen.get(r as usize) {
                    return refuse(format!("the order is not a permutation of the rows: {r} at position {j}"));
                }
                seen.set(r as usize, true);
            }
            seq.extend_from_slice(o);
        }
    }
    let Some(p) = partition else {
        let mut runs = room(1)?;
        if n > 0 {
            runs.push(n);
        }
        return Ok((seq, runs));
    };
    // the position of each row in the sequence, then the rows with a code sorted by (code, position)
    let mut pos = alloc(n, 0u32)?;
    for (j, &r) in seq.iter().enumerate() {
        pos[r as usize] = j as u32;
    }
    seq.retain(|&r| p.get(r as usize).is_some());
    let code = |r: u32| p.get(r as usize).unwrap_or(0);
    seq.sort_unstable_by(|&a, &b| code(a).cmp(&code(b)).then(pos[a as usize].cmp(&pos[b as usize])));
    let mut runs: Vec<usize> = room(0)?;
    for t in 1..=seq.len() {
        if t == seq.len() || code(seq[t]) != code(seq[t - 1]) {
            if runs.try_reserve(1).is_err() {
                return Err(crate::KernelError::out_of_memory(format!(
                    "not enough memory for {} values",
                    runs.len() + 1
                )));
            }
            runs.push(t);
        }
    }
    Ok((seq, runs))
}

/// The running sum, minimum or maximum of each row (see the module comment).
pub fn cumulate(values: Column<'_>, op: Running, partition: Option<Keys<'_>>, order: Option<&[u32]>) -> Result<(Vec<f64>, Mask)> {
    if op == Running::Mean {
        return refuse("cumulate takes sum, min or max");
    }
    let n = values.len();
    let (seq, runs) = sequences(n, partition, order)?;
    let mut out = alloc(n, 0.0f64)?;
    let mut present = Mask::try_none(n)?;
    let mut start = 0;
    for &end in &runs {
        let mut s = Summer::new();
        let mut best = f64::NAN;
        let mut any = false;
        for &r in &seq[start..end] {
            let r = r as usize;
            let Some(v) = values.get(r) else { continue };
            out[r] = match op {
                Running::Sum => {
                    s.push(v);
                    s.value()
                }
                Running::Min => {
                    best = if any { java_min(best, v) } else { v };
                    best
                }
                _ => {
                    best = if any { java_max(best, v) } else { v };
                    best
                }
            };
            any = true;
            present.set(r, true);
        }
        start = end;
    }
    Ok((out, present))
}

/// The rolling sum, mean, minimum or maximum of each row over the last `window` rows of its sequence (see the module comment).
pub fn rolling(
    values: Column<'_>,
    window: usize,
    op: Running,
    partition: Option<Keys<'_>>,
    order: Option<&[u32]>,
) -> Result<(Vec<f64>, Mask)> {
    let n = values.len();
    if window == 0 || window > n.max(1) {
        return refuse(format!("the window must be 1 to the number of rows {n}: {window}"));
    }
    if n.saturating_mul(window) > MAX_ROLLING_TERMS {
        return refuse(format!(
            "rolling over {n} rows with a window of {window} would read {} terms, more than 2^30",
            n.saturating_mul(window)
        ));
    }
    let (seq, runs) = sequences(n, partition, order)?;
    let mut out = alloc(n, 0.0f64)?;
    let mut present = Mask::try_none(n)?;
    let mut start = 0;
    for &end in &runs {
        let run = &seq[start..end];
        for t in 0..run.len() {
            let from = (t + 1).saturating_sub(window);
            let mut s = Summer::new();
            let mut best = f64::NAN;
            let mut count = 0usize;
            for &r in &run[from..=t] {
                let Some(v) = values.get(r as usize) else { continue };
                match op {
                    Running::Sum | Running::Mean => s.push(v),
                    Running::Min => best = if count == 0 { v } else { java_min(best, v) },
                    Running::Max => best = if count == 0 { v } else { java_max(best, v) },
                }
                count += 1;
            }
            if count == 0 {
                continue;
            }
            let r = run[t] as usize;
            out[r] = match op {
                Running::Sum => s.value(),
                Running::Mean => s.value() / count as f64,
                _ => best,
            };
            present.set(r, true);
        }
        start = end;
    }
    Ok((out, present))
}

/// The value `lag` places earlier in each row's sequence, or (with `diff`) the row's value minus it (see the module comment).
pub fn lag_diff(
    values: Column<'_>,
    lag: usize,
    diff: bool,
    partition: Option<Keys<'_>>,
    order: Option<&[u32]>,
) -> Result<(Vec<f64>, Mask)> {
    if lag == 0 {
        return refuse("the lag must be at least 1");
    }
    let n = values.len();
    let (seq, runs) = sequences(n, partition, order)?;
    let mut out = alloc(n, 0.0f64)?;
    let mut present = Mask::try_none(n)?;
    let mut start = 0;
    for &end in &runs {
        let run = &seq[start..end];
        for t in lag..run.len() {
            let r = run[t] as usize;
            let Some(before) = values.get(run[t - lag] as usize) else {
                continue;
            };
            let answer = if diff {
                let Some(v) = values.get(r) else { continue };
                v - before
            } else {
                before
            };
            out[r] = answer;
            present.set(r, true);
        }
        start = end;
    }
    Ok((out, present))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sum::sum;

    fn present_values(out: &(Vec<f64>, Mask)) -> Vec<Option<f64>> {
        out.0.iter().enumerate().map(|(i, &v)| out.1.get(i).then_some(v)).collect()
    }

    #[test]
    fn cumulate_with_partition_order_and_nulls() {
        let v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bits = [0b11_1011u8]; // row 2 missing
        let c = Column::new(&v, Some(&bits)).unwrap();
        let p = [0u32, 1, 0, 1, 0, 1];
        let order = [5u32, 4, 3, 2, 1, 0];
        let s = cumulate(c, Running::Sum, Some(Keys::dense(&p)), Some(&order)).unwrap();
        assert_eq!(
            present_values(&s),
            vec![Some(6.0), Some(12.0), None, Some(10.0), Some(5.0), Some(6.0)]
        );
        let m = cumulate(c, Running::Max, None, None).unwrap();
        assert_eq!(
            present_values(&m),
            vec![Some(1.0), Some(2.0), None, Some(4.0), Some(5.0), Some(6.0)]
        );
        assert!(cumulate(c, Running::Sum, None, Some(&[0, 1, 2, 3, 4, 4]))
            .unwrap_err()
            .message()
            .contains("not a permutation"));
        assert!(cumulate(c, Running::Mean, None, None).is_err());
    }

    #[test]
    fn running_sum_equals_the_plain_sum_of_the_prefix() {
        let n = 300;
        let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.577_215_664_9).fract() * 1e6 - 3e5).collect();
        let s = cumulate(Column::dense(&v), Running::Sum, None, None).unwrap();
        for t in [0, 1, 127, 128, 129, 256, 257, 299] {
            assert_eq!(s.0[t].to_bits(), sum(&v[..=t]).to_bits(), "t={t}");
        }
    }

    #[test]
    fn rolling_windows_are_summed_afresh() {
        let n = 400;
        let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.311_029_995_7).fract() * 1e3 - 450.0).collect();
        for w in [1, 2, 128, 129, 257, 400] {
            let s = rolling(Column::dense(&v), w, Running::Sum, None, None).unwrap();
            let m = rolling(Column::dense(&v), w, Running::Mean, None, None).unwrap();
            let lo = rolling(Column::dense(&v), w, Running::Min, None, None).unwrap();
            for t in [0, 1, w - 1, w, 399] {
                if t >= n {
                    continue;
                }
                let win = &v[(t + 1).saturating_sub(w)..=t];
                assert_eq!(s.0[t].to_bits(), sum(win).to_bits(), "w={w} t={t}");
                assert_eq!(m.0[t].to_bits(), (sum(win) / win.len() as f64).to_bits());
                assert_eq!(lo.0[t], win.iter().cloned().fold(f64::INFINITY, f64::min));
            }
        }
        assert!(rolling(Column::dense(&v), 0, Running::Sum, None, None).is_err());
        assert!(rolling(Column::dense(&v), 401, Running::Sum, None, None).is_err());
        let big = vec![0.0; 40_000];
        let e = rolling(Column::dense(&big), 30_000, Running::Sum, None, None).unwrap_err();
        assert_eq!(
            e.message(),
            "rolling over 40000 rows with a window of 30000 would read 1200000000 terms, more than 2^30"
        );
        let bits = [0b0000_0101u8];
        let r = rolling(Column::new(&v[..3], Some(&bits)).unwrap(), 1, Running::Sum, None, None).unwrap();
        assert_eq!(r.1.to_bools(), vec![true, false, true]);
    }

    #[test]
    fn lags_and_differences() {
        let v = [1.0, 4.0, 9.0, 16.0, 25.0];
        let p = [0u32, 0, 1, 0, 1];
        let l = lag_diff(Column::dense(&v), 1, false, Some(Keys::dense(&p)), None).unwrap();
        assert_eq!(present_values(&l), vec![None, Some(1.0), None, Some(4.0), Some(9.0)]);
        let d = lag_diff(Column::dense(&v), 2, true, None, None).unwrap();
        assert_eq!(present_values(&d), vec![None, None, Some(8.0), Some(12.0), Some(16.0)]);
        assert!(lag_diff(Column::dense(&v), 0, true, None, None).is_err());
    }
}
