/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Joins of two tables (AN-J): index pairs, never values. The caller gathers the columns it wants by the pairs.
//!
//! **Twin:** `Tables.join` and `Tables.joinAsof` of the math-frame Java engine (`JavaFrameEngine`, keys of `Keys.normal`).
//!
//! **Keys.** 1 to 4 key columns a side ([`MAX_KEY_COLUMNS`]), the same kinds in the same places on both sides: `u32` codes (a
//! shared dictionary, or [`crate::keys::key_combine`] with the same sizes on both sides), `i64`, or `f64`. Two rows match when every
//! key column is equal; for `f64` keys `-0.0` and `0.0` are one key and every NaN is one key (NaN matches NaN), as `Keys.normal`
//! makes them. A row with any key missing (validity bit clear) matches nothing. A missing row's value is never read.
//!
//! **Equi-join** ([`hash_join`], [`merge_join`]): the pairs in the Java order: left rows ascending; for each, its matching right rows
//! ascending. `Inner` keeps the left rows with a match; `Left` keeps every left row, with the right index missing (and 0) where
//! nothing matches. Both functions give the same pairs: `hash_join` by an open-addressed table over the right keys (fixed hash, no
//! seed; chains in row order), `merge_join` by sorting both sides on the keys. The hash path has a bound on its probe steps
//! (8 a row): keys crafted to crowd the slots end it, and the call is answered by `merge_join` (same pairs, O(n log n)). The number of pairs is counted before any pair is
//! written; above the caller's cap (at most [`MAX_JOIN_PAIRS`]) the join is refused with a cap refusal
//! ([`KernelError::is_over_cap`]) naming the cap and the figure.
//!
//! **As-of join** ([`asof_join`]): for each left row, the last right row (in row order) with the same `by` keys whose `on` value is
//! at or below the left row's, kept only when `left - right <= tolerance` in `f64` (so infinite minus infinite, NaN, is no match,
//! and a NaN tolerance matches nothing). Both `on` columns must have a value in every row, no NaN, and be sorted ascending (Java's
//! words, naming the column). Both `on` columns are of one kind (Java's plan check). An `i64` `on` value is read as the nearest
//! `f64`, as `Column.getDouble`, so values above 2^53 that round to one double are one time. The answer has one entry per left row.
//!
//! No hash map of the standard library (its seed is random), no `unsafe`; every caller-sized buffer through the fallible allocator.

use std::cmp::Ordering;

use crate::column::{Column, Ints, Keys, Mask};
use crate::error::{alloc, refuse, room, KernelError, Result};
pub use crate::keys::MAX_KEY_COLUMNS;

/// The most pairs one equi-join may answer, whatever cap the caller asks for (2²⁶ pairs are 512 MiB of indexes and flags).
pub const MAX_JOIN_PAIRS: usize = 1 << 26;

/// Probe steps a row may cost the hash path on average before the call moves to `merge_join` (a table at most half full takes
/// about 1.5 a lookup on ordinary keys).
const PROBE_STEPS_PER_ROW: u64 = 8;

/// Probe steps every call may take whatever its size.
const PROBE_STEPS_FREE: u64 = 1024;

/// The marker of an empty slot and of the end of a chain (never a row: a side has at most `u32::MAX` rows).
const NONE: u32 = u32::MAX;

/// The values of one join key column.
#[derive(Debug, Clone, Copy)]
pub enum JoinKey<'a> {
    /// `u32` codes.
    U32(Keys<'a>),
    /// `i64` values.
    I64(Ints<'a>),
    /// `f64` values: `-0.0` equals `0.0`, NaN equals NaN.
    F64(Column<'a>),
}

impl JoinKey<'_> {
    fn len(&self) -> usize {
        match self {
            JoinKey::U32(c) => c.len(),
            JoinKey::I64(c) => c.len(),
            JoinKey::F64(c) => c.len(),
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            JoinKey::U32(_) => "u32",
            JoinKey::I64(_) => "i64",
            JoinKey::F64(_) => "f64",
        }
    }

    /// The key of row `i` as one number (`Keys.normal`): the code, the integer's bits, or the double's bits with `±0.0` → 0 and any
    /// NaN → the canonical NaN; `None` when missing.
    #[inline]
    fn norm(&self, i: usize) -> Option<u64> {
        match self {
            JoinKey::U32(c) => c.get(i).map(u64::from),
            JoinKey::I64(c) => c.get(i).map(|v| v as u64),
            JoinKey::F64(c) => c.get(i).map(|d| if d == 0.0 { 0 } else { crate::canonical(d).to_bits() }),
        }
    }
}

/// How an equi-join treats left rows without a match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinHow {
    /// Only left rows with a match.
    Inner,
    /// Every left row; the right index missing where nothing matches.
    Left,
}

/// The pairs of an equi-join: pair `p` is left row `left[p]` with right row `right[p]` when `right_present` is set at `p`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinPairs {
    /// The left row of each pair, ascending.
    pub left: Vec<u32>,
    /// The right row of each pair (0 where missing).
    pub right: Vec<u32>,
    /// Whether the pair has a right row (always set for `Inner`).
    pub right_present: Mask,
}

impl JoinPairs {
    /// The number of pairs.
    pub fn len(&self) -> usize {
        self.left.len()
    }

    /// Whether there is no pair.
    pub fn is_empty(&self) -> bool {
        self.left.is_empty()
    }
}

/// The match of each left row of an as-of join: right row `right[i]` when `present` is set at `i`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsofMatch {
    /// The matched right row of each left row (0 where none).
    pub right: Vec<u32>,
    /// Whether the left row has a match.
    pub present: Mask,
}

/// The number of rows of one side's key columns, checked.
fn side_rows(keys: &[JoinKey<'_>], side: &str, allow_none: bool) -> Result<Option<usize>> {
    if keys.len() > MAX_KEY_COLUMNS || (keys.is_empty() && !allow_none) {
        let low = if allow_none { 0 } else { 1 };
        return refuse(format!(
            "a join takes {low} to {MAX_KEY_COLUMNS} key columns a side: {} on the {side}",
            keys.len()
        ));
    }
    let Some(first) = keys.first() else {
        return Ok(None);
    };
    let n = first.len();
    if let Some((j, c)) = keys.iter().enumerate().find(|(_, c)| c.len() != n) {
        return refuse(format!("key column {j} on the {side} has {} rows, column 0 has {n}", c.len()));
    }
    check_rows(n, side)?;
    Ok(Some(n))
}

fn check_rows(n: usize, side: &str) -> Result<()> {
    if n > u32::MAX as usize {
        return refuse(format!("a join takes at most {} rows a side: {n} on the {side}", u32::MAX));
    }
    Ok(())
}

fn same_kinds(left: &[JoinKey<'_>], right: &[JoinKey<'_>]) -> Result<()> {
    if left.len() != right.len() {
        return refuse(format!("{} key columns on the left and {} on the right", left.len(), right.len()));
    }
    for (j, (l, r)) in left.iter().zip(right).enumerate() {
        if l.kind() != r.kind() {
            return refuse(format!("key column {j} is {} on the left and {} on the right", l.kind(), r.kind()));
        }
    }
    Ok(())
}

/// The full key of row `i` into `out` (one number a column); false when any key column is missing.
#[inline]
fn key_of(keys: &[JoinKey<'_>], i: usize, out: &mut [u64; MAX_KEY_COLUMNS]) -> bool {
    for (j, c) in keys.iter().enumerate() {
        match c.norm(i) {
            Some(v) => out[j] = v,
            None => return false,
        }
    }
    true
}

#[inline]
fn all_present(keys: &[JoinKey<'_>], i: usize) -> bool {
    keys.iter().all(|c| c.norm(i).is_some())
}

/// Compares the keys of two present rows (the order is of the key numbers: it only has to group equal keys together).
#[inline]
fn cmp_keys(a: &[JoinKey<'_>], i: usize, b: &[JoinKey<'_>], j: usize) -> Ordering {
    for (x, y) in a.iter().zip(b) {
        match x.norm(i).cmp(&y.norm(j)) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    Ordering::Equal
}

/// The caller's cap, checked against the ceiling.
fn check_cap(max_pairs: usize) -> Result<()> {
    if max_pairs > MAX_JOIN_PAIRS {
        return refuse(format!("a join cap is at most {MAX_JOIN_PAIRS} pairs: {max_pairs}"));
    }
    Ok(())
}

/// The counted pairs against the cap: a cap refusal names the cap and the figure.
fn within_cap(total: u64, max_pairs: usize) -> Result<usize> {
    if total > max_pairs as u64 {
        return Err(KernelError::over_cap(format!(
            "the join gives {total} pairs, above the cap of {max_pairs}"
        )));
    }
    Ok(total as usize)
}

/// Room for `total` pairs.
fn pairs_room(total: usize) -> Result<JoinPairs> {
    Ok(JoinPairs {
        left: room(total)?,
        right: room(total)?,
        right_present: Mask::try_none(total)?,
    })
}

fn check_equi(left: &[JoinKey<'_>], right: &[JoinKey<'_>], max_pairs: usize) -> Result<(usize, usize)> {
    let nl = side_rows(left, "left", false)?.unwrap_or(0);
    let nr = side_rows(right, "right", false)?.unwrap_or(0);
    same_kinds(left, right)?;
    check_cap(max_pairs)?;
    Ok((nl, nr))
}

/// SplitMix64's finaliser: a fixed mix, the same on every host.
#[inline]
fn mix(z: u64) -> u64 {
    let z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn hash(key: &[u64]) -> u64 {
    key.iter().fold(0u64, |h, &v| mix(h ^ v))
}

/// An open-addressed table over the right keys: per slot the first right row of the key and the number of rows with it; per right
/// row the next row with the same key (ascending).
struct Table {
    heads: Vec<u32>,
    counts: Vec<u32>,
    next: Vec<u32>,
    mask: usize,
}

impl Table {
    /// The table, or `None` when the probes pass the budget (keys crowded into one run of slots).
    fn build(right: &[JoinKey<'_>], nr: usize, budget: &mut u64) -> Result<Option<Table>> {
        // at most half full: at least twice the rows, a power of two
        let slots = nr
            .max(8)
            .checked_mul(2)
            .and_then(usize::checked_next_power_of_two)
            .ok_or_else(|| KernelError::out_of_memory(format!("not enough memory for a join table over {nr} rows")))?;
        let mut t = Table {
            heads: alloc(slots, NONE)?,
            counts: alloc(slots, 0u32)?,
            next: alloc(nr, NONE)?,
            mask: slots - 1,
        };
        let w = right.len();
        let mut k = [0u64; MAX_KEY_COLUMNS];
        // from the last row back, each row put in front: every chain ascends
        for j in (0..nr).rev() {
            if !key_of(right, j, &mut k) {
                continue;
            }
            let Some(s) = t.slot(right, &k[..w], budget) else {
                return Ok(None);
            };
            t.next[j] = t.heads[s];
            t.heads[s] = j as u32;
            t.counts[s] += 1;
        }
        Ok(Some(t))
    }

    /// The slot of the key: its own, or the empty slot where it would go; `None` when the budget of probe steps is spent.
    #[inline]
    fn slot(&self, right: &[JoinKey<'_>], key: &[u64], budget: &mut u64) -> Option<usize> {
        let mut s = hash(key) as usize & self.mask;
        loop {
            let r = self.heads[s];
            if r == NONE || right.iter().zip(key).all(|(c, &v)| c.norm(r as usize) == Some(v)) {
                return Some(s);
            }
            *budget = budget.checked_sub(1)?;
            s = (s + 1) & self.mask;
        }
    }
}

/// Equi-join by a hash table over the right keys; the pairs in the Java order (module comment).
pub fn hash_join(left: &[JoinKey<'_>], right: &[JoinKey<'_>], how: JoinHow, max_pairs: usize) -> Result<JoinPairs> {
    let (nl, nr) = check_equi(left, right, max_pairs)?;
    // a bound on the probe steps of the build and the count (the write repeats the count's probes): crafted keys that crowd the
    // slots end the hash path and the call is answered by `merge_join`, the same pairs in the same order, in O(n log n)
    let mut budget = PROBE_STEPS_PER_ROW * (nl as u64 + nr as u64) + PROBE_STEPS_FREE;
    let Some(t) = Table::build(right, nr, &mut budget)? else {
        return merge_join(left, right, how, max_pairs);
    };
    let w = left.len();
    let mut k = [0u64; MAX_KEY_COLUMNS];
    // Ok(slot of a key with rows) / Ok(None) no match / Err(()) budget spent
    let find = |i: usize, k: &mut [u64; MAX_KEY_COLUMNS], budget: &mut u64| -> std::result::Result<Option<usize>, ()> {
        if !key_of(left, i, k) {
            return Ok(None);
        }
        let s = t.slot(right, &k[..w], budget).ok_or(())?;
        Ok((t.heads[s] != NONE).then_some(s))
    };
    let mut total: u64 = 0;
    for i in 0..nl {
        total += match find(i, &mut k, &mut budget) {
            Ok(Some(s)) => u64::from(t.counts[s]),
            Ok(None) => u64::from(how == JoinHow::Left),
            Err(()) => return merge_join(left, right, how, max_pairs),
        };
    }
    let total = within_cap(total, max_pairs)?;
    let mut out = pairs_room(total)?;
    let mut unbounded = u64::MAX;
    for i in 0..nl {
        match find(i, &mut k, &mut unbounded).unwrap_or(None) {
            Some(s) => {
                let mut r = t.heads[s];
                while r != NONE {
                    out.right_present.set(out.left.len(), true);
                    out.left.push(i as u32);
                    out.right.push(r);
                    r = t.next[r as usize];
                }
            }
            None if how == JoinHow::Left => {
                out.left.push(i as u32);
                out.right.push(0);
            }
            None => {}
        }
    }
    Ok(out)
}

/// The rows of a side with every key present, sorted by key then row.
fn sorted_rows(keys: &[JoinKey<'_>], n: usize) -> Result<Vec<u32>> {
    let mut idx: Vec<u32> = room(n)?;
    idx.extend((0..n).filter(|&i| all_present(keys, i)).map(|i| i as u32));
    idx.sort_unstable_by(|&a, &b| cmp_keys(keys, a as usize, keys, b as usize).then(a.cmp(&b)));
    Ok(idx)
}

/// Equi-join by sorting both sides on the keys; the same pairs as [`hash_join`].
pub fn merge_join(left: &[JoinKey<'_>], right: &[JoinKey<'_>], how: JoinHow, max_pairs: usize) -> Result<JoinPairs> {
    let (nl, nr) = check_equi(left, right, max_pairs)?;
    let li = sorted_rows(left, nl)?;
    let ri = sorted_rows(right, nr)?;
    // per left row: its run of right rows in `ri` (start, length); length 0 = no match
    let mut start = alloc(nl, 0u32)?;
    let mut count = alloc(nl, 0u32)?;
    let (mut a, mut b) = (0usize, 0usize);
    while a < li.len() && b < ri.len() {
        let (l, r) = (li[a] as usize, ri[b] as usize);
        match cmp_keys(left, l, right, r) {
            Ordering::Less => a += 1,
            Ordering::Greater => b += 1,
            Ordering::Equal => {
                let mut e = b + 1;
                while e < ri.len() && cmp_keys(right, ri[e] as usize, right, r) == Ordering::Equal {
                    e += 1;
                }
                while a < li.len() && cmp_keys(left, li[a] as usize, right, r) == Ordering::Equal {
                    start[li[a] as usize] = b as u32;
                    count[li[a] as usize] = (e - b) as u32;
                    a += 1;
                }
                b = e;
            }
        }
    }
    let left_all = how == JoinHow::Left;
    let total: u64 = count.iter().map(|&c| if c == 0 { u64::from(left_all) } else { u64::from(c) }).sum();
    let total = within_cap(total, max_pairs)?;
    let mut out = pairs_room(total)?;
    for i in 0..nl {
        let (s, c) = (start[i] as usize, count[i] as usize);
        if c > 0 {
            for &r in &ri[s..s + c] {
                out.right_present.set(out.left.len(), true);
                out.left.push(i as u32);
                out.right.push(r);
            }
        } else if left_all {
            out.left.push(i as u32);
            out.right.push(0);
        }
    }
    Ok(out)
}

/// The `on` column of an as-of join.
#[derive(Debug, Clone, Copy)]
pub enum OnValues<'a> {
    /// `f64` values.
    F64(Column<'a>),
    /// `i64` values, read as the nearest `f64`.
    I64(Ints<'a>),
}

impl OnValues<'_> {
    fn kind(&self) -> &'static str {
        match self {
            OnValues::F64(_) => "f64",
            OnValues::I64(_) => "i64",
        }
    }

    fn len(&self) -> usize {
        match self {
            OnValues::F64(c) => c.len(),
            OnValues::I64(c) => c.len(),
        }
    }

    #[inline]
    fn get(&self, i: usize) -> Option<f64> {
        match self {
            OnValues::F64(c) => c.get(i),
            OnValues::I64(c) => c.get(i).map(|v| v as f64),
        }
    }

    /// Java's `checkSorted`: a value in every row, no NaN, ascending.
    fn check_sorted(&self, name: &str, side: &str) -> Result<()> {
        let mut before = f64::NEG_INFINITY;
        for i in 0..self.len() {
            let x = match self.get(i) {
                Some(x) if !x.is_nan() => x,
                _ => {
                    return refuse(format!(
                        "join_asof needs a value in every row of '{name}' on the {side} side (null or NaN at row {i})"
                    ))
                }
            };
            if i > 0 && x < before {
                return refuse(format!(
                    "join_asof needs the {side} side sorted ascending by '{name}' (row {i} is lower than the row before)"
                ));
            }
            before = x;
        }
        Ok(())
    }
}

/// As-of join (module comment): one entry per left row. Pass `f64::INFINITY` as the tolerance for none; `on_name` is the column's
/// name, for the refusal words only (Java's words name it).
pub fn asof_join(
    left_on: OnValues<'_>,
    right_on: OnValues<'_>,
    left_by: &[JoinKey<'_>],
    right_by: &[JoinKey<'_>],
    tolerance: f64,
    on_name: &str,
) -> Result<AsofMatch> {
    let nl = left_on.len();
    let nr = right_on.len();
    check_rows(nl, "left")?;
    check_rows(nr, "right")?;
    for (by, n, side) in [(left_by, nl, "left"), (right_by, nr, "right")] {
        if let Some(m) = side_rows(by, side, true)? {
            if m != n {
                return refuse(format!("the by columns on the {side} have {m} rows, the on column {n}"));
            }
        }
    }
    if left_on.kind() != right_on.kind() {
        return refuse(format!(
            "join_asof 'on' column '{on_name}' must be a number of the same type on both sides"
        ));
    }
    same_kinds(left_by, right_by)?;
    left_on.check_sorted(on_name, "left")?;
    right_on.check_sorted(on_name, "right")?;
    // the right rows by key then row: a key's rows are one run, ascending in row order and so in `on`
    let ri = sorted_rows(right_by, nr)?;
    let ro = |r: u32| right_on.get(r as usize).unwrap_or(f64::NAN);
    let mut out = AsofMatch {
        right: alloc(nl, 0u32)?,
        present: Mask::try_none(nl)?,
    };
    for i in 0..nl {
        if !all_present(left_by, i) {
            continue;
        }
        let lo = ri.partition_point(|&r| cmp_keys(right_by, r as usize, left_by, i) == Ordering::Less);
        let hi = lo + ri[lo..].partition_point(|&r| cmp_keys(right_by, r as usize, left_by, i) == Ordering::Equal);
        let run = &ri[lo..hi];
        let x = left_on.get(i).unwrap_or(f64::NAN);
        let p = run.partition_point(|&r| ro(r) <= x);
        if p == 0 {
            continue;
        }
        let best = run[p - 1];
        if x - ro(best) <= tolerance {
            out.right[i] = best;
            out.present.set(i, true);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(p: &JoinPairs) -> Vec<(u32, Option<u32>)> {
        (0..p.len())
            .map(|t| (p.left[t], p.right_present.get(t).then_some(p.right[t])))
            .collect()
    }

    fn both(left: &[JoinKey<'_>], right: &[JoinKey<'_>], how: JoinHow) -> Vec<(u32, Option<u32>)> {
        let h = hash_join(left, right, how, MAX_JOIN_PAIRS).unwrap();
        let m = merge_join(left, right, how, MAX_JOIN_PAIRS).unwrap();
        assert_eq!(h, m, "hash and merge differ");
        pairs(&h)
    }

    #[test]
    fn inner_and_left_in_java_order_with_nulls() {
        let l = [3u32, 1, 2, 3, 9];
        let lbits = [0b1_0111u8]; // row 3 missing
        let r = [3u32, 3, 1, 7, 3];
        let rbits = [0b1_1101u8]; // row 1 missing
        let left = [JoinKey::U32(Keys::new(&l, Some(&lbits)).unwrap())];
        let right = [JoinKey::U32(Keys::new(&r, Some(&rbits)).unwrap())];
        assert_eq!(both(&left, &right, JoinHow::Inner), vec![(0, Some(0)), (0, Some(4)), (1, Some(2))]);
        assert_eq!(
            both(&left, &right, JoinHow::Left),
            vec![(0, Some(0)), (0, Some(4)), (1, Some(2)), (2, None), (3, None), (4, None)]
        );
    }

    #[test]
    fn f64_keys_signed_zero_one_key_nan_matches_nan() {
        let odd_nan = f64::from_bits(0xfff8_0000_0000_0001);
        let l = [0.0, f64::NAN, -1.5, f64::INFINITY];
        let r = [-0.0, odd_nan, 1.5, f64::INFINITY, 0.0];
        let left = [JoinKey::F64(Column::dense(&l))];
        let right = [JoinKey::F64(Column::dense(&r))];
        assert_eq!(
            both(&left, &right, JoinHow::Inner),
            vec![(0, Some(0)), (0, Some(4)), (1, Some(1)), (3, Some(3))]
        );
    }

    #[test]
    fn composite_keys_and_i64() {
        let a = [1i64, 1, 2, i64::MIN];
        let b = [5u32, 6, 5, 0];
        let ra = [1i64, 2, 1, i64::MIN, 1];
        let rb = [6u32, 5, 6, 0, 5];
        let left = [JoinKey::I64(Ints::dense(&a)), JoinKey::U32(Keys::dense(&b))];
        let right = [JoinKey::I64(Ints::dense(&ra)), JoinKey::U32(Keys::dense(&rb))];
        assert_eq!(
            both(&left, &right, JoinHow::Inner),
            vec![(0, Some(4)), (1, Some(0)), (1, Some(2)), (2, Some(1)), (3, Some(3))]
        );
    }

    #[test]
    fn cap_is_counted_before_writing_and_refused_with_the_figure() {
        let l = [1u32; 4];
        let r = [1u32; 5];
        let left = [JoinKey::U32(Keys::dense(&l))];
        let right = [JoinKey::U32(Keys::dense(&r))];
        for f in [hash_join, merge_join] {
            assert_eq!(f(&left, &right, JoinHow::Inner, 20).unwrap().len(), 20);
            let e = f(&left, &right, JoinHow::Inner, 19).unwrap_err();
            assert!(e.is_over_cap());
            assert_eq!(e.message(), "the join gives 20 pairs, above the cap of 19");
            let e = f(&left, &right, JoinHow::Inner, MAX_JOIN_PAIRS + 1).unwrap_err();
            assert!(!e.is_over_cap());
            assert_eq!(e.message(), "a join cap is at most 67108864 pairs: 67108865");
        }
    }

    #[test]
    fn refusals_of_shape_and_kind() {
        let u = [1u32, 2];
        let i = [1i64, 2];
        let short = [1u32];
        let ku = [JoinKey::U32(Keys::dense(&u))];
        let ki = [JoinKey::I64(Ints::dense(&i))];
        let e = hash_join(&ku, &ki, JoinHow::Inner, 10).unwrap_err();
        assert_eq!(e.message(), "key column 0 is u32 on the left and i64 on the right");
        let e = merge_join(&[], &ku, JoinHow::Inner, 10).unwrap_err();
        assert_eq!(e.message(), "a join takes 1 to 4 key columns a side: 0 on the left");
        let two = [JoinKey::U32(Keys::dense(&u)), JoinKey::U32(Keys::dense(&short))];
        let e = hash_join(&two, &two, JoinHow::Left, 10).unwrap_err();
        assert_eq!(e.message(), "key column 1 on the left has 1 rows, column 0 has 2");
        let e = hash_join(
            &ku,
            &two[..1].iter().chain(&two[..1]).copied().collect::<Vec<_>>(),
            JoinHow::Left,
            10,
        )
        .unwrap_err();
        assert_eq!(e.message(), "1 key columns on the left and 2 on the right");
        let five = [ku[0]; 5];
        assert!(hash_join(&five, &five, JoinHow::Inner, 10).is_err());
    }

    #[test]
    fn empty_sides() {
        let none: [u32; 0] = [];
        let some = [1u32, 2];
        let e = [JoinKey::U32(Keys::dense(&none))];
        let s = [JoinKey::U32(Keys::dense(&some))];
        assert!(both(&e, &s, JoinHow::Left).is_empty());
        assert_eq!(both(&s, &e, JoinHow::Left), vec![(0, None), (1, None)]);
        assert!(both(&s, &e, JoinHow::Inner).is_empty());
    }

    fn asof(m: &AsofMatch) -> Vec<Option<u32>> {
        (0..m.right.len()).map(|i| m.present.get(i).then_some(m.right[i])).collect()
    }

    #[test]
    fn asof_last_at_or_below_by_key_with_tolerance() {
        let lt = [1.0, 2.0, 3.0, 5.0, 10.0];
        let lk = [7u32, 7, 8, 7, 7];
        let rt = [0.5, 2.0, 2.0, 3.0, 9.0];
        let rk = [7u32, 7, 7, 8, 8];
        let lby = [JoinKey::U32(Keys::dense(&lk))];
        let rby = [JoinKey::U32(Keys::dense(&rk))];
        let on = |v| OnValues::F64(Column::dense(v));
        let m = asof_join(on(&lt), on(&rt), &lby, &rby, f64::INFINITY, "on").unwrap();
        // ties at 2.0 take the later row; key 8 at 3.0 takes row 3
        assert_eq!(asof(&m), vec![Some(0), Some(2), Some(3), Some(2), Some(2)]);
        let m = asof_join(on(&lt), on(&rt), &lby, &rby, 0.5, "on").unwrap();
        assert_eq!(asof(&m), vec![Some(0), Some(2), Some(3), None, None]);
        let m = asof_join(on(&lt), on(&rt), &[], &[], f64::INFINITY, "on").unwrap();
        assert_eq!(asof(&m), vec![Some(0), Some(2), Some(3), Some(3), Some(4)]);
        let m = asof_join(on(&lt), on(&rt), &[], &[], f64::NAN, "on").unwrap();
        assert_eq!(asof(&m), vec![None; 5]);
    }

    #[test]
    fn asof_infinities_null_by_and_i64_on() {
        let lt = [f64::NEG_INFINITY, 0.0, f64::INFINITY];
        let rt = [f64::NEG_INFINITY, -0.0, f64::INFINITY];
        let on = |v| OnValues::F64(Column::dense(v));
        // -inf - -inf and inf - inf are NaN: no match, as in Java
        let m = asof_join(on(&lt), on(&rt), &[], &[], f64::INFINITY, "on").unwrap();
        assert_eq!(asof(&m), vec![None, Some(1), None]);
        let li = [10i64, 20];
        let ri = [5i64, 20];
        let lk = [1u32, 1];
        let bits = [0b01u8];
        let lby = [JoinKey::U32(Keys::new(&lk, Some(&bits)).unwrap())];
        let rby = [JoinKey::U32(Keys::dense(&lk))];
        let m = asof_join(
            OnValues::I64(Ints::dense(&li)),
            OnValues::I64(Ints::dense(&ri)),
            &lby,
            &rby,
            100.0,
            "on",
        )
        .unwrap();
        assert_eq!(asof(&m), vec![Some(0), None]);
    }

    #[test]
    fn asof_refusals_in_java_words() {
        let on = |v| OnValues::F64(Column::dense(v));
        let e = asof_join(on(&[1.0, f64::NAN]), on(&[1.0]), &[], &[], 1.0, "on").unwrap_err();
        assert_eq!(
            e.message(),
            "join_asof needs a value in every row of 'on' on the left side (null or NaN at row 1)"
        );
        let e = asof_join(on(&[1.0]), on(&[2.0, 1.0]), &[], &[], 1.0, "on").unwrap_err();
        assert_eq!(
            e.message(),
            "join_asof needs the right side sorted ascending by 'on' (row 1 is lower than the row before)"
        );
        let v = [1.0, 2.0];
        let bits = [0b10u8];
        let e = asof_join(
            OnValues::F64(Column::new(&v, Some(&bits)).unwrap()),
            on(&[1.0]),
            &[],
            &[],
            1.0,
            "on",
        )
        .unwrap_err();
        assert!(e.message().contains("null or NaN at row 0"));
        let k = [1u32];
        let e = asof_join(
            on(&v),
            on(&[1.0]),
            &[JoinKey::U32(Keys::dense(&k))],
            &[JoinKey::U32(Keys::dense(&k))],
            1.0,
            "on",
        )
        .unwrap_err();
        assert_eq!(e.message(), "the by columns on the left have 1 rows, the on column 2");
        let i = [1i64];
        let e = asof_join(on(&[1.0]), OnValues::I64(Ints::dense(&i)), &[], &[], 1.0, "ts").unwrap_err();
        assert_eq!(
            e.message(),
            "join_asof 'on' column 'ts' must be a number of the same type on both sides"
        );
        // 0.0 then -0.0 is not a descent (Java compares with <)
        assert!(asof_join(on(&[0.0, -0.0]), on(&[0.0]), &[], &[], 1.0, "on").is_ok());
    }

    /// The inverse of [`mix`] (each step of SplitMix64's finaliser undone), to craft keys that all fall in slot 0.
    fn unmix(z: u64) -> u64 {
        fn inv(c: u64) -> u64 {
            let mut x = c;
            for _ in 0..6 {
                x = x.wrapping_mul(2u64.wrapping_sub(c.wrapping_mul(x)));
            }
            x
        }
        let z = z ^ (z >> 31) ^ (z >> 62);
        let z = z.wrapping_mul(inv(0x94d0_49bb_1331_11eb));
        let z = z ^ (z >> 27) ^ (z >> 54);
        let z = z.wrapping_mul(inv(0xbf58_476d_1ce4_e5b9));
        let z = z ^ (z >> 30) ^ (z >> 60);
        z.wrapping_sub(0x9e37_79b9_7f4a_7c15)
    }

    #[test]
    fn crafted_colliding_keys_end_the_hash_path_and_merge_answers_the_same() {
        let n = 3000usize;
        let r: Vec<i64> = (1..=n as u64)
            .map(|k| {
                let v = unmix(k << 32);
                assert_eq!(hash(&[v]), k << 32, "every crafted key lands in slot 0");
                v as i64
            })
            .collect();
        let mut l: Vec<i64> = r.iter().rev().copied().collect();
        l.extend([1, 2, 3]);
        let left = [JoinKey::I64(Ints::dense(&l))];
        let right = [JoinKey::I64(Ints::dense(&r))];
        // the build alone passes the budget a join of these sizes may spend
        let mut budget = PROBE_STEPS_PER_ROW * (l.len() + r.len()) as u64 + PROBE_STEPS_FREE;
        assert!(Table::build(&right, n, &mut budget).unwrap().is_none());
        for how in [JoinHow::Inner, JoinHow::Left] {
            let h = hash_join(&left, &right, how, MAX_JOIN_PAIRS).unwrap();
            assert_eq!(h, merge_join(&left, &right, how, MAX_JOIN_PAIRS).unwrap());
            let want: Vec<(u32, Option<u32>)> = (0..l.len())
                .filter_map(|i| match (i < n, how) {
                    (true, _) => Some((i as u32, Some((n - 1 - i) as u32))),
                    (false, JoinHow::Left) => Some((i as u32, None)),
                    (false, JoinHow::Inner) => None,
                })
                .collect();
            assert_eq!(pairs(&h), want);
        }
        // the cap still holds on the fallback path
        assert!(hash_join(&left, &right, JoinHow::Inner, n - 1).unwrap_err().is_over_cap());
        // ordinary keys stay on the hash path
        let plain: Vec<i64> = (0..n as i64).collect();
        let mut budget = PROBE_STEPS_PER_ROW * 2 * n as u64 + PROBE_STEPS_FREE;
        assert!(Table::build(&[JoinKey::I64(Ints::dense(&plain))], n, &mut budget)
            .unwrap()
            .is_some());
    }
}
