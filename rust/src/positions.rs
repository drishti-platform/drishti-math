/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Positions over scenarios: one column per position, one row per scenario. The total of a scenario is the library-order sum
//! ([`crate::sum`]) of its position values in position order. What-if totals scale positions (a scale of exactly `0.0` drops the
//! position: its term is left out, so an infinite value cannot turn into NaN) or keep only the positions a mask sets. The tail split
//! by position takes the scenarios that set the tail of the total and reads each position at those scenarios (the definitions of the
//! components of the shared table `s7.jsonl`).

use crate::column::Mask;
use crate::error::{refuse, room, Result};
use crate::sum::Summer;
use crate::tail::{check_confidence, ranks, tail_size};

/// Borrowed position columns of equal length (the scenarios).
#[derive(Debug, Clone)]
pub struct Positions<'a> {
    columns: Vec<&'a [f64]>,
    scenarios: usize,
}

impl<'a> Positions<'a> {
    /// Positions over the columns; columns of different lengths are refused, as is no column.
    pub fn new(columns: Vec<&'a [f64]>) -> Result<Self> {
        let Some(first) = columns.first() else {
            return refuse("there must be at least one position");
        };
        let scenarios = first.len();
        if let Some(j) = columns.iter().position(|c| c.len() != scenarios) {
            return refuse(format!(
                "position {j} has {} scenarios, position 0 has {scenarios}",
                columns[j].len()
            ));
        }
        Ok(Positions { columns, scenarios })
    }

    /// Positions over one row-major block (the ABI's `f64[][]`): `positions` rows of `scenarios` values each, row `j` being position
    /// `j`. The rows are borrowed in place; nothing is copied. A block whose length is not `positions * scenarios` is refused.
    pub fn from_block(block: &'a [f64], positions: usize, scenarios: usize) -> Result<Self> {
        if positions == 0 {
            return refuse("there must be at least one position");
        }
        if positions.checked_mul(scenarios) != Some(block.len()) {
            return refuse(format!(
                "the block holds {} values, {positions} positions of {scenarios} scenarios need {}",
                block.len(),
                positions.saturating_mul(scenarios)
            ));
        }
        let mut columns = room(positions)?;
        if scenarios == 0 {
            columns.extend((0..positions).map(|_| &block[..0]));
        } else {
            columns.extend(block.chunks_exact(scenarios));
        }
        Ok(Positions { columns, scenarios })
    }

    /// The number of positions.
    pub fn count(&self) -> usize {
        self.columns.len()
    }

    /// The number of scenarios.
    pub fn scenarios(&self) -> usize {
        self.scenarios
    }

    fn totals_with(&self, scale: impl Fn(usize) -> Option<f64>) -> Result<Vec<f64>> {
        let mut factors: Vec<(usize, f64)> = room(self.columns.len())?;
        factors.extend((0..self.columns.len()).filter_map(|j| scale(j).map(|f| (j, f))));
        let mut out = room(self.scenarios)?;
        out.extend((0..self.scenarios).map(|i| {
            let mut s = Summer::new();
            for &(j, f) in &factors {
                let v = self.columns[j][i];
                s.push(if f == 1.0 { v } else { f * v });
            }
            s.value()
        }));
        Ok(out)
    }

    /// The total of every scenario.
    pub fn total(&self) -> Result<Vec<f64>> {
        self.totals_with(|_| Some(1.0))
    }

    /// The total of every scenario with position `j` scaled by `scale[j]`; a scale of exactly `0.0` drops the position. A scale that
    /// is not finite is refused.
    pub fn scaled_total(&self, scale: &[f64]) -> Result<Vec<f64>> {
        if scale.len() != self.columns.len() {
            return refuse(format!("there are {} scales for {} positions", scale.len(), self.columns.len()));
        }
        if let Some(j) = scale.iter().position(|f| !f.is_finite()) {
            return refuse(format!("the scale of position {j} must be finite"));
        }
        self.totals_with(|j| if scale[j] == 0.0 { None } else { Some(scale[j]) })
    }

    /// The total of every scenario over the positions the mask keeps (one bit per position).
    /// The total per group of positions for every scenario: `codes` gives the group of each position (`0..groups`; a missing code
    /// leaves the position out); the answer is row-major, one row of `scenarios` totals per group, each the library-order sum of the
    /// group's positions in position order (a group with no position is all `0.0`). `groups * scenarios` above
    /// [`crate::group::MAX_GROUPS`] is refused.
    pub fn group_sum(&self, codes: crate::column::Keys<'_>, groups: usize) -> Result<Vec<f64>> {
        if codes.len() != self.columns.len() {
            return refuse(format!("there are {} codes for {} positions", codes.len(), self.columns.len()));
        }
        let cells = groups.saturating_mul(self.scenarios);
        if cells > crate::group::MAX_GROUPS {
            return refuse(format!(
                "{groups} groups of {} scenarios are more than {} cells",
                self.scenarios,
                crate::group::MAX_GROUPS
            ));
        }
        let mut acc = crate::error::alloc(cells, Summer::new())?;
        for (j, col) in self.columns.iter().enumerate() {
            let Some(g) = codes.get(j) else { continue };
            let g = g as usize;
            if g >= groups {
                return refuse(format!(
                    "the group code {g} of position {j} is not below the number of groups {groups}"
                ));
            }
            for (cell, &v) in acc[g * self.scenarios..(g + 1) * self.scenarios].iter_mut().zip(col.iter()) {
                cell.push(v);
            }
        }
        let mut out = room(cells)?;
        out.extend(acc.iter().map(Summer::value));
        Ok(out)
    }

    pub fn kept_total(&self, keep: &Mask) -> Result<Vec<f64>> {
        if keep.len() != self.columns.len() {
            return refuse(format!("the mask has {} positions, there are {}", keep.len(), self.columns.len()));
        }
        self.totals_with(|j| if keep.get(j) { Some(1.0) } else { None })
    }

    /// The tail of the total split by position at confidence `c`. The scenarios are ordered by total, worst first (stable).
    pub fn component_tail(&self, c: f64) -> Result<ComponentTail> {
        check_confidence(c)?;
        let n = self.scenarios;
        if n == 0 {
            return refuse("a tail needs at least one scenario");
        }
        let total = self.total()?;
        if let Some(i) = total.iter().position(|v| !v.is_finite()) {
            return refuse(format!("the total of scenario {i} is not finite"));
        }
        let t = tail_size(n, c)?;
        let (k, fl, f) = ranks(n, t);
        // worst first, ties by scenario number (a stable order); only the scenarios up to the last one read are put in order
        let last = (k - 1).max(fl.min(n - 1));
        let mut order: Vec<usize> = room(n)?;
        order.extend(0..n);
        let key = |a: &usize, b: &usize| total[*a].total_cmp(&total[*b]).then(a.cmp(b));
        let (prefix, _, _) = order.select_nth_unstable_by(last, key);
        prefix.sort_unstable_by(key);
        let m = self.columns.len();
        let mut out = ComponentTail {
            kth: crate::error::alloc(m, 0.0)?,
            interp: crate::error::alloc(m, 0.0)?,
            mean_kth: crate::error::alloc(m, 0.0)?,
            mean_fractional: crate::error::alloc(m, 0.0)?,
        };
        for (j, col) in self.columns.iter().enumerate() {
            let at = |r: usize| col[order[r]];
            out.kth[j] = -at(k - 1);
            out.interp[j] = if fl < 1 {
                -at(0)
            } else if f != 0.0 {
                -((1.0 - f) * at(fl - 1) + f * at(fl.min(n - 1)))
            } else {
                -at(fl - 1)
            };
            let mut worst = Summer::new();
            for r in 0..k {
                worst.push(at(r));
            }
            out.mean_kth[j] = -(worst.value() / k as f64);
            out.mean_fractional[j] = if t < 1.0 {
                -at(0)
            } else {
                let mut acc = Summer::new();
                for r in 0..fl {
                    acc.push(at(r));
                }
                if f != 0.0 && fl < n {
                    acc.push(f * at(fl));
                }
                -(acc.value() / t)
            };
        }
        Ok(out)
    }
}

/// The tail figures of every position at the tail scenarios of the total (each a loss, as in [`crate::tail::Tail`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentTail {
    /// Each position at the k-th worst scenario.
    pub kth: Vec<f64>,
    /// Each position interpolated as the quantile is.
    pub interp: Vec<f64>,
    /// Each position's mean over the k worst scenarios.
    pub mean_kth: Vec<f64>,
    /// Each position's fractional tail mean.
    pub mean_fractional: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tail::tail;

    fn book() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let a: Vec<f64> = (0..250).map(|i| ((i as f64) * 0.618_034).fract() * 200.0 - 100.0).collect();
        let b: Vec<f64> = (0..250).map(|i| ((i as f64) * 0.414_214).fract() * 80.0 - 45.0).collect();
        let c: Vec<f64> = (0..250).map(|i| ((i as f64) * 0.732_051).fract() * 30.0 - 10.0).collect();
        (a, b, c)
    }

    #[test]
    fn scaling_by_one_and_keeping_all_give_the_total() {
        let (a, b, c) = book();
        let p = Positions::new(vec![&a, &b, &c]).unwrap();
        let total = p.total().unwrap();
        assert_eq!(p.scaled_total(&[1.0, 1.0, 1.0]).unwrap(), total);
        assert_eq!(p.kept_total(&Mask::all(3)).unwrap(), total);
        let dropped = p.scaled_total(&[1.0, 0.0, 1.0]).unwrap();
        assert_eq!(dropped, p.kept_total(&Mask::from_bools(&[true, false, true])).unwrap());
        assert_eq!(dropped[7], a[7] + c[7]);
        let half = p.scaled_total(&[0.5, 1.0, 2.0]).unwrap();
        assert_eq!(half[3], 0.5 * a[3] + b[3] + 2.0 * c[3]);
    }

    #[test]
    fn a_block_view_equals_the_columns() {
        let (a, b, c) = book();
        let block: Vec<f64> = a.iter().chain(&b).chain(&c).copied().collect();
        let v = Positions::from_block(&block, 3, 250).unwrap();
        let p = Positions::new(vec![&a, &b, &c]).unwrap();
        assert_eq!(v.total().unwrap(), p.total().unwrap());
        assert_eq!(v.component_tail(0.99).unwrap(), p.component_tail(0.99).unwrap());
        assert!(std::ptr::eq(v.columns[1].as_ptr(), block[250..].as_ptr()));
        assert!(Positions::from_block(&block, 4, 250).is_err());
        assert!(Positions::from_block(&block, 0, 250).is_err());
    }

    #[test]
    fn dropping_an_infinite_position_does_not_make_nan() {
        let a = [1.0, 2.0];
        let b = [f64::INFINITY, 3.0];
        let p = Positions::new(vec![&a, &b]).unwrap();
        assert_eq!(p.scaled_total(&[1.0, 0.0]).unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn components_add_up_to_the_tail_of_the_total() {
        let (a, b, c) = book();
        let p = Positions::new(vec![&a, &b, &c]).unwrap();
        for conf in [0.99, 0.975, 0.95] {
            let ct = p.component_tail(conf).unwrap();
            let t = tail(&p.total().unwrap(), conf).unwrap();
            let add = |v: &[f64]| v.iter().sum::<f64>();
            assert!((add(&ct.kth) - t.kth).abs() < 1e-9);
            assert!((add(&ct.interp) - t.interp).abs() < 1e-9);
            assert!((add(&ct.mean_kth) - t.mean_kth).abs() < 1e-9);
            assert!((add(&ct.mean_fractional) - t.mean_fractional).abs() < 1e-9);
        }
    }

    #[test]
    fn refusals() {
        assert!(Positions::new(vec![]).is_err());
        assert!(Positions::new(vec![&[1.0, 2.0], &[1.0]]).is_err());
        let a = [1.0, 2.0];
        let p = Positions::new(vec![&a]).unwrap();
        assert!(p.scaled_total(&[1.0, 1.0]).is_err());
        assert!(p.scaled_total(&[f64::NAN]).is_err());
        assert!(p.kept_total(&Mask::all(2)).is_err());
        assert!(p.component_tail(1.5).is_err());
    }

    #[test]
    fn group_sum_equals_the_kept_total_of_each_group() {
        let width = 130;
        let block: Vec<f64> = (0..7 * width)
            .map(|i| ((i as f64) * 0.618_033_988_7).fract() * 200.0 - 90.0)
            .collect();
        let p = Positions::from_block(&block, 7, width).unwrap();
        let codes = [2u32, 0, 2, 1, 0, 2, 9];
        let bits = [0b011_1111u8];
        let k = crate::column::Keys::new(&codes, Some(&bits)).unwrap();
        let g = p.group_sum(k, 4).unwrap();
        for grp in 0..4u32 {
            let keep = Mask::from_bools(&(0..7).map(|j| j < 6 && codes[j] == grp).collect::<Vec<_>>());
            let want: Vec<f64> = if keep.count() == 0 {
                vec![0.0; width]
            } else {
                p.kept_total(&keep).unwrap()
            };
            let got = &g[grp as usize * width..(grp as usize + 1) * width];
            assert!(want.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits()), "group {grp}");
        }
        assert!(p.group_sum(crate::column::Keys::dense(&[0; 7]), 1 << 20).is_err());
        assert!(p
            .group_sum(crate::column::Keys::dense(&codes), 4)
            .unwrap_err()
            .message()
            .contains("code 9 of position 6"));
    }
}
