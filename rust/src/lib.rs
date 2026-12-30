/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! The Rust kernels of Drishti Math: the same definitions as the Java reference, on slices the caller owns.
//!
//! Every function takes numbers and returns numbers. There is no I/O, no clock, no randomness, no thread and no global state, so the
//! same inputs give the same bits on every host. Sums follow the one summation order of the library ([`sum`]): fixed blocks of 128
//! summed left to right, block sums combined pairwise; there is no fused multiply-add anywhere.
//!
//! The parts:
//! - [`sum`]: plain, weighted and streaming sums in the library's summation order;
//! - [`quantile`]: the nine sample quantile rules of Hyndman and Fan;
//! - [`tail`]: the lower-tail quantile and tail mean of a sample (value at risk and expected shortfall of a P&L vector), plain and weighted;
//! - [`group`]: sums per group key, with optional weights and row mask;
//! - [`filter`]: row masks from comparisons and key sets, combined and applied;
//! - [`histogram`]: equal-width histograms;
//! - [`join`]: equi-joins (hash and sort-merge, inner and left) and the as-of join, answered as index pairs;
//! - [`positions`]: what-if totals with positions scaled or dropped, and the tail split by position.
//!
//! Columns pass as values plus an optional validity bitmap in the Arrow layout ([`column::Column`]). The exported ABI is not part of
//! this crate yet.

#![forbid(unsafe_code)]

pub mod column;
pub mod error;
pub mod filter;
pub mod group;
pub mod histogram;
pub mod join;
pub mod keys;
pub mod moments;
pub mod order;
pub mod positions;
pub mod quantile;
pub mod sum;
pub mod tail;
pub mod window;

pub use column::{Column, Mask};
pub use error::{KernelError, Result};

/// The one NaN bit pattern the kernels hand out (`0x7ff8000000000000`, the same as Java's `Double.NaN`).
pub const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

/// The value, with any NaN replaced by the canonical NaN.
#[inline]
pub fn canonical(x: f64) -> f64 {
    if x.is_nan() {
        f64::from_bits(CANONICAL_NAN_BITS)
    } else {
        x
    }
}

/// Replaces every NaN of the slice by the canonical NaN, in place.
pub fn canonicalize(values: &mut [f64]) {
    for v in values.iter_mut() {
        *v = canonical(*v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_is_made_canonical() {
        let odd = f64::from_bits(0xfff8_0000_0000_0001);
        assert!(odd.is_nan());
        assert_eq!(canonical(odd).to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(canonical(-0.0).to_bits(), (-0.0f64).to_bits());
        let mut v = [1.0, odd, f64::INFINITY];
        canonicalize(&mut v);
        assert_eq!(v[1].to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(v[2], f64::INFINITY);
    }
}
