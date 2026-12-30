/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Columns and row masks in the Arrow layout: values plus an optional validity bitmap, one bit per row, least significant bit first,
//! 1 = present. A column without a bitmap has every row present.

use crate::error::{refuse, room, Result};

/// The number of bytes a bitmap of `len` rows takes.
#[inline]
pub fn bitmap_bytes(len: usize) -> usize {
    len.div_ceil(8)
}

/// Whether bit `i` of an Arrow bitmap is set.
#[inline]
pub fn bit(bitmap: &[u8], i: usize) -> bool {
    (bitmap[i >> 3] >> (i & 7)) & 1 == 1
}

pub(crate) fn check_bitmap(bitmap: Option<&[u8]>, len: usize, what: &str) -> Result<()> {
    if let Some(b) = bitmap {
        if b.len() < bitmap_bytes(len) {
            return refuse(format!(
                "the {what} bitmap has {} bytes, {len} rows need {}",
                b.len(),
                bitmap_bytes(len)
            ));
        }
    }
    Ok(())
}

/// A borrowed column of `f64` values with an optional validity bitmap.
#[derive(Debug, Clone, Copy)]
pub struct Column<'a> {
    values: &'a [f64],
    validity: Option<&'a [u8]>,
}

impl<'a> Column<'a> {
    /// A column over the values and the bitmap; a bitmap shorter than the rows need is refused.
    pub fn new(values: &'a [f64], validity: Option<&'a [u8]>) -> Result<Self> {
        check_bitmap(validity, values.len(), "validity")?;
        Ok(Column { values, validity })
    }

    /// A column where every row is present.
    pub fn dense(values: &'a [f64]) -> Self {
        Column { values, validity: None }
    }

    /// The number of rows.
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the column has no rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The raw values (a missing row holds whatever the producer wrote).
    #[inline]
    pub fn values(&self) -> &'a [f64] {
        self.values
    }

    /// The validity bitmap, if any.
    #[inline]
    pub fn validity(&self) -> Option<&'a [u8]> {
        self.validity
    }

    /// Whether row `i` is present.
    #[inline]
    pub fn is_valid(&self, i: usize) -> bool {
        match self.validity {
            None => true,
            Some(b) => bit(b, i),
        }
    }

    /// The value of row `i`, or `None` when it is missing.
    #[inline]
    pub fn get(&self, i: usize) -> Option<f64> {
        if self.is_valid(i) {
            Some(self.values[i])
        } else {
            None
        }
    }
}

/// A borrowed column of `u32` group or attribute codes with an optional validity bitmap.
#[derive(Debug, Clone, Copy)]
pub struct Keys<'a> {
    codes: &'a [u32],
    validity: Option<&'a [u8]>,
}

impl<'a> Keys<'a> {
    /// Keys over the codes and the bitmap; a bitmap shorter than the rows need is refused.
    pub fn new(codes: &'a [u32], validity: Option<&'a [u8]>) -> Result<Self> {
        check_bitmap(validity, codes.len(), "key validity")?;
        Ok(Keys { codes, validity })
    }

    /// Keys where every row is present.
    pub fn dense(codes: &'a [u32]) -> Self {
        Keys { codes, validity: None }
    }

    /// The number of rows.
    #[inline]
    pub fn len(&self) -> usize {
        self.codes.len()
    }

    /// Whether there are no rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    /// The code of row `i`, or `None` when it is missing.
    #[inline]
    pub fn get(&self, i: usize) -> Option<u32> {
        match self.validity {
            Some(b) if !bit(b, i) => None,
            _ => Some(self.codes[i]),
        }
    }
}

/// An `i64` column (Arrow `Int64`): values plus an optional validity bitmap.
#[derive(Debug, Clone, Copy)]
pub struct Ints<'a> {
    values: &'a [i64],
    validity: Option<&'a [u8]>,
}

impl<'a> Ints<'a> {
    /// A column; refused when the bitmap is too short.
    pub fn new(values: &'a [i64], validity: Option<&'a [u8]>) -> Result<Self> {
        check_bitmap(validity, values.len(), "validity")?;
        Ok(Ints { values, validity })
    }

    /// A column with every row present.
    pub fn dense(values: &'a [i64]) -> Self {
        Ints { values, validity: None }
    }

    /// The number of rows.
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether there is no row.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The value of row `i`, `None` when it is missing.
    #[inline]
    pub fn get(&self, i: usize) -> Option<i64> {
        match self.validity {
            Some(b) if !bit(b, i) => None,
            _ => Some(self.values[i]),
        }
    }
}

/// An owned row mask: one bit per row in the Arrow layout; bits past the last row are always zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mask {
    bits: Vec<u8>,
    len: usize,
}

impl Mask {
    /// A mask of `len` rows, all cleared.
    pub fn none(len: usize) -> Self {
        Mask {
            bits: vec![0; bitmap_bytes(len)],
            len,
        }
    }

    /// A mask of `len` rows, all cleared, or a refusal in words when the memory cannot be had.
    pub fn try_none(len: usize) -> Result<Self> {
        Ok(Mask {
            bits: crate::error::alloc(bitmap_bytes(len), 0u8)?,
            len,
        })
    }

    /// A mask of `len` rows, all set.
    pub fn all(len: usize) -> Self {
        let mut m = Mask {
            bits: vec![0xff; bitmap_bytes(len)],
            len,
        };
        m.clear_tail();
        m
    }

    /// A mask from one flag per row.
    pub fn from_bools(flags: &[bool]) -> Self {
        let mut m = Mask::none(flags.len());
        for (i, &f) in flags.iter().enumerate() {
            if f {
                m.set(i, true);
            }
        }
        m
    }

    /// A mask copied from an Arrow bitmap of `len` rows; a bitmap that is too short is refused.
    pub fn from_bitmap(bitmap: &[u8], len: usize) -> Result<Self> {
        check_bitmap(Some(bitmap), len, "mask")?;
        let mut m = Mask {
            bits: bitmap[..bitmap_bytes(len)].to_vec(),
            len,
        };
        m.clear_tail();
        Ok(m)
    }

    fn clear_tail(&mut self) {
        let r = self.len & 7;
        if r != 0 {
            let last = self.bits.len() - 1;
            self.bits[last] &= (1u8 << r) - 1;
        }
    }

    /// The number of rows.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the mask has no rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether row `i` is set.
    #[inline]
    pub fn get(&self, i: usize) -> bool {
        bit(&self.bits, i)
    }

    /// Sets or clears row `i`.
    #[inline]
    pub fn set(&mut self, i: usize, on: bool) {
        assert!(i < self.len, "row {i} is outside a mask of {} rows", self.len);
        if on {
            self.bits[i >> 3] |= 1 << (i & 7);
        } else {
            self.bits[i >> 3] &= !(1 << (i & 7));
        }
    }

    /// The number of rows set.
    pub fn count(&self) -> usize {
        self.bits.iter().map(|b| b.count_ones() as usize).sum()
    }

    /// The bitmap bytes (Arrow layout).
    pub fn as_bytes(&self) -> &[u8] {
        &self.bits
    }

    /// One flag per row.
    pub fn to_bools(&self) -> Vec<bool> {
        (0..self.len).map(|i| self.get(i)).collect()
    }

    fn same_len(&self, other: &Mask) -> Result<()> {
        if self.len != other.len {
            return refuse(format!("the masks differ in length: {} and {}", self.len, other.len));
        }
        Ok(())
    }

    /// Rows set in both masks.
    pub fn and(&self, other: &Mask) -> Result<Mask> {
        self.same_len(other)?;
        let mut bits = room(self.bits.len())?;
        bits.extend(self.bits.iter().zip(&other.bits).map(|(a, b)| a & b));
        Ok(Mask { bits, len: self.len })
    }

    /// Rows set in either mask.
    pub fn or(&self, other: &Mask) -> Result<Mask> {
        self.same_len(other)?;
        let mut bits = room(self.bits.len())?;
        bits.extend(self.bits.iter().zip(&other.bits).map(|(a, b)| a | b));
        Ok(Mask { bits, len: self.len })
    }

    /// Rows not set.
    pub fn not(&self) -> Result<Mask> {
        let mut bits = room(self.bits.len())?;
        bits.extend(self.bits.iter().map(|b| !b));
        let mut m = Mask { bits, len: self.len };
        m.clear_tail();
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmap_layout_is_least_significant_bit_first() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let bits = [0b1010_0101u8, 0b0000_0001];
        let c = Column::new(&values, Some(&bits)).unwrap();
        let present: Vec<bool> = (0..9).map(|i| c.is_valid(i)).collect();
        assert_eq!(present, [true, false, true, false, false, true, false, true, true]);
        assert_eq!(c.get(1), None);
        assert_eq!(c.get(8), Some(9.0));
        assert!(Column::new(&values, Some(&bits[..1])).is_err());
    }

    #[test]
    fn mask_logic_keeps_the_tail_clear() {
        let a = Mask::from_bools(&[true, false, true, true, false, false, false, false, true, false]);
        let b = Mask::from_bools(&[true, true, false, true, false, false, false, false, false, true]);
        assert_eq!(
            a.and(&b).unwrap().to_bools(),
            [true, false, false, true, false, false, false, false, false, false]
        );
        assert_eq!(a.or(&b).unwrap().count(), 6);
        let n = a.not().unwrap();
        assert_eq!(n.count(), 6);
        assert_eq!(n.as_bytes()[1] & !0b11, 0);
        assert_eq!(Mask::all(10).count(), 10);
        assert!(a.and(&Mask::all(3)).is_err());
        assert_eq!(Mask::from_bitmap(&[0xff, 0xff], 9).unwrap().count(), 9);
    }
}
