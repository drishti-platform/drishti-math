/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! The one error of the kernels: a refusal in words, worded as the Java reference words it where the function has a twin.

use std::fmt;

/// A refused input, with the reason in words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelError {
    message: String,
    out_of_memory: bool,
    over_cap: bool,
}

impl KernelError {
    /// A refusal with the given reason.
    pub fn new(message: impl Into<String>) -> Self {
        KernelError {
            message: message.into(),
            out_of_memory: false,
            over_cap: false,
        }
    }

    /// A refusal because memory could not be had (the ABI answers it with status 2, not 4).
    pub fn out_of_memory(message: impl Into<String>) -> Self {
        KernelError {
            message: message.into(),
            out_of_memory: true,
            over_cap: false,
        }
    }

    /// A refusal because the answer would pass a stated cap; the words name the cap and the figure (the analytics layer's `AN-413`).
    pub fn over_cap(message: impl Into<String>) -> Self {
        KernelError {
            message: message.into(),
            out_of_memory: false,
            over_cap: true,
        }
    }

    /// Whether the refusal is for an answer above a stated cap.
    pub fn is_over_cap(&self) -> bool {
        self.over_cap
    }

    /// Whether the refusal is for want of memory.
    pub fn is_out_of_memory(&self) -> bool {
        self.out_of_memory
    }

    /// The reason in words.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for KernelError {}

/// The result of a kernel.
pub type Result<T> = std::result::Result<T, KernelError>;

/// Shorthand for a refusal.
pub(crate) fn refuse<T>(message: impl Into<String>) -> Result<T> {
    Err(KernelError::new(message))
}

/// A vector of `len` copies of `fill`, or a refusal in words when the memory cannot be had (never an abort).
pub(crate) fn alloc<T: Clone>(len: usize, fill: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    if v.try_reserve_exact(len).is_err() {
        return Err(KernelError::out_of_memory(format!("not enough memory for {len} values")));
    }
    v.resize(len, fill);
    Ok(v)
}

/// An empty vector with room for `len` values, or a refusal in words when the memory cannot be had.
pub(crate) fn room<T>(len: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    if v.try_reserve_exact(len).is_err() {
        return Err(KernelError::out_of_memory(format!("not enough memory for {len} values")));
    }
    Ok(v)
}
