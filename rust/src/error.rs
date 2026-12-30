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
}

impl KernelError {
    /// A refusal with the given reason.
    pub fn new(message: impl Into<String>) -> Self {
        KernelError { message: message.into() }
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
