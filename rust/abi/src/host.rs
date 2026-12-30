/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! The host side of ABI 1 on the native target, for tests: a memory of its own with a bump arena, request blocks written from owned
//! values, response blocks read back. It runs the same block code the file runs, so every function can be tested through its blocks
//! by `cargo test` without a WebAssembly engine.

use super::{dispatch, Arena, Function, Memory, Type, HEADER, ITEM, MAGIC};

/// An owned item, written into a request or read from a response.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// `f64[]` with an optional validity bitmap
    F64(Vec<f64>, Option<Vec<u8>>),
    /// `i64[]`
    I64(Vec<i64>, Option<Vec<u8>>),
    /// `i32[]`
    I32(Vec<i32>, Option<Vec<u8>>),
    /// `u32[]`
    U32(Vec<u32>, Option<Vec<u8>>),
    /// `bool[]`
    Bool(Vec<u8>, Option<Vec<u8>>),
    /// `f64[][]`: values, rows, width
    Matrix(Vec<f64>, usize, usize),
    /// `number`
    Number(f64),
    /// `integer`
    Integer(i64),
    /// `boolean`
    Boolean(bool),
}

/// A response read back.
#[derive(Debug, Clone, PartialEq)]
pub struct Response {
    /// The status.
    pub status: u32,
    /// The message (empty when none).
    pub message: String,
    /// The items.
    pub items: Vec<Value>,
}

/// A memory of `size` bytes with a bump arena (address 0 is never handed out; nothing is freed).
pub struct Bump {
    _buf: Vec<u64>,
    mem: Memory,
    next: usize,
}

impl Bump {
    /// A memory of `size` bytes (rounded up to 8).
    pub fn new(size: usize) -> Bump {
        let mut buf = vec![0u64; size.div_ceil(8)];
        // SAFETY: the buffer lives as long as the Bump and is only reached through `mem` from here on.
        let mem = unsafe { Memory::new(buf.as_mut_ptr() as usize, buf.len() * 8) };
        Bump { _buf: buf, mem, next: 8 }
    }

    /// The memory size in bytes.
    pub fn size(&self) -> usize {
        self.mem.size()
    }

    /// The memory view.
    pub fn memory(&self) -> Memory {
        self.mem
    }

    fn put(&mut self, bytes: &[u8]) -> usize {
        if bytes.is_empty() {
            return 0;
        }
        let at = self.alloc(bytes.len(), 8).expect("the test memory is large enough");
        self.mem.write(at, bytes);
        at
    }

    /// Overwrites four bytes (to make malformed requests).
    pub fn poke_u32(&mut self, at: usize, v: u32) {
        self.mem.write(at, &v.to_le_bytes());
    }

    /// Writes a request block for the values; returns its address and length.
    pub fn request(&mut self, values: &[Value]) -> (usize, usize) {
        let mut descs = Vec::new();
        for v in values {
            let mut d = [0u8; ITEM];
            let (kind, data, validity, length, width, scalar): (Type, Vec<u8>, Option<&Vec<u8>>, usize, usize, u64) = match v {
                Value::F64(x, b) => (
                    Type::F64,
                    x.iter().flat_map(|e| e.to_bits().to_le_bytes()).collect(),
                    b.as_ref(),
                    x.len(),
                    0,
                    0,
                ),
                Value::I64(x, b) => (
                    Type::I64,
                    x.iter().flat_map(|e| e.to_le_bytes()).collect(),
                    b.as_ref(),
                    x.len(),
                    0,
                    0,
                ),
                Value::I32(x, b) => (
                    Type::I32,
                    x.iter().flat_map(|e| e.to_le_bytes()).collect(),
                    b.as_ref(),
                    x.len(),
                    0,
                    0,
                ),
                Value::U32(x, b) => (
                    Type::U32,
                    x.iter().flat_map(|e| e.to_le_bytes()).collect(),
                    b.as_ref(),
                    x.len(),
                    0,
                    0,
                ),
                Value::Bool(x, b) => (Type::Bool, x.clone(), b.as_ref(), x.len(), 0, 0),
                Value::Matrix(x, r, w) => (
                    Type::Matrix,
                    x.iter().flat_map(|e| e.to_bits().to_le_bytes()).collect(),
                    None,
                    *r,
                    *w,
                    0,
                ),
                Value::Number(x) => (Type::Number, vec![], None, 0, 0, x.to_bits()),
                Value::Integer(x) => (Type::Integer, vec![], None, 0, 0, *x as u64),
                Value::Boolean(x) => (Type::Boolean, vec![], None, 0, 0, *x as u64),
            };
            let values_off = self.put(&data);
            let validity_off = validity.map(|b| self.put(b)).unwrap_or(0);
            d[0] = kind as u8;
            d[1] = validity.is_some() as u8;
            d[4..8].copy_from_slice(&(length as u32).to_le_bytes());
            d[8..12].copy_from_slice(&(width as u32).to_le_bytes());
            d[12..16].copy_from_slice(&(values_off as u32).to_le_bytes());
            d[16..20].copy_from_slice(&(validity_off as u32).to_le_bytes());
            d[24..32].copy_from_slice(&scalar.to_le_bytes());
            descs.push(d);
        }
        let len = HEADER + ITEM * descs.len();
        let mut block = vec![0u8; len];
        block[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        block[8..12].copy_from_slice(&(len as u32).to_le_bytes());
        block[12..16].copy_from_slice(&(descs.len() as u32).to_le_bytes());
        for (i, d) in descs.iter().enumerate() {
            block[HEADER + i * ITEM..HEADER + (i + 1) * ITEM].copy_from_slice(d);
        }
        (self.put(&block), len)
    }

    /// Calls function `f` of the table on the request; returns the response address (0 = no memory).
    pub fn call(&mut self, table: &[Function], f: u32, req: usize, req_len: usize) -> usize {
        let mem = self.mem;
        dispatch(table, f, req, req_len, &move || mem, self)
    }

    /// Calls as the file is called (three `i32`, see [`crate::call_i32`]) and reads the response.
    pub fn call_raw(&mut self, table: &[Function], f: i32, req: i32, req_len: i32) -> Response {
        let mem = self.mem;
        let at = crate::call_i32(table, f, req, req_len, &move || mem, self);
        self.response(at)
    }

    /// Calls and reads the response.
    pub fn call_read(&mut self, table: &[Function], f: u32, req: usize, req_len: usize) -> Response {
        let at = self.call(table, f, req, req_len);
        self.response(at)
    }

    /// Reads the response block at `at`.
    pub fn response(&self, at: usize) -> Response {
        assert_ne!(at, 0, "no response block (no memory)");
        let m = &self.mem;
        assert_eq!(m.u32_at(at), MAGIC);
        let status = m.u32_at(at + 4);
        let n = m.u32_at(at + 12) as usize;
        let (moff, mlen) = (m.u32_at(at + 16) as usize, m.u32_at(at + 20) as usize);
        let message = String::from_utf8(m.slice::<u8>(moff, mlen).to_vec()).expect("ASCII message");
        let mut items = Vec::new();
        for i in 0..n {
            let d = at + HEADER + i * ITEM;
            let [code, _] = m.read::<2>(d);
            let length = m.u32_at(d + 4) as usize;
            let width = m.u32_at(d + 8) as usize;
            let off = m.u32_at(d + 12) as usize;
            let scalar = m.u64_at(d + 24);
            let kind = Type::from_code(code).expect("a known type");
            items.push(match kind {
                Type::F64 => Value::F64(m.slice::<f64>(off, length).to_vec(), None),
                Type::I64 => Value::I64(m.slice::<i64>(off, length).to_vec(), None),
                Type::I32 => Value::I32(m.slice::<i32>(off, length).to_vec(), None),
                Type::U32 => Value::U32(m.slice::<u32>(off, length).to_vec(), None),
                Type::Bool => Value::Bool(m.slice::<u8>(off, length).to_vec(), None),
                Type::Matrix => Value::Matrix(m.slice::<f64>(off, length * width).to_vec(), length, width),
                Type::Number => Value::Number(f64::from_bits(scalar)),
                Type::Integer => Value::Integer(scalar as i64),
                Type::Boolean => Value::Boolean(scalar != 0),
            });
        }
        Response { status, message, items }
    }
}

impl Arena for Bump {
    fn alloc(&mut self, len: usize, align: usize) -> Option<usize> {
        let at = self.next.div_ceil(align.max(1)) * align.max(1);
        let end = at.checked_add(len.max(1))?;
        if end > self.mem.size() {
            return None;
        }
        self.next = end;
        Some(at)
    }
}
