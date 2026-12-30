/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! ABI 1 of Drishti browser kernels (FD-1 section 3).
//!
//! A file exports exactly `memory`, `dr_alloc(len, align) -> ptr`, `dr_free(ptr, len, align)` and `dr_call(fn, req, req_len) -> ptr`,
//! and carries a custom section `drishti.abi` (UTF-8 JSON) that names its functions with their inputs and outputs. Requests and
//! responses are blocks in the linear memory (little-endian; every offset is an address, a multiple of 8):
//!
//! | Offset | Field |
//! |---|---|
//! | 0 | `magic` u32 = `0x31425244` ("DRB1") · 4 `status` u32 · 8 `total_len` u32 · 12 `n_items` u32 · 16 `message_off` u32 · 20 `message_len` u32 · 24 reserved u64 |
//! | 32 + 32·i | `type` u8 · `has_validity` u8 · pad u16 · `length` u32 · `width` u32 · `values_off` u32 · `validity_off` u32 · pad u32 · `scalar` 8 bytes |
//!
//! Status: 0 answered, 1 request not understood, 2 out of memory, 3 no such function, 4 a value outside the function's domain (with a
//! message of at most 200 ASCII bytes). Every offset and length of a request is checked against the memory before anything is read;
//! a function never writes into its inputs. Every NaN in a response is the canonical one.
//!
//! The block logic works on a [`Memory`] (a base address and a size) and an [`Arena`] (where the response goes), so it runs and is
//! tested on the native target exactly as inside the file; only [`wasm`] (built for `wasm32` alone) touches the real linear memory.

pub mod host;

/// The block magic, "DRB1" little-endian.
pub const MAGIC: u32 = 0x3142_5244;
/// The ABI version written into the `drishti.abi` section.
pub const ABI_VERSION: u32 = 1;
/// Bytes of the block header.
pub const HEADER: usize = 32;
/// Bytes of one item descriptor.
pub const ITEM: usize = 32;
/// The most items a block may hold.
pub const MAX_ITEMS: usize = 64;
/// The longest message, in bytes.
pub const MAX_MESSAGE: usize = 200;

/// Answered.
pub const STATUS_OK: u32 = 0;
/// The request is not understood (bad magic, offsets outside the memory, items of the wrong number or type).
pub const STATUS_NOT_UNDERSTOOD: u32 = 1;
/// Memory could not be had.
pub const STATUS_OUT_OF_MEMORY: u32 = 2;
/// No function has that number.
pub const STATUS_NO_SUCH_FUNCTION: u32 = 3;
/// A value outside the function's domain.
pub const STATUS_DOMAIN: u32 = 4;

/// The type of an item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Type {
    /// `f64[]`
    F64 = 1,
    /// `i64[]`
    I64 = 2,
    /// `i32[]`
    I32 = 3,
    /// `u32[]` (dictionary codes; the file never sees text)
    U32 = 4,
    /// `bool[]`, one byte each
    Bool = 5,
    /// `f64[][]`, row-major, `length` rows of `width` values
    Matrix = 6,
    /// `number` (f64)
    Number = 16,
    /// `integer` (i64)
    Integer = 17,
    /// `boolean`
    Boolean = 18,
}

impl Type {
    /// The type of a code, if it is one.
    pub fn from_code(code: u8) -> Option<Type> {
        Some(match code {
            1 => Type::F64,
            2 => Type::I64,
            3 => Type::I32,
            4 => Type::U32,
            5 => Type::Bool,
            6 => Type::Matrix,
            16 => Type::Number,
            17 => Type::Integer,
            18 => Type::Boolean,
            _ => return None,
        })
    }

    /// The name used in the `drishti.abi` section.
    pub fn name(self) -> &'static str {
        match self {
            Type::F64 => "f64[]",
            Type::I64 => "i64[]",
            Type::I32 => "i32[]",
            Type::U32 => "u32[]",
            Type::Bool => "bool[]",
            Type::Matrix => "f64[][]",
            Type::Number => "number",
            Type::Integer => "integer",
            Type::Boolean => "boolean",
        }
    }

    /// Whether the type is a scalar (its value sits in the descriptor).
    pub fn is_scalar(self) -> bool {
        matches!(self, Type::Number | Type::Integer | Type::Boolean)
    }

    /// Bytes per element of an array type.
    pub fn element_bytes(self) -> usize {
        match self {
            Type::F64 | Type::I64 | Type::Matrix => 8,
            Type::I32 | Type::U32 => 4,
            Type::Bool => 1,
            _ => 0,
        }
    }
}

/// The canonical NaN, `0x7ff8000000000000`.
pub const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

#[inline]
fn canonical(x: f64) -> f64 {
    if x.is_nan() {
        f64::from_bits(CANONICAL_NAN_BITS)
    } else {
        x
    }
}

/// A view of a linear memory: addresses `0..size` map to `base..base + size`. Address 0 is never a valid place for data.
#[derive(Debug, Clone, Copy)]
pub struct Memory {
    base: usize,
    size: usize,
}

/// A request that points outside the memory or is malformed; answered with status 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fault(pub String);

impl Memory {
    /// A view over `size` bytes at `base`.
    ///
    /// # Safety
    /// The bytes `base..base + size` must be readable and writable for as long as the view and anything read through it is used,
    /// and nothing else may write them meanwhile. Inside the file `base` is 0 and `size` is the current memory size.
    pub unsafe fn new(base: usize, size: usize) -> Memory {
        Memory { base, size }
    }

    /// The size in bytes.
    pub fn size(&self) -> usize {
        self.size
    }

    fn check(&self, off: usize, len: usize, what: &str) -> Result<(), Fault> {
        if len == 0 {
            return Ok(());
        }
        if off == 0 || !off.is_multiple_of(8) {
            return Err(Fault(format!("the {what} offset {off} is not a non-zero multiple of 8")));
        }
        match off.checked_add(len) {
            Some(end) if end <= self.size && len <= isize::MAX as usize => Ok(()),
            _ => Err(Fault(format!(
                "the {what} ({len} bytes at {off}) lies outside the memory of {} bytes",
                self.size
            ))),
        }
    }

    fn ptr(&self, off: usize) -> *mut u8 {
        (self.base + off) as *mut u8
    }

    fn read<const N: usize>(&self, off: usize) -> [u8; N] {
        debug_assert!(off + N <= self.size);
        // SAFETY: every caller has checked off..off + N against the memory size (see `check`).
        unsafe { core::ptr::read_unaligned(self.ptr(off) as *const [u8; N]) }
    }

    fn u32_at(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.read::<4>(off))
    }

    fn u64_at(&self, off: usize) -> u64 {
        u64::from_le_bytes(self.read::<8>(off))
    }

    /// Typed view of `count` elements at `off`; the range has been checked and `off` is a multiple of 8.
    fn slice<T>(&self, off: usize, count: usize) -> &[T] {
        if count == 0 {
            return &[];
        }
        // SAFETY: checked against the memory size and aligned to 8 (>= align_of::<T>() for every element type used) by `check`;
        // the memory outlives the view by the contract of `Memory::new`; inputs are never written while they are borrowed.
        unsafe { core::slice::from_raw_parts(self.ptr(off) as *const T, count) }
    }

    fn write(&self, off: usize, bytes: &[u8]) {
        debug_assert!(off + bytes.len() <= self.size);
        // SAFETY: the response block was allocated by the arena inside the memory and sized for every write made into it.
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr(off), bytes.len()) }
    }
}

/// One input item of a request, borrowed from the memory.
#[derive(Debug, Clone, Copy)]
pub enum Item<'m> {
    /// `f64[]` with an optional Arrow validity bitmap.
    F64 { values: &'m [f64], validity: Option<&'m [u8]> },
    /// `i64[]`
    I64 { values: &'m [i64], validity: Option<&'m [u8]> },
    /// `i32[]`
    I32 { values: &'m [i32], validity: Option<&'m [u8]> },
    /// `u32[]`
    U32 { values: &'m [u32], validity: Option<&'m [u8]> },
    /// `bool[]`, one byte each (non-zero = true)
    Bool { values: &'m [u8], validity: Option<&'m [u8]> },
    /// `f64[][]`, row-major
    Matrix { values: &'m [f64], rows: usize, width: usize },
    /// `number`
    Number(f64),
    /// `integer`
    Integer(i64),
    /// `boolean`
    Boolean(bool),
}

impl Item<'_> {
    /// The type of the item.
    pub fn kind(&self) -> Type {
        match self {
            Item::F64 { .. } => Type::F64,
            Item::I64 { .. } => Type::I64,
            Item::I32 { .. } => Type::I32,
            Item::U32 { .. } => Type::U32,
            Item::Bool { .. } => Type::Bool,
            Item::Matrix { .. } => Type::Matrix,
            Item::Number(_) => Type::Number,
            Item::Integer(_) => Type::Integer,
            Item::Boolean(_) => Type::Boolean,
        }
    }
}

/// One output item of a response, owned until it is written.
#[derive(Debug, Clone, PartialEq)]
pub enum Out {
    /// `f64[]`
    F64(Vec<f64>),
    /// `i64[]`
    I64(Vec<i64>),
    /// `u32[]`
    U32(Vec<u32>),
    /// `bool[]`, one byte each (0 or 1)
    Bool(Vec<u8>),
    /// `f64[][]`, row-major, with its row width
    Matrix(Vec<f64>, usize),
    /// `number`
    Number(f64),
    /// `integer`
    Integer(i64),
    /// `boolean`
    Boolean(bool),
}

impl Out {
    /// The type of the item.
    pub fn kind(&self) -> Type {
        match self {
            Out::F64(_) => Type::F64,
            Out::I64(_) => Type::I64,
            Out::U32(_) => Type::U32,
            Out::Bool(_) => Type::Bool,
            Out::Matrix(..) => Type::Matrix,
            Out::Number(_) => Type::Number,
            Out::Integer(_) => Type::Integer,
            Out::Boolean(_) => Type::Boolean,
        }
    }

    fn data_len(&self) -> usize {
        match self {
            Out::F64(v) | Out::Matrix(v, _) => v.len() * 8,
            Out::I64(v) => v.len() * 8,
            Out::U32(v) => v.len() * 4,
            Out::Bool(v) => v.len(),
            _ => 0,
        }
    }
}

/// A refusal of a function: its status (2 or 4) and words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    /// [`STATUS_OUT_OF_MEMORY`] or [`STATUS_DOMAIN`].
    pub status: u32,
    /// The words (cut to 200 ASCII bytes when written).
    pub message: String,
}

/// A function of the table: its name, inputs, outputs and body.
pub struct Function {
    /// `[a-z][a-z0-9_]{0,47}`
    pub name: &'static str,
    /// The inputs, in order.
    pub ins: &'static [(&'static str, Type)],
    /// The outputs, in order.
    pub outs: &'static [(&'static str, Type)],
    /// The body: inputs already checked against `ins`; the outputs must match `outs`.
    pub run: fn(&[Item<'_>]) -> Result<Vec<Out>, Refusal>,
}

/// Where response blocks go: returns the address of `len` bytes aligned to `align`, or `None`.
pub trait Arena {
    /// Allocates `len` bytes aligned to `align` in the memory and returns their address (never 0).
    fn alloc(&mut self, len: usize, align: usize) -> Option<usize>;
}

/// `dr_call` as the file receives it (three `i32`): a negative request length is status 1 in words; a negative function number is
/// status 3; else [`dispatch`].
pub fn call_i32(table: &[Function], f: i32, req: i32, req_len: i32, mem_now: &dyn Fn() -> Memory, arena: &mut dyn Arena) -> usize {
    if req_len < 0 {
        return write_response(mem_now, arena, STATUS_NOT_UNDERSTOOD, &[], "the request length is negative");
    }
    let f = u32::try_from(f).unwrap_or(u32::MAX);
    dispatch(table, f, req as u32 as usize, req_len as usize, mem_now, arena)
}

/// Reads and checks a request block against the function's inputs.
pub fn read_request<'m>(mem: &'m Memory, req: usize, req_len: usize, f: &Function) -> Result<Vec<Item<'m>>, Fault> {
    mem.check(req, req_len.max(HEADER), "request")?;
    if req_len < HEADER {
        return Err(Fault(format!(
            "the request has {req_len} bytes, fewer than the {HEADER} of a header"
        )));
    }
    if mem.u32_at(req) != MAGIC {
        return Err(Fault("the request does not start with the block magic DRB1".into()));
    }
    let total = mem.u32_at(req + 8) as usize;
    if total != req_len {
        return Err(Fault(format!("the request says {total} bytes, the call passed {req_len}")));
    }
    let n = mem.u32_at(req + 12) as usize;
    if mem.u32_at(req + 4) != 0 || mem.u32_at(req + 16) != 0 || mem.u32_at(req + 20) != 0 || mem.u64_at(req + 24) != 0 {
        return Err(Fault(
            "the request header must have status, message offset, message length and the reserved field all 0".into(),
        ));
    }
    if n > MAX_ITEMS || HEADER + n * ITEM > req_len {
        return Err(Fault(format!("the request names {n} items, which do not fit its {req_len} bytes")));
    }
    if n != f.ins.len() {
        return Err(Fault(format!("the request has {n} items, {} takes {}", f.name, f.ins.len())));
    }
    let mut items = Vec::with_capacity(n);
    for (i, &(name, want)) in f.ins.iter().enumerate() {
        let d = req + HEADER + i * ITEM;
        let [code, has_validity] = mem.read::<2>(d);
        let Some(kind) = Type::from_code(code) else {
            return Err(Fault(format!("item {i} has the unknown type code {code}")));
        };
        if kind != want {
            return Err(Fault(format!(
                "item {i} ({name}) of {} is {}, the function takes {}",
                f.name,
                kind.name(),
                want.name()
            )));
        }
        let length = mem.u32_at(d + 4) as usize;
        let width = mem.u32_at(d + 8) as usize;
        let values_off = mem.u32_at(d + 12) as usize;
        let validity_off = mem.u32_at(d + 16) as usize;
        let scalar = mem.u64_at(d + 24);
        let [_, _, pad0, pad1] = mem.read::<4>(d);
        if pad0 != 0 || pad1 != 0 || mem.u32_at(d + 20) != 0 {
            return Err(Fault(format!("item {i} ({name}): the padding of its descriptor must be 0")));
        }
        if has_validity > 1 {
            return Err(Fault(format!("item {i} ({name}): has_validity must be 0 or 1, not {has_validity}")));
        }
        let scalar_kind = matches!(kind, Type::Number | Type::Integer | Type::Boolean);
        if scalar_kind && (has_validity != 0 || length != 0 || width != 0 || values_off != 0 || validity_off != 0) {
            return Err(Fault(format!(
                "item {i} ({name}) is a scalar: validity, length, width and offsets must be 0"
            )));
        }
        if !scalar_kind && scalar != 0 {
            return Err(Fault(format!("item {i} ({name}) is an array: its scalar field must be 0")));
        }
        if kind == Type::Matrix && (has_validity != 0 || validity_off != 0) {
            return Err(Fault(format!("item {i} ({name}): a matrix has no validity bitmap")));
        }
        if kind != Type::Matrix && !scalar_kind && width != 0 {
            return Err(Fault(format!("item {i} ({name}): width is for a matrix only and must be 0")));
        }
        if !scalar_kind && has_validity == 0 && validity_off != 0 {
            return Err(Fault(format!("item {i} ({name}): a validity offset without has_validity")));
        }
        let item = match kind {
            Type::Number => Item::Number(f64::from_bits(scalar)),
            Type::Integer => Item::Integer(scalar as i64),
            Type::Boolean => Item::Boolean(scalar != 0),
            _ => {
                let count = if kind == Type::Matrix {
                    length
                        .checked_mul(width)
                        .ok_or_else(|| Fault(format!("item {i} ({name}): rows times width overflows")))?
                } else {
                    length
                };
                let bytes = count
                    .checked_mul(kind.element_bytes())
                    .ok_or_else(|| Fault(format!("item {i} ({name}): {count} values overflow the memory")))?;
                mem.check(values_off, bytes, name)?;
                let validity = if has_validity != 0 {
                    let vb = length.div_ceil(8);
                    mem.check(validity_off, vb, name)?;
                    Some(mem.slice::<u8>(validity_off, vb))
                } else {
                    None
                };
                match kind {
                    Type::F64 => Item::F64 {
                        values: mem.slice(values_off, count),
                        validity,
                    },
                    Type::I64 => Item::I64 {
                        values: mem.slice(values_off, count),
                        validity,
                    },
                    Type::I32 => Item::I32 {
                        values: mem.slice(values_off, count),
                        validity,
                    },
                    Type::U32 => Item::U32 {
                        values: mem.slice(values_off, count),
                        validity,
                    },
                    Type::Bool => Item::Bool {
                        values: mem.slice(values_off, count),
                        validity,
                    },
                    _ => Item::Matrix {
                        values: mem.slice(values_off, count),
                        rows: length,
                        width,
                    },
                }
            }
        };
        items.push(item);
    }
    Ok(items)
}

fn clean_message(m: &str) -> Vec<u8> {
    let mut b: Vec<u8> = m
        .chars()
        .map(|c| if c.is_ascii() && !c.is_ascii_control() { c as u8 } else { b'?' })
        .collect();
    b.truncate(MAX_MESSAGE);
    b
}

/// Writes a response block (status, items, message) through the arena; returns its address, or 0 when memory cannot be had.
pub fn write_response(mem_now: &dyn Fn() -> Memory, arena: &mut dyn Arena, status: u32, outs: &[Out], message: &str) -> usize {
    let msg = clean_message(message);
    let add = |a: usize, b: usize| a.checked_add(b.checked_add(7)? & !7);
    let Some(mut size) = outs.len().checked_mul(ITEM).and_then(|x| x.checked_add(HEADER)) else {
        return 0;
    };
    let mut offsets = Vec::with_capacity(outs.len());
    for o in outs {
        offsets.push(size);
        let Some(next) = add(size, o.data_len()) else { return 0 };
        size = next;
    }
    let msg_at = size;
    let Some(total) = add(size, msg.len()) else { return 0 };
    let size = total;
    if size > u32::MAX as usize {
        return 0;
    }
    let Some(at) = arena.alloc(size, 8) else { return 0 };
    let mem = mem_now();
    if at == 0 || !at.is_multiple_of(8) || at.checked_add(size).is_none_or(|e| e > mem.size()) {
        return 0;
    }
    let mut head = [0u8; HEADER];
    head[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    head[4..8].copy_from_slice(&status.to_le_bytes());
    head[8..12].copy_from_slice(&(size as u32).to_le_bytes());
    head[12..16].copy_from_slice(&(outs.len() as u32).to_le_bytes());
    let (moff, mlen) = if msg.is_empty() { (0, 0) } else { (at + msg_at, msg.len()) };
    head[16..20].copy_from_slice(&(moff as u32).to_le_bytes());
    head[20..24].copy_from_slice(&(mlen as u32).to_le_bytes());
    mem.write(at, &head);
    for (i, o) in outs.iter().enumerate() {
        let mut d = [0u8; ITEM];
        d[0] = o.kind() as u8;
        let data_at = at + offsets[i];
        let (length, width) = match o {
            Out::F64(v) | Out::Matrix(v, 0) => (v.len(), 0),
            Out::Matrix(v, w) => (v.len() / w, *w),
            Out::I64(v) => (v.len(), 0),
            Out::U32(v) => (v.len(), 0),
            Out::Bool(v) => (v.len(), 0),
            _ => (0, 0),
        };
        d[4..8].copy_from_slice(&(length as u32).to_le_bytes());
        d[8..12].copy_from_slice(&(width as u32).to_le_bytes());
        if o.data_len() > 0 {
            d[12..16].copy_from_slice(&(data_at as u32).to_le_bytes());
        }
        let scalar: u64 = match o {
            Out::Number(x) => canonical(*x).to_bits(),
            Out::Integer(x) => *x as u64,
            Out::Boolean(b) => *b as u64,
            _ => 0,
        };
        d[24..32].copy_from_slice(&scalar.to_le_bytes());
        mem.write(at + HEADER + i * ITEM, &d);
        match o {
            Out::F64(v) | Out::Matrix(v, _) => {
                for (k, x) in v.iter().enumerate() {
                    mem.write(data_at + 8 * k, &canonical(*x).to_bits().to_le_bytes());
                }
            }
            Out::I64(v) => {
                for (k, x) in v.iter().enumerate() {
                    mem.write(data_at + 8 * k, &x.to_le_bytes());
                }
            }
            Out::U32(v) => {
                for (k, x) in v.iter().enumerate() {
                    mem.write(data_at + 4 * k, &x.to_le_bytes());
                }
            }
            Out::Bool(v) => mem.write(data_at, v),
            _ => {}
        }
    }
    if !msg.is_empty() {
        mem.write(at + msg_at, &msg);
    }
    at
}

/// Answers one call: checks the function number and the request, runs the function, writes the response. Returns the response
/// address, or 0 when no memory could be had for it.
pub fn dispatch(table: &[Function], f: u32, req: usize, req_len: usize, mem_now: &dyn Fn() -> Memory, arena: &mut dyn Arena) -> usize {
    let Some(func) = table.get(f as usize) else {
        return write_response(mem_now, arena, STATUS_NO_SUCH_FUNCTION, &[], &format!("there is no function {f}"));
    };
    let mem = mem_now();
    let result = match read_request(&mem, req, req_len, func) {
        Err(Fault(m)) => Err(Refusal {
            status: STATUS_NOT_UNDERSTOOD,
            message: m,
        }),
        Ok(items) => (func.run)(&items),
    };
    match result {
        Ok(outs) => {
            let shape_ok = outs.len() == func.outs.len() && outs.iter().zip(func.outs).all(|(o, (_, t))| o.kind() == *t);
            if !shape_ok {
                // a defect of the table, never of the request: answered in words rather than with a malformed block
                return write_response(
                    mem_now,
                    arena,
                    STATUS_NOT_UNDERSTOOD,
                    &[],
                    &format!("{} answered outside its declared shape", func.name),
                );
            }
            write_response(mem_now, arena, STATUS_OK, &outs, "")
        }
        Err(r) => write_response(mem_now, arena, r.status, &[], &r.message),
    }
}

/// The JSON of the `drishti.abi` section for a table.
pub fn abi_json(crate_name: &str, version: &str, table: &[Function]) -> String {
    fn list(v: &[(&str, Type)]) -> String {
        let parts: Vec<String> = v
            .iter()
            .map(|(n, t)| format!("{{\"name\":\"{n}\",\"type\":\"{}\"}}", t.name()))
            .collect();
        format!("[{}]", parts.join(","))
    }
    let fns: Vec<String> = table
        .iter()
        .map(|f| format!("{{\"name\":\"{}\",\"in\":{},\"out\":{}}}", f.name, list(f.ins), list(f.outs)))
        .collect();
    format!(
        "{{\"abi\":{ABI_VERSION},\"crate\":\"{crate_name}\",\"version\":\"{version}\",\"functions\":[{}]}}",
        fns.join(",")
    )
}

/// The bytes of a string as an array (for the `drishti.abi` custom section, which needs a static array).
pub const fn bytes_of<const N: usize>(s: &str) -> [u8; N] {
    let b = s.as_bytes();
    let mut out = [0u8; N];
    let mut i = 0;
    while i < N {
        out[i] = b[i];
        i += 1;
    }
    out
}

/// The exports of a file: `dr_alloc`, `dr_free`, `dr_call` over the table, and the `drishti.abi` section holding `json` (which a
/// native test checks equals [`abi_json`] of the table). Expands to nothing outside `wasm32`.
#[macro_export]
macro_rules! dr_export {
    ($table:expr, $json:expr) => {
        #[cfg(target_arch = "wasm32")]
        const __DR_ABI_JSON: &str = $json;

        #[cfg(target_arch = "wasm32")]
        #[link_section = "drishti.abi"]
        #[used]
        static __DR_ABI: [u8; __DR_ABI_JSON.len()] = $crate::bytes_of::<{ __DR_ABI_JSON.len() }>(__DR_ABI_JSON);

        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        pub extern "C" fn dr_alloc(len: i32, align: i32) -> i32 {
            $crate::wasm::alloc(len, align)
        }

        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        pub extern "C" fn dr_free(ptr: i32, len: i32, align: i32) {
            $crate::wasm::free(ptr, len, align)
        }

        #[cfg(target_arch = "wasm32")]
        #[no_mangle]
        pub extern "C" fn dr_call(f: i32, req: i32, req_len: i32) -> i32 {
            $crate::wasm::call(&$table, f, req, req_len)
        }
    };
}

/// The glue to the real linear memory; built for `wasm32` only.
#[cfg(target_arch = "wasm32")]
pub mod wasm {
    use super::{Arena, Function, Memory};
    use std::alloc::Layout;

    fn layout(len: i32, align: i32) -> Option<Layout> {
        if len <= 0 || align <= 0 || align > 4096 {
            return None;
        }
        Layout::from_size_align(len as usize, align as usize).ok()
    }

    /// `dr_alloc`: `len` bytes aligned to `align` (a power of two up to 4096); 0 when there is no memory or the request is invalid.
    pub fn alloc(len: i32, align: i32) -> i32 {
        match layout(len, align) {
            // SAFETY: the layout has a non-zero size.
            Some(l) => unsafe { std::alloc::alloc(l) as usize as i32 },
            None => 0,
        }
    }

    /// `dr_free`: gives back what `dr_alloc` (or a response) handed out, with the same length and alignment.
    pub fn free(ptr: i32, len: i32, align: i32) {
        if ptr == 0 {
            return;
        }
        if let Some(l) = layout(len, align) {
            // SAFETY: the caller gives back a block of this layout that it got from this allocator (the ABI's ownership rule).
            unsafe { std::alloc::dealloc(ptr as usize as *mut u8, l) }
        }
    }

    struct Global;

    impl Arena for Global {
        fn alloc(&mut self, len: usize, align: usize) -> Option<usize> {
            let l = Layout::from_size_align(len.max(1), align).ok()?;
            // SAFETY: non-zero size.
            let p = unsafe { std::alloc::alloc(l) } as usize;
            if p == 0 {
                None
            } else {
                Some(p)
            }
        }
    }

    fn memory() -> Memory {
        // SAFETY: inside the file the linear memory starts at address 0 and spans memory_size pages; it only grows.
        unsafe { Memory::new(0, core::arch::wasm32::memory_size(0) * 65536) }
    }

    /// `dr_call`: answers the call and returns the response address (0 = no memory).
    pub fn call(table: &[Function], f: i32, req: i32, req_len: i32) -> i32 {
        super::call_i32(table, f, req, req_len, &memory, &mut Global) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::host::{Bump, Value};
    use super::*;

    fn echo(items: &[Item<'_>]) -> Result<Vec<Out>, Refusal> {
        let (Item::F64 { values, validity }, Item::Number(k)) = (items[0], items[1]) else {
            unreachable!()
        };
        if k < 0.0 {
            return Err(Refusal {
                status: STATUS_DOMAIN,
                message: "k must not be negative: é".into(),
            });
        }
        let n = validity
            .map(|b| (0..values.len()).filter(|&i| b[i >> 3] >> (i & 7) & 1 == 1).count())
            .unwrap_or(values.len());
        Ok(vec![
            Out::F64(values.iter().map(|v| v * k).collect()),
            Out::Integer(n as i64),
            Out::Number(f64::NAN),
        ])
    }

    static TABLE: [Function; 1] = [Function {
        name: "scale",
        ins: &[("x", Type::F64), ("k", Type::Number)],
        outs: &[("y", Type::F64), ("n", Type::Integer), ("z", Type::Number)],
        run: echo,
    }];

    #[test]
    fn a_call_round_trips_through_blocks() {
        let mut b = Bump::new(1 << 16);
        let (req, len) = b.request(&[Value::F64(vec![1.0, -2.0, f64::NAN], Some(vec![0b101])), Value::Number(2.0)]);
        let at = b.call(&TABLE, 0, req, len);
        let r = b.response(at);
        assert_eq!(r.status, STATUS_OK);
        assert_eq!(r.items[1], Value::Integer(2));
        let Value::F64(y, None) = &r.items[0] else {
            panic!("{:?}", r.items)
        };
        assert_eq!(y[..2], [2.0, -4.0]);
        assert_eq!(y[2].to_bits(), CANONICAL_NAN_BITS);
        let Value::Number(z) = r.items[2] else { panic!() };
        assert_eq!(z.to_bits(), CANONICAL_NAN_BITS);
    }

    #[test]
    fn refusals_and_malformed_requests() {
        let mut b = Bump::new(1 << 16);
        let (req, len) = b.request(&[Value::F64(vec![1.0], None), Value::Number(-1.0)]);
        let r = b.call_read(&TABLE, 0, req, len);
        assert_eq!((r.status, r.message.as_str()), (STATUS_DOMAIN, "k must not be negative: ?"));
        let r = b.call_read(&TABLE, 7, req, len);
        assert_eq!(r.status, STATUS_NO_SUCH_FUNCTION);
        let (req2, len2) = b.request(&[Value::Number(1.0), Value::Number(2.0)]);
        let r = b.call_read(&TABLE, 0, req2, len2);
        assert_eq!(r.status, STATUS_NOT_UNDERSTOOD);
        assert!(r.message.contains("is number, the function takes f64[]"), "{}", r.message);
        let r = b.call_read(&TABLE, 0, req, len - 8);
        assert_eq!(r.status, STATUS_NOT_UNDERSTOOD);
        // values running past the end of the memory
        b.poke_u32(req + HEADER + 12, (b.size() - 8) as u32);
        b.poke_u32(req + HEADER + 4, 2);
        let r = b.call_read(&TABLE, 0, req, len);
        assert_eq!(r.status, STATUS_NOT_UNDERSTOOD);
        assert!(r.message.contains("outside the memory"), "{}", r.message);
        let r = b.call_read(&TABLE, 0, 0, 32);
        assert_eq!(r.status, STATUS_NOT_UNDERSTOOD);
        // an oversize length alone (the offset left valid) is refused before any slice is made
        let mut b = Bump::new(1 << 16);
        let (req, len) = b.request(&[Value::F64(vec![1.0, 2.0], None), Value::Number(1.0)]);
        b.poke_u32(req + HEADER + 4, u32::MAX / 8);
        let r = b.call_read(&TABLE, 0, req, len);
        assert_eq!(r.status, STATUS_NOT_UNDERSTOOD);
        assert!(r.message.contains("outside the memory"), "{}", r.message);
        b.poke_u32(req + HEADER + 4, u32::MAX);
        let r = b.call_read(&TABLE, 0, req, len);
        assert_eq!(r.status, STATUS_NOT_UNDERSTOOD, "{}", r.message);
    }

    #[test]
    fn fields_that_abi_1_says_are_zero_are_refused() {
        let fresh = |b: &mut Bump| b.request(&[Value::F64(vec![1.0, 2.0], Some(vec![0b11])), Value::Number(1.0)]);
        let cases: [(usize, u32, &str); 9] = [
            (4, 1, "header must have status"),  // request status
            (16, 8, "header must have status"), // message offset
            (24, 1, "header must have status"), // reserved u64
            (HEADER, 0x0001_0001, "padding"),   // descriptor pad byte 2
            (HEADER + 20, 1, "padding"),        // descriptor pad u32
            (HEADER, 0x0000_0201, "has_validity must be 0 or 1"),
            (HEADER + 8, 3, "width is for a matrix only"),
            (HEADER + ITEM + 4, 1, "is a scalar"),      // a length on the number
            (HEADER + ITEM + 1, 0x0001, "is a scalar"), // has_validity on the number (byte 1 of the u32 at +0 shifted)
        ];
        for (off, value, words) in cases {
            let mut b = Bump::new(1 << 16);
            let (req, len) = fresh(&mut b);
            if off == HEADER + ITEM + 1 {
                b.poke_u32(req + HEADER + ITEM, 16 | (1 << 8));
            } else {
                b.poke_u32(req + off, value);
            }
            let r = b.call_read(&TABLE, 0, req, len);
            assert_eq!(r.status, STATUS_NOT_UNDERSTOOD, "offset {off}: {}", r.message);
            assert!(r.message.contains(words), "offset {off}: {}", r.message);
        }
        // a validity bitmap on a matrix is refused, not dropped
        static M: [Function; 1] = [Function {
            name: "m",
            ins: &[("m", Type::Matrix)],
            outs: &[],
            run: |_| Ok(vec![]),
        }];
        let mut b = Bump::new(1 << 16);
        let (req, len) = b.request(&[Value::Matrix(vec![1.0, 2.0], 1, 2)]);
        assert_eq!(b.call_read(&M, 0, req, len).status, STATUS_OK);
        b.poke_u32(req + HEADER, 6 | (1 << 8));
        b.poke_u32(req + HEADER + 16, 8);
        let r = b.call_read(&M, 0, req, len);
        assert!(
            r.status == STATUS_NOT_UNDERSTOOD && r.message.contains("a matrix has no validity bitmap"),
            "{}",
            r.message
        );
        // the door: a negative request length and a negative function number
        let mut b = Bump::new(1 << 16);
        let (req, _) = fresh(&mut b);
        let r = b.call_raw(&TABLE, 0, req as i32, -8);
        assert_eq!(
            (r.status, r.message.as_str()),
            (STATUS_NOT_UNDERSTOOD, "the request length is negative")
        );
        assert_eq!(b.call_raw(&TABLE, -1, req as i32, 64).status, STATUS_NO_SUCH_FUNCTION);
    }

    #[test]
    fn long_messages_are_cut() {
        assert_eq!(clean_message(&"x".repeat(300)).len(), MAX_MESSAGE);
    }

    #[test]
    fn section_json() {
        assert_eq!(
            abi_json("k", "0.1.0", &TABLE),
            r#"{"abi":1,"crate":"k","version":"0.1.0","functions":[{"name":"scale","in":[{"name":"x","type":"f64[]"},{"name":"k","type":"number"}],"out":[{"name":"y","type":"f64[]"},{"name":"n","type":"integer"},{"name":"z","type":"number"}]}]}"#
        );
        const S: &str = "abc";
        assert_eq!(bytes_of::<{ S.len() }>(S), *b"abc");
    }
}
