/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! The browser file of Drishti Math: the kernels of `drishti-math-kernel` behind ABI 1 (`drishti-wasm-abi`).
//!
//! The function table is append-only: a function keeps its number for the life of ABI 1. Conventions of the wrappers:
//! - a missing value (validity bit 0) is left out: sums skip it, quantiles, tails and histograms are taken over the present values,
//!   a mask row that is missing is false;
//! - an empty `weights` means no weights, an empty `mask` means every row;
//! - masks are `bool[]` (one byte per row, 0 or 1);
//! - a P&L matrix is `f64[][]` with one row per position and one column per scenario, read in place;
//! - a refusal of a kernel is status 4 with its words (status 2 when memory could not be had).

use drishti_math_kernel::column::{Column, Keys, Mask};
use drishti_math_kernel::filter::{self, Cmp};
use drishti_math_kernel::group::grouped_sum;
use drishti_math_kernel::histogram::histogram;
use drishti_math_kernel::positions::Positions;
use drishti_math_kernel::quantile::{quantiles, QuantileRule};
use drishti_math_kernel::sum::{sum_column, weighted_sum};
use drishti_math_kernel::tail::{age_weights, tail, weighted_tail};
use drishti_math_kernel::KernelError;
use drishti_wasm_abi::{dr_export, Function, Item, Out, Refusal, Type, STATUS_DOMAIN, STATUS_NOT_UNDERSTOOD, STATUS_OUT_OF_MEMORY};

type Answer = Result<Vec<Out>, Refusal>;

fn refusal(e: KernelError) -> Refusal {
    let status = if e.is_out_of_memory() {
        STATUS_OUT_OF_MEMORY
    } else {
        STATUS_DOMAIN
    };
    Refusal {
        status,
        message: e.message().to_string(),
    }
}

fn domain(message: String) -> Refusal {
    Refusal {
        status: STATUS_DOMAIN,
        message,
    }
}

fn shape() -> Refusal {
    // the dispatcher has already checked every item against the table, so this is never reached
    Refusal {
        status: STATUS_NOT_UNDERSTOOD,
        message: "an item is not of the declared type".into(),
    }
}

fn col<'a>(item: &Item<'a>) -> Result<Column<'a>, Refusal> {
    match *item {
        Item::F64 { values, validity } => Column::new(values, validity).map_err(refusal),
        _ => Err(shape()),
    }
}

fn keys<'a>(item: &Item<'a>) -> Result<Keys<'a>, Refusal> {
    match *item {
        Item::U32 { values, validity } => Keys::new(values, validity).map_err(refusal),
        _ => Err(shape()),
    }
}

fn number(item: &Item<'_>) -> Result<f64, Refusal> {
    match *item {
        Item::Number(x) => Ok(x),
        _ => Err(shape()),
    }
}

fn integer(item: &Item<'_>) -> Result<i64, Refusal> {
    match *item {
        Item::Integer(x) => Ok(x),
        _ => Err(shape()),
    }
}

/// The present values of a column: borrowed when nothing is missing, else copied.
fn present(c: Column<'_>) -> Result<std::borrow::Cow<'_, [f64]>, Refusal> {
    if c.validity().is_none() {
        return Ok(std::borrow::Cow::Borrowed(c.values()));
    }
    let m = filter::present(c).map_err(refusal)?;
    Ok(std::borrow::Cow::Owned(filter::select(c, &m).map_err(refusal)?))
}

/// A row mask from `bool[]`; empty = `None` (every row); a missing row is false.
fn mask(item: &Item<'_>, rows: usize) -> Result<Option<Mask>, Refusal> {
    let Item::Bool { values, validity } = *item else {
        return Err(shape());
    };
    if values.is_empty() {
        return Ok(None);
    }
    if values.len() != rows {
        return Err(domain(format!("the mask has {} rows, the column {rows}", values.len())));
    }
    let mut m = Mask::try_none(rows).map_err(refusal)?;
    for (i, &b) in values.iter().enumerate() {
        let valid = validity.is_none_or(|v| v[i >> 3] >> (i & 7) & 1 == 1);
        if b != 0 && valid {
            m.set(i, true);
        }
    }
    Ok(Some(m))
}

/// Room for `len` values, or status 2 in words (never a trap).
fn room<T>(len: usize) -> Result<Vec<T>, Refusal> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Refusal {
        status: STATUS_OUT_OF_MEMORY,
        message: format!("not enough memory for {len} values"),
    })?;
    Ok(v)
}

fn bools(m: &Mask) -> Result<Out, Refusal> {
    let mut v = room(m.len())?;
    v.extend((0..m.len()).map(|i| u8::from(m.get(i))));
    Ok(Out::Bool(v))
}

fn counts(c: &[u64]) -> Result<Out, Refusal> {
    let mut v = room(c.len())?;
    v.extend(c.iter().map(|&x| x as i64));
    Ok(Out::I64(v))
}

fn rule(r: i64) -> Result<QuantileRule, Refusal> {
    if (1..=9).contains(&r) {
        Ok(QuantileRule::ALL[(r - 1) as usize])
    } else {
        Err(domain(format!("the quantile rule must be 1 to 9: {r}")))
    }
}

fn size(x: i64, what: &str) -> Result<usize, Refusal> {
    if x < 0 {
        return Err(domain(format!("{what} must not be negative: {x}")));
    }
    usize::try_from(x).map_err(|_| domain(format!("{what} is too large: {x}")))
}

fn block<'a>(item: &Item<'a>) -> Result<Positions<'a>, Refusal> {
    let Item::Matrix { values, rows, width } = *item else {
        return Err(shape());
    };
    if width == 0 {
        return Err(domain("a P&L matrix needs at least one scenario (width 0)".into()));
    }
    Positions::from_block(values, rows, width).map_err(refusal)
}

fn f_sum(a: &[Item<'_>]) -> Answer {
    let (s, n) = sum_column(col(&a[0])?, None).map_err(refusal)?;
    Ok(vec![Out::Number(s), Out::Integer(n as i64)])
}

fn f_dot(a: &[Item<'_>]) -> Answer {
    let (x, y) = (col(&a[0])?, col(&a[1])?);
    if x.len() != y.len() {
        return Err(domain(format!("the vectors differ in length: {} and {}", x.len(), y.len())));
    }
    let (s, _) = weighted_sum(x, y, None).map_err(refusal)?;
    Ok(vec![Out::Number(s)])
}

fn f_weighted_sum(a: &[Item<'_>]) -> Answer {
    let v = col(&a[0])?;
    let m = mask(&a[2], v.len())?;
    let (s, n) = weighted_sum(v, col(&a[1])?, m.as_ref()).map_err(refusal)?;
    Ok(vec![Out::Number(s), Out::Integer(n as i64)])
}

fn f_quantiles(a: &[Item<'_>]) -> Answer {
    let x = present(col(&a[0])?)?;
    let p = present(col(&a[1])?)?;
    Ok(vec![Out::F64(quantiles(&x, &p, rule(integer(&a[2])?)?).map_err(refusal)?)])
}

fn f_tail(a: &[Item<'_>]) -> Answer {
    let x = present(col(&a[0])?)?;
    let t = tail(&x, number(&a[1])?).map_err(refusal)?;
    Ok(vec![
        Out::Number(t.kth),
        Out::Number(t.interp),
        Out::Number(t.mean_kth),
        Out::Number(t.mean_fractional),
    ])
}

fn f_weighted_tail(a: &[Item<'_>]) -> Answer {
    let (x, w) = (col(&a[0])?, col(&a[1])?);
    if x.len() != w.len() {
        return Err(domain(format!(
            "the values and the weights differ in length: {} and {}",
            x.len(),
            w.len()
        )));
    }
    let c = number(&a[2])?;
    let t = if x.validity().is_none() && w.validity().is_none() {
        weighted_tail(x.values(), w.values(), c)
    } else {
        let (mut xs, mut ws) = (room(x.len())?, room(x.len())?);
        for i in 0..x.len() {
            if let (Some(a), Some(b)) = (x.get(i), w.get(i)) {
                xs.push(a);
                ws.push(b);
            }
        }
        weighted_tail(&xs, &ws, c)
    }
    .map_err(refusal)?;
    Ok(vec![Out::Number(t.quantile), Out::Number(t.mean)])
}

fn f_age_weights(a: &[Item<'_>]) -> Answer {
    let n = size(integer(&a[0])?, "the count")?;
    Ok(vec![Out::F64(age_weights(n, number(&a[1])?).map_err(refusal)?)])
}

fn f_histogram(a: &[Item<'_>]) -> Answer {
    let x = present(col(&a[0])?)?;
    let bins = size(integer(&a[1])?, "bins")?;
    let h = histogram(&x, bins, number(&a[2])?, number(&a[3])?).map_err(refusal)?;
    Ok(vec![Out::F64(h.edges), counts(&h.counts)?, Out::Integer(h.outside as i64)])
}

fn f_grouped_sum(a: &[Item<'_>]) -> Answer {
    let k = keys(&a[0])?;
    let groups = size(integer(&a[1])?, "groups")?;
    let v = col(&a[2])?;
    let w = col(&a[3])?;
    let w = if w.is_empty() { None } else { Some(w) };
    let m = mask(&a[4], v.len())?;
    let g = grouped_sum(k, groups, v, w, m.as_ref()).map_err(refusal)?;
    Ok(vec![Out::F64(g.sums), counts(&g.counts)?])
}

fn f_filter_compare(a: &[Item<'_>]) -> Answer {
    let op = match integer(&a[1])? {
        0 => Cmp::Lt,
        1 => Cmp::Le,
        2 => Cmp::Gt,
        3 => Cmp::Ge,
        4 => Cmp::Eq,
        5 => Cmp::Ne,
        o => return Err(domain(format!("the comparison must be 0 to 5 (lt, le, gt, ge, eq, ne): {o}"))),
    };
    Ok(vec![bools(&filter::compare(col(&a[0])?, op, number(&a[2])?).map_err(refusal)?)?])
}

fn f_filter_between(a: &[Item<'_>]) -> Answer {
    Ok(vec![bools(
        &filter::between(col(&a[0])?, number(&a[1])?, number(&a[2])?).map_err(refusal)?,
    )?])
}

fn f_filter_keys_in(a: &[Item<'_>]) -> Answer {
    let Item::U32 { values: wanted, .. } = a[1] else {
        return Err(shape());
    };
    Ok(vec![bools(&filter::keys_in(keys(&a[0])?, wanted).map_err(refusal)?)?])
}

fn f_positions_total(a: &[Item<'_>]) -> Answer {
    Ok(vec![Out::F64(block(&a[0])?.total().map_err(refusal)?)])
}

fn f_positions_scaled_total(a: &[Item<'_>]) -> Answer {
    let s = present(col(&a[1])?)?;
    Ok(vec![Out::F64(block(&a[0])?.scaled_total(&s).map_err(refusal)?)])
}

fn f_positions_kept_total(a: &[Item<'_>]) -> Answer {
    let p = block(&a[0])?;
    let total = match mask(&a[1], p.count())? {
        Some(keep) => p.kept_total(&keep),
        None => p.total(),
    };
    Ok(vec![Out::F64(total.map_err(refusal)?)])
}

fn f_component_tail(a: &[Item<'_>]) -> Answer {
    let t = block(&a[0])?.component_tail(number(&a[1])?).map_err(refusal)?;
    Ok(vec![
        Out::F64(t.kth),
        Out::F64(t.interp),
        Out::F64(t.mean_kth),
        Out::F64(t.mean_fractional),
    ])
}

use Type::{Bool, Integer, Matrix, Number, F64, I64, U32};

/// The function table (append-only; the index is the function number of `dr_call`).
pub static TABLE: [Function; 16] = [
    Function {
        name: "sum",
        ins: &[("x", F64)],
        outs: &[("sum", Number), ("count", Integer)],
        run: f_sum,
    },
    Function {
        name: "dot",
        ins: &[("x", F64), ("y", F64)],
        outs: &[("dot", Number)],
        run: f_dot,
    },
    Function {
        name: "wsum",
        ins: &[("values", F64), ("weights", F64), ("mask", Bool)],
        outs: &[("sum", Number), ("count", Integer)],
        run: f_weighted_sum,
    },
    Function {
        name: "quantiles",
        ins: &[("x", F64), ("p", F64), ("rule", Integer)],
        outs: &[("values", F64)],
        run: f_quantiles,
    },
    Function {
        name: "tail",
        ins: &[("pnl", F64), ("confidence", Number)],
        outs: &[
            ("kth", Number),
            ("interp", Number),
            ("mean_kth", Number),
            ("mean_fractional", Number),
        ],
        run: f_tail,
    },
    Function {
        name: "weighted_tail",
        ins: &[("pnl", F64), ("weights", F64), ("confidence", Number)],
        outs: &[("quantile", Number), ("mean", Number)],
        run: f_weighted_tail,
    },
    Function {
        name: "age_weights",
        ins: &[("n", Integer), ("decay", Number)],
        outs: &[("weights", F64)],
        run: f_age_weights,
    },
    Function {
        name: "histogram",
        ins: &[("x", F64), ("bins", Integer), ("lo", Number), ("hi", Number)],
        outs: &[("edges", F64), ("counts", I64), ("outside", Integer)],
        run: f_histogram,
    },
    Function {
        name: "grouped_sum",
        ins: &[
            ("keys", U32),
            ("groups", Integer),
            ("values", F64),
            ("weights", F64),
            ("mask", Bool),
        ],
        outs: &[("sums", F64), ("counts", I64)],
        run: f_grouped_sum,
    },
    Function {
        name: "mask_compare",
        ins: &[("values", F64), ("op", Integer), ("x", Number)],
        outs: &[("mask", Bool)],
        run: f_filter_compare,
    },
    Function {
        name: "mask_between",
        ins: &[("values", F64), ("lo", Number), ("hi", Number)],
        outs: &[("mask", Bool)],
        run: f_filter_between,
    },
    Function {
        name: "mask_in",
        ins: &[("keys", U32), ("wanted", U32)],
        outs: &[("mask", Bool)],
        run: f_filter_keys_in,
    },
    Function {
        name: "matrix_total",
        ins: &[("pnl", Matrix)],
        outs: &[("total", F64)],
        run: f_positions_total,
    },
    Function {
        name: "matrix_scaled",
        ins: &[("pnl", Matrix), ("scale", F64)],
        outs: &[("total", F64)],
        run: f_positions_scaled_total,
    },
    Function {
        name: "matrix_kept",
        ins: &[("pnl", Matrix), ("keep", Bool)],
        outs: &[("total", F64)],
        run: f_positions_kept_total,
    },
    Function {
        name: "component_tail",
        ins: &[("pnl", Matrix), ("confidence", Number)],
        outs: &[("kth", F64), ("interp", F64), ("mean_kth", F64), ("mean_fractional", F64)],
        run: f_component_tail,
    },
];

/// The `drishti.abi` section: equal to `abi_json("drishti-math-kernel", version, &TABLE)` (a native test checks it).
pub const ABI_JSON: &str = concat!(
    "{\"abi\":1,\"crate\":\"drishti-math-kernel\",\"version\":\"0.1.0\",\"functions\":[",
    "{\"name\":\"sum\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"}],\"out\":[{\"name\":\"sum\",\"type\":\"number\"},{\"name\":\"count\",\"type\":\"integer\"}]},",
    "{\"name\":\"dot\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"y\",\"type\":\"f64[]\"}],\"out\":[{\"name\":\"dot\",\"type\":\"number\"}]},",
    "{\"name\":\"wsum\",\"in\":[{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"weights\",\"type\":\"f64[]\"},{\"name\":\"mask\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"sum\",\"type\":\"number\"},{\"name\":\"count\",\"type\":\"integer\"}]},",
    "{\"name\":\"quantiles\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"p\",\"type\":\"f64[]\"},{\"name\":\"rule\",\"type\":\"integer\"}],\"out\":[{\"name\":\"values\",\"type\":\"f64[]\"}]},",
    "{\"name\":\"tail\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[]\"},{\"name\":\"confidence\",\"type\":\"number\"}],\"out\":[{\"name\":\"kth\",\"type\":\"number\"},{\"name\":\"interp\",\"type\":\"number\"},{\"name\":\"mean_kth\",\"type\":\"number\"},{\"name\":\"mean_fractional\",\"type\":\"number\"}]},",
    "{\"name\":\"weighted_tail\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[]\"},{\"name\":\"weights\",\"type\":\"f64[]\"},{\"name\":\"confidence\",\"type\":\"number\"}],\"out\":[{\"name\":\"quantile\",\"type\":\"number\"},{\"name\":\"mean\",\"type\":\"number\"}]},",
    "{\"name\":\"age_weights\",\"in\":[{\"name\":\"n\",\"type\":\"integer\"},{\"name\":\"decay\",\"type\":\"number\"}],\"out\":[{\"name\":\"weights\",\"type\":\"f64[]\"}]},",
    "{\"name\":\"histogram\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"bins\",\"type\":\"integer\"},{\"name\":\"lo\",\"type\":\"number\"},{\"name\":\"hi\",\"type\":\"number\"}],\"out\":[{\"name\":\"edges\",\"type\":\"f64[]\"},{\"name\":\"counts\",\"type\":\"i64[]\"},{\"name\":\"outside\",\"type\":\"integer\"}]},",
    "{\"name\":\"grouped_sum\",\"in\":[{\"name\":\"keys\",\"type\":\"u32[]\"},{\"name\":\"groups\",\"type\":\"integer\"},{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"weights\",\"type\":\"f64[]\"},{\"name\":\"mask\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"sums\",\"type\":\"f64[]\"},{\"name\":\"counts\",\"type\":\"i64[]\"}]},",
    "{\"name\":\"mask_compare\",\"in\":[{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"op\",\"type\":\"integer\"},{\"name\":\"x\",\"type\":\"number\"}],\"out\":[{\"name\":\"mask\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"mask_between\",\"in\":[{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"lo\",\"type\":\"number\"},{\"name\":\"hi\",\"type\":\"number\"}],\"out\":[{\"name\":\"mask\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"mask_in\",\"in\":[{\"name\":\"keys\",\"type\":\"u32[]\"},{\"name\":\"wanted\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"mask\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"matrix_total\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[][]\"}],\"out\":[{\"name\":\"total\",\"type\":\"f64[]\"}]},",
    "{\"name\":\"matrix_scaled\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[][]\"},{\"name\":\"scale\",\"type\":\"f64[]\"}],\"out\":[{\"name\":\"total\",\"type\":\"f64[]\"}]},",
    "{\"name\":\"matrix_kept\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[][]\"},{\"name\":\"keep\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"total\",\"type\":\"f64[]\"}]},",
    "{\"name\":\"component_tail\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[][]\"},{\"name\":\"confidence\",\"type\":\"number\"}],\"out\":[{\"name\":\"kth\",\"type\":\"f64[]\"},{\"name\":\"interp\",\"type\":\"f64[]\"},{\"name\":\"mean_kth\",\"type\":\"f64[]\"},{\"name\":\"mean_fractional\",\"type\":\"f64[]\"}]}",
    "]}"
);

dr_export!(TABLE, ABI_JSON);

#[cfg(test)]
mod tests;
