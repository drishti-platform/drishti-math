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

use drishti_math_kernel::column::{Column, Ints, Keys, Mask};
use drishti_math_kernel::filter::{self, Cmp};
use drishti_math_kernel::group::{group_agg, group_pivot, Agg};
use drishti_math_kernel::histogram::histogram;
use drishti_math_kernel::join::{asof_join, hash_join, JoinHow, JoinKey, OnValues, MAX_JOIN_PAIRS};
use drishti_math_kernel::keys::{key_combine, key_compact};
use drishti_math_kernel::moments::{minmax, moments};
use drishti_math_kernel::order::{argsort, gather_f64, gather_i64, gather_u32, rank, topk, KeyValues, RankMethod, SortKey};
use drishti_math_kernel::positions::Positions;
use drishti_math_kernel::quantile::{quantiles, QuantileRule};
use drishti_math_kernel::sum::{sum_column, weighted_sum};
use drishti_math_kernel::tail::{age_weights, tail, weighted_tail};
use drishti_math_kernel::window::{cumulate, lag_diff, rolling, Running};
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
    let wanted = codes(&a[1], "wanted")?;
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

// ---------------------------------------------------------------- AN-K: masks, figures, keys, groups, orders, windows

fn boolean(item: &Item<'_>) -> Result<bool, Refusal> {
    match *item {
        Item::Boolean(x) => Ok(x),
        _ => Err(shape()),
    }
}

fn ints<'a>(item: &Item<'a>) -> Result<Ints<'a>, Refusal> {
    match *item {
        Item::I64 { values, validity } => Ints::new(values, validity).map_err(refusal),
        _ => Err(shape()),
    }
}

/// A `u32[]` that may not hold a missing value (an index, an order, sizes, kinds, the wanted codes): a row its bitmap marks missing
/// is refused (status 4), never read as code 0.
fn codes<'a>(item: &Item<'a>, what: &str) -> Result<&'a [u32], Refusal> {
    let Item::U32 { values, validity } = *item else {
        return Err(shape());
    };
    if let Some(b) = validity {
        if let Some(i) = (0..values.len()).find(|&i| b[i >> 3] >> (i & 7) & 1 == 0) {
            return Err(domain(format!("{what} may not have a missing value: row {i} is missing")));
        }
    }
    Ok(values)
}

/// An optional code column: empty = none (with zero rows nothing differs).
fn opt_keys<'a>(item: &Item<'a>) -> Result<Option<Keys<'a>>, Refusal> {
    let k = keys(item)?;
    Ok(if k.is_empty() { None } else { Some(k) })
}

/// An optional row order: empty = row order.
fn opt_order<'a>(item: &Item<'a>) -> Result<Option<&'a [u32]>, Refusal> {
    let o = codes(item, "order")?;
    Ok(if o.is_empty() { None } else { Some(o) })
}

/// A whole `bool[]` as a mask (a missing row is false); unlike `mask`, empty is an empty mask.
fn whole_mask(item: &Item<'_>) -> Result<Mask, Refusal> {
    let Item::Bool { values, .. } = *item else {
        return Err(shape());
    };
    Ok(mask(item, values.len())?.unwrap_or(Mask::try_none(0).map_err(refusal)?))
}

fn present_out(values: Vec<f64>, present: &Mask) -> Result<Vec<Out>, Refusal> {
    Ok(vec![Out::F64(values), bools(present)?])
}

fn choice<T: Copy>(all: &[T], x: i64, what: &str) -> Result<T, Refusal> {
    usize::try_from(x)
        .ok()
        .and_then(|i| all.get(i).copied())
        .ok_or_else(|| domain(format!("{what} must be 0 to {}: {x}", all.len() - 1)))
}

fn f_mask_present(a: &[Item<'_>]) -> Answer {
    Ok(vec![bools(&filter::present(col(&a[0])?).map_err(refusal)?)?])
}

fn f_mask_and(a: &[Item<'_>]) -> Answer {
    Ok(vec![bools(&whole_mask(&a[0])?.and(&whole_mask(&a[1])?).map_err(refusal)?)?])
}

fn f_mask_or(a: &[Item<'_>]) -> Answer {
    Ok(vec![bools(&whole_mask(&a[0])?.or(&whole_mask(&a[1])?).map_err(refusal)?)?])
}

fn f_mask_not(a: &[Item<'_>]) -> Answer {
    Ok(vec![bools(&whole_mask(&a[0])?.not().map_err(refusal)?)?])
}

fn f_mask_count(a: &[Item<'_>]) -> Answer {
    Ok(vec![Out::Integer(whole_mask(&a[0])?.count() as i64)])
}

fn f_minmax(a: &[Item<'_>]) -> Answer {
    let v = col(&a[0])?;
    let m = mask(&a[1], v.len())?;
    let (lo, hi, n) = minmax(v, m.as_ref()).map_err(refusal)?;
    Ok(vec![Out::Number(lo), Out::Number(hi), Out::Integer(n as i64)])
}

fn f_moments(a: &[Item<'_>]) -> Answer {
    let v = col(&a[0])?;
    let m = mask(&a[1], v.len())?;
    let s = moments(v, m.as_ref()).map_err(refusal)?;
    Ok(vec![
        Out::Integer(s.count as i64),
        Out::Number(s.mean),
        Out::Number(s.min),
        Out::Number(s.max),
        Out::Number(s.var_sample),
        Out::Number(s.var_population),
    ])
}

fn f_key_combine(a: &[Item<'_>]) -> Answer {
    let sizes = codes(&a[4], "sizes")?;
    if sizes.is_empty() || sizes.len() > 4 {
        return Err(domain(format!("sizes names the 1 to 4 code columns used: {}", sizes.len())));
    }
    let mut cols = room(sizes.len())?;
    for item in &a[..sizes.len()] {
        cols.push(keys(item)?);
    }
    let (c, p) = key_combine(&cols, sizes).map_err(refusal)?;
    Ok(vec![Out::U32(c), bools(&p)?])
}

fn f_key_compact(a: &[Item<'_>]) -> Answer {
    let k = key_compact(keys(&a[0])?).map_err(refusal)?;
    Ok(vec![Out::U32(k.codes), bools(&k.present)?, Out::U32(k.first_rows)])
}

fn f_group_agg(a: &[Item<'_>]) -> Answer {
    let k = keys(&a[0])?;
    let groups = size(integer(&a[1])?, "groups")?;
    let v = col(&a[2])?;
    let w = col(&a[3])?;
    let w = if w.is_empty() { None } else { Some(w) };
    let m = mask(&a[4], v.len())?;
    let agg = choice(&Agg::ALL, integer(&a[5])?, "the aggregate (count, sum, min, max, mean, var, wsum)")?;
    let (vals, n) = group_agg(k, groups, v, w, m.as_ref(), agg).map_err(refusal)?;
    Ok(vec![Out::F64(vals), counts(&n)?])
}

fn f_group_pivot(a: &[Item<'_>]) -> Answer {
    let rows = size(integer(&a[1])?, "rows")?;
    let columns = size(integer(&a[3])?, "columns")?;
    let v = col(&a[4])?;
    let m = mask(&a[5], v.len())?;
    let g = group_pivot(keys(&a[0])?, rows, keys(&a[2])?, columns, v, m.as_ref()).map_err(refusal)?;
    Ok(vec![Out::Matrix(g.sums, columns), counts(&g.counts)?])
}

/// The keys of an order: `kinds` (1 f64, 2 i64, 3 u32, one per key), `flags` (bit 2s descending, bit 2s+1 nulls first, for key s),
/// then four slots of (f64[], i64[], u32[]); key s reads the array of its kind in slot s.
fn order_keys<'a>(a: &[Item<'a>]) -> Result<Vec<SortKey<'a>>, Refusal> {
    let kinds = codes(&a[0], "kinds")?;
    let flags = integer(&a[1])?;
    if kinds.is_empty() || kinds.len() > 4 {
        return Err(domain(format!("an order takes 1 to 4 keys: {}", kinds.len())));
    }
    let mut out = room(kinds.len())?;
    for (s, &kind) in kinds.iter().enumerate() {
        let slot = &a[2 + 3 * s..5 + 3 * s];
        let values = match kind {
            1 => KeyValues::F64(col(&slot[0])?),
            2 => KeyValues::I64(ints(&slot[1])?),
            3 => KeyValues::U32(keys(&slot[2])?),
            k => return Err(domain(format!("the kind of key {s} must be 1 (f64), 2 (i64) or 3 (u32): {k}"))),
        };
        out.push(SortKey {
            values,
            descending: flags >> (2 * s) & 1 == 1,
            nulls_first: flags >> (2 * s + 1) & 1 == 1,
        });
    }
    Ok(out)
}

fn order_rows(k: &SortKey<'_>) -> usize {
    match k.values {
        KeyValues::F64(c) => c.len(),
        KeyValues::I64(c) => c.len(),
        KeyValues::U32(c) => c.len(),
    }
}

fn f_argsort(a: &[Item<'_>]) -> Answer {
    let k = order_keys(a)?;
    let m = mask(&a[14], order_rows(&k[0]))?;
    Ok(vec![Out::U32(argsort(&k, m.as_ref()).map_err(refusal)?)])
}

fn f_topk(a: &[Item<'_>]) -> Answer {
    let k = order_keys(a)?;
    let m = mask(&a[14], order_rows(&k[0]))?;
    let n = size(integer(&a[15])?, "k")?;
    Ok(vec![Out::U32(topk(&k, m.as_ref(), n).map_err(refusal)?)])
}

fn f_gather_f64(a: &[Item<'_>]) -> Answer {
    let (v, p) = gather_f64(col(&a[0])?, codes(&a[1], "index")?).map_err(refusal)?;
    present_out(v, &p)
}

fn f_gather_i64(a: &[Item<'_>]) -> Answer {
    let (v, p) = gather_i64(ints(&a[0])?, codes(&a[1], "index")?).map_err(refusal)?;
    Ok(vec![Out::I64(v), bools(&p)?])
}

fn f_gather_u32(a: &[Item<'_>]) -> Answer {
    let (v, p) = gather_u32(keys(&a[0])?, codes(&a[1], "index")?).map_err(refusal)?;
    Ok(vec![Out::U32(v), bools(&p)?])
}

fn f_matrix_group_sum(a: &[Item<'_>]) -> Answer {
    let p = block(&a[0])?;
    let groups = size(integer(&a[2])?, "groups")?;
    Ok(vec![Out::Matrix(
        p.group_sum(keys(&a[1])?, groups).map_err(refusal)?,
        p.scenarios(),
    )])
}

const RUNNING: &str = "the figure (sum, min, max, mean)";

fn f_cumulate(a: &[Item<'_>]) -> Answer {
    let op = choice(&Running::ALL, integer(&a[1])?, RUNNING)?;
    let (v, p) = cumulate(col(&a[0])?, op, opt_keys(&a[2])?, opt_order(&a[3])?).map_err(refusal)?;
    present_out(v, &p)
}

fn f_rolling(a: &[Item<'_>]) -> Answer {
    let window = size(integer(&a[1])?, "the window")?;
    let op = choice(&Running::ALL, integer(&a[2])?, RUNNING)?;
    let (v, p) = rolling(col(&a[0])?, window, op, opt_keys(&a[3])?, opt_order(&a[4])?).map_err(refusal)?;
    present_out(v, &p)
}

fn f_lag_diff(a: &[Item<'_>]) -> Answer {
    let lag = size(integer(&a[1])?, "the lag")?;
    let (v, p) = lag_diff(col(&a[0])?, lag, boolean(&a[2])?, opt_keys(&a[3])?, opt_order(&a[4])?).map_err(refusal)?;
    present_out(v, &p)
}

fn f_rank(a: &[Item<'_>]) -> Answer {
    let method = choice(&RankMethod::ALL, integer(&a[2])?, "the method (min, max, dense, ordinal, average)")?;
    let (v, p) = rank(col(&a[0])?, boolean(&a[1])?, method, opt_keys(&a[3])?).map_err(refusal)?;
    present_out(v, &p)
}

/// The key columns of one join side: `kinds` (1 f64, 2 i64, 3 u32, one per key; empty = none, for an as-of join without `by`), then
/// four slots of (f64[], i64[], u32[]) from `start`; key s reads the array of its kind in slot s.
fn join_side<'a>(a: &[Item<'a>], kinds: &Item<'a>, start: usize, side: &str) -> Result<Vec<JoinKey<'a>>, Refusal> {
    let kinds = codes(kinds, "kinds")?;
    if kinds.len() > 4 {
        return Err(domain(format!(
            "a join takes 1 to 4 key columns a side: {} on the {side}",
            kinds.len()
        )));
    }
    let mut out = room(kinds.len())?;
    for (s, &kind) in kinds.iter().enumerate() {
        let slot = &a[start + 3 * s..start + 3 + 3 * s];
        out.push(match kind {
            1 => JoinKey::F64(col(&slot[0])?),
            2 => JoinKey::I64(ints(&slot[1])?),
            3 => JoinKey::U32(keys(&slot[2])?),
            k => {
                return Err(domain(format!(
                    "the kind of key {s} on the {side} must be 1 (f64), 2 (i64) or 3 (u32): {k}"
                )))
            }
        });
    }
    Ok(out)
}

/// An equi-join as index pairs: `how` 0 inner, 1 left; `max_pairs` 0 = the kernel's ceiling (2^26). The hash path moves to the
/// sort-merge path by itself when crafted keys crowd it (same pairs).
fn f_join_pairs(a: &[Item<'_>]) -> Answer {
    let how = choice(&[JoinHow::Inner, JoinHow::Left], integer(&a[0])?, "how (inner, left)")?;
    let cap = match size(integer(&a[1])?, "max_pairs")? {
        0 => MAX_JOIN_PAIRS,
        n => n,
    };
    let left = join_side(a, &a[2], 4, "left")?;
    let right = join_side(a, &a[3], 16, "right")?;
    let p = hash_join(&left, &right, how, cap).map_err(refusal)?;
    Ok(vec![Out::U32(p.left), Out::U32(p.right), bools(&p.right_present)?])
}

fn on_values<'a>(kind: i64, f: &Item<'a>, i: &Item<'a>, side: &str) -> Result<OnValues<'a>, Refusal> {
    match kind {
        1 => Ok(OnValues::F64(col(f)?)),
        2 => Ok(OnValues::I64(ints(i)?)),
        k => Err(domain(format!("the kind of the on column on the {side} must be 1 (f64) or 2 (i64): {k}"))),
    }
}

/// The name the as-of words give the `on` column: the file never sees text, so the caller puts the column's own name in place of
/// `'on'` in a refusal.
pub const ASOF_ON_NAME: &str = "on";

/// An as-of join: for each left row the matched right row (`present` false where none); a tolerance of +infinity is none.
fn f_join_asof(a: &[Item<'_>]) -> Answer {
    let left_on = on_values(integer(&a[0])?, &a[1], &a[2], "left")?;
    let right_on = on_values(integer(&a[3])?, &a[4], &a[5], "right")?;
    let left = join_side(a, &a[7], 9, "left")?;
    let right = join_side(a, &a[8], 21, "right")?;
    let m = asof_join(left_on, right_on, &left, &right, number(&a[6])?, ASOF_ON_NAME).map_err(refusal)?;
    Ok(vec![Out::U32(m.right), bools(&m.present)?])
}

const fn fun(
    name: &'static str,
    ins: &'static [(&'static str, Type)],
    outs: &'static [(&'static str, Type)],
    run: fn(&[Item<'_>]) -> Answer,
) -> Function {
    Function { name, ins, outs, run }
}

use Type::{Bool, Boolean, Integer, Matrix, Number, F64, I64, U32};

const ORDER_INS: [(&str, Type); 15] = [
    ("kinds", U32),
    ("flags", Integer),
    ("f0", F64),
    ("i0", I64),
    ("u0", U32),
    ("f1", F64),
    ("i1", I64),
    ("u1", U32),
    ("f2", F64),
    ("i2", I64),
    ("u2", U32),
    ("f3", F64),
    ("i3", I64),
    ("u3", U32),
    ("mask", Bool),
];

const TOPK_INS: [(&str, Type); 16] = {
    let mut t = [("k", Integer); 16];
    let mut i = 0;
    while i < 15 {
        t[i] = ORDER_INS[i];
        i += 1;
    }
    t
};

/// The inputs of a join function: `lead`, then the four key slots of (f64[], i64[], u32[]) of the left side and of the right side.
const fn key_slots<const L: usize, const N: usize>(lead: [(&'static str, Type); L]) -> [(&'static str, Type); N] {
    const NAMES: [&str; 24] = [
        "lf0", "li0", "lu0", "lf1", "li1", "lu1", "lf2", "li2", "lu2", "lf3", "li3", "lu3", "rf0", "ri0", "ru0", "rf1", "ri1", "ru1",
        "rf2", "ri2", "ru2", "rf3", "ri3", "ru3",
    ];
    assert!(N == L + 24);
    let mut t = [("", Integer); N];
    let mut i = 0;
    while i < L {
        t[i] = lead[i];
        i += 1;
    }
    let kinds = [F64, I64, U32];
    let mut s = 0;
    while s < 24 {
        t[L + s] = (NAMES[s], kinds[s % 3]);
        s += 1;
    }
    t
}

const JOIN_INS: [(&str, Type); 28] =
    key_slots([("how", Integer), ("max_pairs", Integer), ("left_kinds", U32), ("right_kinds", U32)]);

const ASOF_INS: [(&str, Type); 33] = key_slots([
    ("left_on_kind", Integer),
    ("left_on_f", F64),
    ("left_on_i", I64),
    ("right_on_kind", Integer),
    ("right_on_f", F64),
    ("right_on_i", I64),
    ("tolerance", Number),
    ("left_kinds", U32),
    ("right_kinds", U32),
]);

const PRESENT: &[(&str, Type)] = &[("values", F64), ("present", Bool)];
const MASK: &[(&str, Type)] = &[("mask", Bool)];

/// The function table: the analytics functions, then the joins (the index is the function number of `dr_call`; fixed for ABI 1 from the
/// first release).
pub static TABLE: [Function; 38] = [
    fun(
        "mask_compare",
        &[("x", F64), ("op", Integer), ("value", Number)],
        MASK,
        f_filter_compare,
    ),
    fun(
        "mask_between",
        &[("x", F64), ("lo", Number), ("hi", Number)],
        MASK,
        f_filter_between,
    ),
    fun("mask_in", &[("codes", U32), ("wanted", U32)], MASK, f_filter_keys_in),
    fun("mask_present", &[("x", F64)], MASK, f_mask_present),
    fun("mask_and", &[("a", Bool), ("b", Bool)], MASK, f_mask_and),
    fun("mask_or", &[("a", Bool), ("b", Bool)], MASK, f_mask_or),
    fun("mask_not", &[("a", Bool)], MASK, f_mask_not),
    fun("mask_count", &[("a", Bool)], &[("count", Integer)], f_mask_count),
    fun("sum", &[("x", F64)], &[("sum", Number), ("count", Integer)], f_sum),
    fun("dot", &[("x", F64), ("y", F64)], &[("dot", Number)], f_dot),
    fun(
        "wsum",
        &[("values", F64), ("weights", F64), ("mask", Bool)],
        &[("sum", Number), ("count", Integer)],
        f_weighted_sum,
    ),
    fun(
        "minmax",
        &[("x", F64), ("mask", Bool)],
        &[("min", Number), ("max", Number), ("count", Integer)],
        f_minmax,
    ),
    fun(
        "moments",
        &[("x", F64), ("mask", Bool)],
        &[
            ("count", Integer),
            ("mean", Number),
            ("min", Number),
            ("max", Number),
            ("var_sample", Number),
            ("var_population", Number),
        ],
        f_moments,
    ),
    fun(
        "key_combine",
        &[("c0", U32), ("c1", U32), ("c2", U32), ("c3", U32), ("sizes", U32)],
        &[("codes", U32), ("present", Bool)],
        f_key_combine,
    ),
    fun(
        "key_compact",
        &[("codes", U32)],
        &[("codes", U32), ("present", Bool), ("first_rows", U32)],
        f_key_compact,
    ),
    fun(
        "group_agg",
        &[
            ("keys", U32),
            ("groups", Integer),
            ("values", F64),
            ("weights", F64),
            ("mask", Bool),
            ("agg", Integer),
        ],
        &[("values", F64), ("counts", I64)],
        f_group_agg,
    ),
    fun(
        "group_pivot",
        &[
            ("row_keys", U32),
            ("rows", Integer),
            ("column_keys", U32),
            ("columns", Integer),
            ("values", F64),
            ("mask", Bool),
        ],
        &[("sums", Matrix), ("counts", I64)],
        f_group_pivot,
    ),
    fun("argsort", &ORDER_INS, &[("index", U32)], f_argsort),
    fun("topk", &TOPK_INS, &[("index", U32)], f_topk),
    fun("gather_f64", &[("x", F64), ("index", U32)], PRESENT, f_gather_f64),
    fun(
        "gather_i64",
        &[("x", I64), ("index", U32)],
        &[("values", I64), ("present", Bool)],
        f_gather_i64,
    ),
    fun(
        "gather_u32",
        &[("x", U32), ("index", U32)],
        &[("values", U32), ("present", Bool)],
        f_gather_u32,
    ),
    fun(
        "quantiles",
        &[("x", F64), ("p", F64), ("rule", Integer)],
        &[("values", F64)],
        f_quantiles,
    ),
    fun(
        "histogram",
        &[("x", F64), ("bins", Integer), ("lo", Number), ("hi", Number)],
        &[("edges", F64), ("counts", I64), ("outside", Integer)],
        f_histogram,
    ),
    fun(
        "tail",
        &[("pnl", F64), ("confidence", Number)],
        &[
            ("kth", Number),
            ("interpolated", Number),
            ("mean_kth", Number),
            ("mean_fractional", Number),
        ],
        f_tail,
    ),
    fun(
        "weighted_tail",
        &[("pnl", F64), ("weights", F64), ("confidence", Number)],
        &[("quantile", Number), ("mean", Number)],
        f_weighted_tail,
    ),
    fun(
        "age_weights",
        &[("n", Integer), ("lambda", Number)],
        &[("weights", F64)],
        f_age_weights,
    ),
    fun("matrix_total", &[("pnl", Matrix)], &[("total", F64)], f_positions_total),
    fun(
        "matrix_scaled",
        &[("pnl", Matrix), ("scale", F64)],
        &[("total", F64)],
        f_positions_scaled_total,
    ),
    fun(
        "matrix_kept",
        &[("pnl", Matrix), ("keep", Bool)],
        &[("total", F64)],
        f_positions_kept_total,
    ),
    fun(
        "matrix_group_sum",
        &[("pnl", Matrix), ("codes", U32), ("groups", Integer)],
        &[("totals", Matrix)],
        f_matrix_group_sum,
    ),
    fun(
        "component_tail",
        &[("pnl", Matrix), ("confidence", Number)],
        &[("kth", F64), ("interpolated", F64), ("mean_kth", F64), ("mean_fractional", F64)],
        f_component_tail,
    ),
    fun(
        "cumulate",
        &[("x", F64), ("op", Integer), ("partition", U32), ("order", U32)],
        PRESENT,
        f_cumulate,
    ),
    fun(
        "rolling",
        &[("x", F64), ("window", Integer), ("op", Integer), ("partition", U32), ("order", U32)],
        PRESENT,
        f_rolling,
    ),
    fun(
        "lag_diff",
        &[("x", F64), ("lag", Integer), ("diff", Boolean), ("partition", U32), ("order", U32)],
        PRESENT,
        f_lag_diff,
    ),
    fun(
        "rank",
        &[("x", F64), ("descending", Boolean), ("method", Integer), ("partition", U32)],
        PRESENT,
        f_rank,
    ),
    fun(
        "join_pairs",
        &JOIN_INS,
        &[("left", U32), ("right", U32), ("present", Bool)],
        f_join_pairs,
    ),
    fun("join_asof", &ASOF_INS, &[("right", U32), ("present", Bool)], f_join_asof),
];

/// The `drishti.abi` section: equal to `abi_json("drishti-math-kernel", version, &TABLE)` (a native test checks it).
pub const ABI_JSON: &str = concat!(
    "{\"abi\":1,\"crate\":\"drishti-math-kernel\",\"version\":\"0.1.0\",\"functions\":[",
    "{\"name\":\"mask_compare\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"op\",\"type\":\"integer\"},{\"name\":\"value\",\"type\":\"number\"}],\"out\":[{\"name\":\"mask\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"mask_between\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"lo\",\"type\":\"number\"},{\"name\":\"hi\",\"type\":\"number\"}],\"out\":[{\"name\":\"mask\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"mask_in\",\"in\":[{\"name\":\"codes\",\"type\":\"u32[]\"},{\"name\":\"wanted\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"mask\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"mask_present\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"}],\"out\":[{\"name\":\"mask\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"mask_and\",\"in\":[{\"name\":\"a\",\"type\":\"bool[]\"},{\"name\":\"b\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"mask\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"mask_or\",\"in\":[{\"name\":\"a\",\"type\":\"bool[]\"},{\"name\":\"b\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"mask\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"mask_not\",\"in\":[{\"name\":\"a\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"mask\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"mask_count\",\"in\":[{\"name\":\"a\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"count\",\"type\":\"integer\"}]},",
    "{\"name\":\"sum\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"}],\"out\":[{\"name\":\"sum\",\"type\":\"number\"},{\"name\":\"count\",\"type\":\"integer\"}]},",
    "{\"name\":\"dot\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"y\",\"type\":\"f64[]\"}],\"out\":[{\"name\":\"dot\",\"type\":\"number\"}]},",
    "{\"name\":\"wsum\",\"in\":[{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"weights\",\"type\":\"f64[]\"},{\"name\":\"mask\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"sum\",\"type\":\"number\"},{\"name\":\"count\",\"type\":\"integer\"}]},",
    "{\"name\":\"minmax\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"mask\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"min\",\"type\":\"number\"},{\"name\":\"max\",\"type\":\"number\"},{\"name\":\"count\",\"type\":\"integer\"}]},",
    "{\"name\":\"moments\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"mask\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"count\",\"type\":\"integer\"},{\"name\":\"mean\",\"type\":\"number\"},{\"name\":\"min\",\"type\":\"number\"},{\"name\":\"max\",\"type\":\"number\"},{\"name\":\"var_sample\",\"type\":\"number\"},{\"name\":\"var_population\",\"type\":\"number\"}]},",
    "{\"name\":\"key_combine\",\"in\":[{\"name\":\"c0\",\"type\":\"u32[]\"},{\"name\":\"c1\",\"type\":\"u32[]\"},{\"name\":\"c2\",\"type\":\"u32[]\"},{\"name\":\"c3\",\"type\":\"u32[]\"},{\"name\":\"sizes\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"codes\",\"type\":\"u32[]\"},{\"name\":\"present\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"key_compact\",\"in\":[{\"name\":\"codes\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"codes\",\"type\":\"u32[]\"},{\"name\":\"present\",\"type\":\"bool[]\"},{\"name\":\"first_rows\",\"type\":\"u32[]\"}]},",
    "{\"name\":\"group_agg\",\"in\":[{\"name\":\"keys\",\"type\":\"u32[]\"},{\"name\":\"groups\",\"type\":\"integer\"},{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"weights\",\"type\":\"f64[]\"},{\"name\":\"mask\",\"type\":\"bool[]\"},{\"name\":\"agg\",\"type\":\"integer\"}],\"out\":[{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"counts\",\"type\":\"i64[]\"}]},",
    "{\"name\":\"group_pivot\",\"in\":[{\"name\":\"row_keys\",\"type\":\"u32[]\"},{\"name\":\"rows\",\"type\":\"integer\"},{\"name\":\"column_keys\",\"type\":\"u32[]\"},{\"name\":\"columns\",\"type\":\"integer\"},{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"mask\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"sums\",\"type\":\"f64[][]\"},{\"name\":\"counts\",\"type\":\"i64[]\"}]},",
    "{\"name\":\"argsort\",\"in\":[{\"name\":\"kinds\",\"type\":\"u32[]\"},{\"name\":\"flags\",\"type\":\"integer\"},{\"name\":\"f0\",\"type\":\"f64[]\"},{\"name\":\"i0\",\"type\":\"i64[]\"},{\"name\":\"u0\",\"type\":\"u32[]\"},{\"name\":\"f1\",\"type\":\"f64[]\"},{\"name\":\"i1\",\"type\":\"i64[]\"},{\"name\":\"u1\",\"type\":\"u32[]\"},{\"name\":\"f2\",\"type\":\"f64[]\"},{\"name\":\"i2\",\"type\":\"i64[]\"},{\"name\":\"u2\",\"type\":\"u32[]\"},{\"name\":\"f3\",\"type\":\"f64[]\"},{\"name\":\"i3\",\"type\":\"i64[]\"},{\"name\":\"u3\",\"type\":\"u32[]\"},{\"name\":\"mask\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"index\",\"type\":\"u32[]\"}]},",
    "{\"name\":\"topk\",\"in\":[{\"name\":\"kinds\",\"type\":\"u32[]\"},{\"name\":\"flags\",\"type\":\"integer\"},{\"name\":\"f0\",\"type\":\"f64[]\"},{\"name\":\"i0\",\"type\":\"i64[]\"},{\"name\":\"u0\",\"type\":\"u32[]\"},{\"name\":\"f1\",\"type\":\"f64[]\"},{\"name\":\"i1\",\"type\":\"i64[]\"},{\"name\":\"u1\",\"type\":\"u32[]\"},{\"name\":\"f2\",\"type\":\"f64[]\"},{\"name\":\"i2\",\"type\":\"i64[]\"},{\"name\":\"u2\",\"type\":\"u32[]\"},{\"name\":\"f3\",\"type\":\"f64[]\"},{\"name\":\"i3\",\"type\":\"i64[]\"},{\"name\":\"u3\",\"type\":\"u32[]\"},{\"name\":\"mask\",\"type\":\"bool[]\"},{\"name\":\"k\",\"type\":\"integer\"}],\"out\":[{\"name\":\"index\",\"type\":\"u32[]\"}]},",
    "{\"name\":\"gather_f64\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"index\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"present\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"gather_i64\",\"in\":[{\"name\":\"x\",\"type\":\"i64[]\"},{\"name\":\"index\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"values\",\"type\":\"i64[]\"},{\"name\":\"present\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"gather_u32\",\"in\":[{\"name\":\"x\",\"type\":\"u32[]\"},{\"name\":\"index\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"values\",\"type\":\"u32[]\"},{\"name\":\"present\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"quantiles\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"p\",\"type\":\"f64[]\"},{\"name\":\"rule\",\"type\":\"integer\"}],\"out\":[{\"name\":\"values\",\"type\":\"f64[]\"}]},",
    "{\"name\":\"histogram\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"bins\",\"type\":\"integer\"},{\"name\":\"lo\",\"type\":\"number\"},{\"name\":\"hi\",\"type\":\"number\"}],\"out\":[{\"name\":\"edges\",\"type\":\"f64[]\"},{\"name\":\"counts\",\"type\":\"i64[]\"},{\"name\":\"outside\",\"type\":\"integer\"}]},",
    "{\"name\":\"tail\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[]\"},{\"name\":\"confidence\",\"type\":\"number\"}],\"out\":[{\"name\":\"kth\",\"type\":\"number\"},{\"name\":\"interpolated\",\"type\":\"number\"},{\"name\":\"mean_kth\",\"type\":\"number\"},{\"name\":\"mean_fractional\",\"type\":\"number\"}]},",
    "{\"name\":\"weighted_tail\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[]\"},{\"name\":\"weights\",\"type\":\"f64[]\"},{\"name\":\"confidence\",\"type\":\"number\"}],\"out\":[{\"name\":\"quantile\",\"type\":\"number\"},{\"name\":\"mean\",\"type\":\"number\"}]},",
    "{\"name\":\"age_weights\",\"in\":[{\"name\":\"n\",\"type\":\"integer\"},{\"name\":\"lambda\",\"type\":\"number\"}],\"out\":[{\"name\":\"weights\",\"type\":\"f64[]\"}]},",
    "{\"name\":\"matrix_total\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[][]\"}],\"out\":[{\"name\":\"total\",\"type\":\"f64[]\"}]},",
    "{\"name\":\"matrix_scaled\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[][]\"},{\"name\":\"scale\",\"type\":\"f64[]\"}],\"out\":[{\"name\":\"total\",\"type\":\"f64[]\"}]},",
    "{\"name\":\"matrix_kept\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[][]\"},{\"name\":\"keep\",\"type\":\"bool[]\"}],\"out\":[{\"name\":\"total\",\"type\":\"f64[]\"}]},",
    "{\"name\":\"matrix_group_sum\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[][]\"},{\"name\":\"codes\",\"type\":\"u32[]\"},{\"name\":\"groups\",\"type\":\"integer\"}],\"out\":[{\"name\":\"totals\",\"type\":\"f64[][]\"}]},",
    "{\"name\":\"component_tail\",\"in\":[{\"name\":\"pnl\",\"type\":\"f64[][]\"},{\"name\":\"confidence\",\"type\":\"number\"}],\"out\":[{\"name\":\"kth\",\"type\":\"f64[]\"},{\"name\":\"interpolated\",\"type\":\"f64[]\"},{\"name\":\"mean_kth\",\"type\":\"f64[]\"},{\"name\":\"mean_fractional\",\"type\":\"f64[]\"}]},",
    "{\"name\":\"cumulate\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"op\",\"type\":\"integer\"},{\"name\":\"partition\",\"type\":\"u32[]\"},{\"name\":\"order\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"present\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"rolling\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"window\",\"type\":\"integer\"},{\"name\":\"op\",\"type\":\"integer\"},{\"name\":\"partition\",\"type\":\"u32[]\"},{\"name\":\"order\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"present\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"lag_diff\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"lag\",\"type\":\"integer\"},{\"name\":\"diff\",\"type\":\"boolean\"},{\"name\":\"partition\",\"type\":\"u32[]\"},{\"name\":\"order\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"present\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"rank\",\"in\":[{\"name\":\"x\",\"type\":\"f64[]\"},{\"name\":\"descending\",\"type\":\"boolean\"},{\"name\":\"method\",\"type\":\"integer\"},{\"name\":\"partition\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"values\",\"type\":\"f64[]\"},{\"name\":\"present\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"join_pairs\",\"in\":[{\"name\":\"how\",\"type\":\"integer\"},{\"name\":\"max_pairs\",\"type\":\"integer\"},{\"name\":\"left_kinds\",\"type\":\"u32[]\"},{\"name\":\"right_kinds\",\"type\":\"u32[]\"},{\"name\":\"lf0\",\"type\":\"f64[]\"},{\"name\":\"li0\",\"type\":\"i64[]\"},{\"name\":\"lu0\",\"type\":\"u32[]\"},{\"name\":\"lf1\",\"type\":\"f64[]\"},{\"name\":\"li1\",\"type\":\"i64[]\"},{\"name\":\"lu1\",\"type\":\"u32[]\"},{\"name\":\"lf2\",\"type\":\"f64[]\"},{\"name\":\"li2\",\"type\":\"i64[]\"},{\"name\":\"lu2\",\"type\":\"u32[]\"},{\"name\":\"lf3\",\"type\":\"f64[]\"},{\"name\":\"li3\",\"type\":\"i64[]\"},{\"name\":\"lu3\",\"type\":\"u32[]\"},{\"name\":\"rf0\",\"type\":\"f64[]\"},{\"name\":\"ri0\",\"type\":\"i64[]\"},{\"name\":\"ru0\",\"type\":\"u32[]\"},{\"name\":\"rf1\",\"type\":\"f64[]\"},{\"name\":\"ri1\",\"type\":\"i64[]\"},{\"name\":\"ru1\",\"type\":\"u32[]\"},{\"name\":\"rf2\",\"type\":\"f64[]\"},{\"name\":\"ri2\",\"type\":\"i64[]\"},{\"name\":\"ru2\",\"type\":\"u32[]\"},{\"name\":\"rf3\",\"type\":\"f64[]\"},{\"name\":\"ri3\",\"type\":\"i64[]\"},{\"name\":\"ru3\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"left\",\"type\":\"u32[]\"},{\"name\":\"right\",\"type\":\"u32[]\"},{\"name\":\"present\",\"type\":\"bool[]\"}]},",
    "{\"name\":\"join_asof\",\"in\":[{\"name\":\"left_on_kind\",\"type\":\"integer\"},{\"name\":\"left_on_f\",\"type\":\"f64[]\"},{\"name\":\"left_on_i\",\"type\":\"i64[]\"},{\"name\":\"right_on_kind\",\"type\":\"integer\"},{\"name\":\"right_on_f\",\"type\":\"f64[]\"},{\"name\":\"right_on_i\",\"type\":\"i64[]\"},{\"name\":\"tolerance\",\"type\":\"number\"},{\"name\":\"left_kinds\",\"type\":\"u32[]\"},{\"name\":\"right_kinds\",\"type\":\"u32[]\"},{\"name\":\"lf0\",\"type\":\"f64[]\"},{\"name\":\"li0\",\"type\":\"i64[]\"},{\"name\":\"lu0\",\"type\":\"u32[]\"},{\"name\":\"lf1\",\"type\":\"f64[]\"},{\"name\":\"li1\",\"type\":\"i64[]\"},{\"name\":\"lu1\",\"type\":\"u32[]\"},{\"name\":\"lf2\",\"type\":\"f64[]\"},{\"name\":\"li2\",\"type\":\"i64[]\"},{\"name\":\"lu2\",\"type\":\"u32[]\"},{\"name\":\"lf3\",\"type\":\"f64[]\"},{\"name\":\"li3\",\"type\":\"i64[]\"},{\"name\":\"lu3\",\"type\":\"u32[]\"},{\"name\":\"rf0\",\"type\":\"f64[]\"},{\"name\":\"ri0\",\"type\":\"i64[]\"},{\"name\":\"ru0\",\"type\":\"u32[]\"},{\"name\":\"rf1\",\"type\":\"f64[]\"},{\"name\":\"ri1\",\"type\":\"i64[]\"},{\"name\":\"ru1\",\"type\":\"u32[]\"},{\"name\":\"rf2\",\"type\":\"f64[]\"},{\"name\":\"ri2\",\"type\":\"i64[]\"},{\"name\":\"ru2\",\"type\":\"u32[]\"},{\"name\":\"rf3\",\"type\":\"f64[]\"},{\"name\":\"ri3\",\"type\":\"i64[]\"},{\"name\":\"ru3\",\"type\":\"u32[]\"}],\"out\":[{\"name\":\"right\",\"type\":\"u32[]\"},{\"name\":\"present\",\"type\":\"bool[]\"}]}",
    "]}"
);

dr_export!(TABLE, ABI_JSON);

#[cfg(test)]
mod tests;
