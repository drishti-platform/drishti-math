/*
 * Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
 * Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
 */
//! Every function of the table through its request and response blocks on the native target (the file runs the same code).

use super::*;
use drishti_math_kernel::sum::dot;
use drishti_wasm_abi::host::{Bump, Response, Value};
use drishti_wasm_abi::{abi_json, STATUS_OK};

fn call(name: &str, args: &[Value]) -> Response {
    let f = TABLE.iter().position(|f| f.name == name).expect("a function of the table") as u32;
    let mut b = Bump::new(1 << 20);
    let (req, len) = b.request(args);
    let at = b.call(&TABLE, f, req, len);
    b.response(at)
}

fn ok(name: &str, args: &[Value]) -> Vec<Value> {
    let r = call(name, args);
    assert_eq!(r.status, STATUS_OK, "{name}: {}", r.message);
    r.items
}

fn f64v(x: &[f64]) -> Value {
    Value::F64(x.to_vec(), None)
}

fn num(v: &Value) -> f64 {
    match v {
        Value::Number(x) => *x,
        other => panic!("not a number: {other:?}"),
    }
}

#[test]
fn the_section_names_the_table() {
    assert_eq!(
        ABI_JSON,
        abi_json("drishti-math-kernel", env!("CARGO_PKG_VERSION"), &TABLE),
        "update ABI_JSON in lib.rs"
    );
    let mut names: Vec<&str> = TABLE.iter().map(|f| f.name).collect();
    assert!(names
        .iter()
        .all(|n| n.len() <= 48 && n.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')));
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), TABLE.len(), "function names are unique");
}

#[test]
fn sums_and_dots() {
    let x = [1.0, 2.0, 4.0, 8.0];
    let items = ok("sum", &[Value::F64(x.to_vec(), Some(vec![0b1011]))]);
    assert_eq!((num(&items[0]), &items[1]), (11.0, &Value::Integer(3)));
    let items = ok("dot", &[f64v(&x), f64v(&[1.0, -1.0, 0.5, 0.25])]);
    assert_eq!(num(&items[0]).to_bits(), dot(&x, &[1.0, -1.0, 0.5, 0.25]).unwrap().to_bits());
    let items = ok("wsum", &[f64v(&x), f64v(&[1.0; 4]), Value::Bool(vec![1, 0, 1, 1], None)]);
    assert_eq!((num(&items[0]), &items[1]), (13.0, &Value::Integer(3)));
    let items = ok("wsum", &[f64v(&x), f64v(&[2.0; 4]), Value::Bool(vec![], None)]);
    assert_eq!(num(&items[0]), 30.0);
    assert_eq!(call("dot", &[f64v(&x), f64v(&[1.0])]).status, STATUS_DOMAIN);
}

#[test]
fn quantiles_and_tails() {
    let pnl: Vec<f64> = (1..=100).map(|i| -(i as f64)).collect();
    let v = ok("quantiles", &[f64v(&pnl), f64v(&[0.05]), Value::Integer(1)]);
    assert_eq!(v[0], f64v(&[-96.0]));
    let v = ok("quantiles", &[f64v(&pnl), f64v(&[0.0, 1.0]), Value::Integer(7)]);
    assert_eq!(v[0], f64v(&[-100.0, -1.0]));
    let v = ok("tail", &[f64v(&pnl), Value::Number(0.975)]);
    assert_eq!(
        v.iter().map(num).collect::<Vec<_>>(),
        [98.0, 98.5, 99.0, (100.0 + 99.0 + 0.5 * 98.0) / 2.5]
    );
    // a missing value is left out
    let mut with_hole = pnl.clone();
    with_hole.push(f64::NAN);
    let mut bits = vec![0xffu8; 13];
    bits[12] = 0b0000_1111; // rows 96..99 present, row 100 (the NaN) missing
    let v = ok("tail", &[Value::F64(with_hole, Some(bits)), Value::Number(0.975)]);
    assert_eq!(num(&v[0]), 98.0);
    let v = ok("weighted_tail", &[f64v(&pnl), f64v(&[1.0; 100]), Value::Number(0.95)]);
    assert_eq!(num(&v[0]), 96.0);
    let v = ok("age_weights", &[Value::Integer(3), Value::Number(0.5)]);
    let Value::F64(w, _) = &v[0] else { panic!() };
    assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    let r = call("quantiles", &[f64v(&pnl), f64v(&[0.5]), Value::Integer(10)]);
    assert_eq!(
        (r.status, r.message.as_str()),
        (STATUS_DOMAIN, "the quantile rule must be 1 to 9: 10")
    );
    let r = call("tail", &[f64v(&[]), Value::Number(0.99)]);
    assert_eq!((r.status, r.message.as_str()), (STATUS_DOMAIN, "a tail needs at least one value"));
}

#[test]
fn histograms_groups_and_filters() {
    let v = ok(
        "histogram",
        &[f64v(&[0.0, 4.0, 8.0]), Value::Integer(2), Value::Number(0.0), Value::Number(8.0)],
    );
    assert_eq!(v, [f64v(&[0.0, 4.0, 8.0]), Value::I64(vec![1, 2], None), Value::Integer(0)]);
    let r = call(
        "histogram",
        &[f64v(&[1.0]), Value::Integer(-1), Value::Number(0.0), Value::Number(1.0)],
    );
    assert_eq!(r.message, "bins must not be negative: -1");
    let v = ok(
        "group_agg",
        &[
            Value::U32(vec![0, 1, 0, 2], None),
            Value::Integer(3),
            f64v(&[1.0, 2.0, 3.0, 4.0]),
            f64v(&[]),
            Value::Bool(vec![1, 1, 1, 0], None),
            Value::Integer(1),
        ],
    );
    assert_eq!(v, [f64v(&[4.0, 2.0, 0.0]), Value::I64(vec![2, 1, 0], None)]);
    let v = ok(
        "mask_compare",
        &[
            Value::F64(vec![1.0, 2.0, 3.0], Some(vec![0b011])),
            Value::Integer(3),
            Value::Number(2.0),
        ],
    );
    assert_eq!(v[0], Value::Bool(vec![0, 1, 0], None));
    let v = ok("mask_between", &[f64v(&[1.0, 2.0, 3.0]), Value::Number(1.5), Value::Number(3.0)]);
    assert_eq!(v[0], Value::Bool(vec![0, 1, 1], None));
    let v = ok("mask_in", &[Value::U32(vec![5, 6, 7], None), Value::U32(vec![7, 5], None)]);
    assert_eq!(v[0], Value::Bool(vec![1, 0, 1], None));
    assert_eq!(
        call("mask_compare", &[f64v(&[1.0]), Value::Integer(9), Value::Number(0.0)]).status,
        STATUS_DOMAIN
    );
}

#[test]
fn positions_read_the_block_in_place() {
    // 3 positions x 4 scenarios, row-major: one row per position
    let block = vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, -5.0, -6.0, -7.0, -8.0];
    let m = || Value::Matrix(block.clone(), 3, 4);
    assert_eq!(ok("matrix_total", &[m()])[0], f64v(&[6.0, 16.0, 26.0, 36.0]));
    assert_eq!(
        ok("matrix_scaled", &[m(), f64v(&[1.0, 0.0, 2.0])])[0],
        f64v(&[-9.0, -10.0, -11.0, -12.0])
    );
    assert_eq!(
        ok("matrix_kept", &[m(), Value::Bool(vec![0, 1, 1], None)])[0],
        f64v(&[5.0, 14.0, 23.0, 32.0])
    );
    let v = ok("component_tail", &[m(), Value::Number(0.75)]);
    assert_eq!(v[0], f64v(&[-1.0, -10.0, 5.0]));
    let r = call("matrix_total", &[Value::Matrix(vec![], 0, 4)]);
    assert_eq!(
        (r.status, r.message.as_str()),
        (STATUS_DOMAIN, "there must be at least one position")
    );
}

#[test]
fn a_wrong_request_is_not_understood() {
    let r = call("sum", &[Value::Number(1.0)]);
    assert_eq!(r.status, STATUS_NOT_UNDERSTOOD);
    let r = call("sum", &[]);
    assert_eq!(r.status, STATUS_NOT_UNDERSTOOD);
}

fn u32v(x: &[u32]) -> Value {
    Value::U32(x.to_vec(), None)
}

fn boolv(x: &[u8]) -> Value {
    Value::Bool(x.to_vec(), None)
}

#[test]
fn masks_figures_and_keys() {
    assert_eq!(
        ok("mask_present", &[Value::F64(vec![1.0, 2.0, 3.0], Some(vec![0b101]))])[0],
        boolv(&[1, 0, 1])
    );
    assert_eq!(ok("mask_and", &[boolv(&[1, 1, 0]), boolv(&[1, 0, 0])])[0], boolv(&[1, 0, 0]));
    assert_eq!(ok("mask_or", &[boolv(&[1, 1, 0]), boolv(&[1, 0, 0])])[0], boolv(&[1, 1, 0]));
    assert_eq!(ok("mask_not", &[boolv(&[1, 0, 0])])[0], boolv(&[0, 1, 1]));
    assert_eq!(ok("mask_count", &[boolv(&[1, 0, 1, 1])])[0], Value::Integer(3));
    assert_eq!(call("mask_and", &[boolv(&[1]), boolv(&[1, 0])]).status, STATUS_DOMAIN);
    let v = ok("minmax", &[f64v(&[3.0, -1.0, 2.0]), boolv(&[])]);
    assert_eq!(v, [Value::Number(-1.0), Value::Number(3.0), Value::Integer(3)]);
    let v = ok("moments", &[f64v(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]), boolv(&[])]);
    assert_eq!(v[0], Value::Integer(8));
    assert_eq!((num(&v[1]), num(&v[5])), (5.0, 4.0));
    let e = u32v(&[]);
    let v = ok(
        "key_combine",
        &[u32v(&[0, 1, 2]), u32v(&[1, 0, 1]), e.clone(), e.clone(), u32v(&[3, 2])],
    );
    assert_eq!(v, [u32v(&[1, 2, 5]), boolv(&[1, 1, 1])]);
    assert_eq!(
        call("key_combine", &[e.clone(), e.clone(), e.clone(), e.clone(), e.clone()]).status,
        STATUS_DOMAIN
    );
    let v = ok("key_compact", &[u32v(&[9, 4, 9, 7])]);
    assert_eq!(v, [u32v(&[0, 1, 0, 2]), boolv(&[1, 1, 1, 1]), u32v(&[0, 1, 3])]);
    let v = ok(
        "group_pivot",
        &[
            u32v(&[0, 1, 0, 1]),
            Value::Integer(2),
            u32v(&[0, 0, 1, 1]),
            Value::Integer(2),
            f64v(&[1.0, 2.0, 3.0, 4.0]),
            boolv(&[]),
        ],
    );
    assert_eq!(
        v,
        [Value::Matrix(vec![1.0, 3.0, 2.0, 4.0], 2, 2), Value::I64(vec![1, 1, 1, 1], None)]
    );
    assert_eq!(
        call(
            "group_agg",
            &[
                u32v(&[0]),
                Value::Integer(1),
                f64v(&[1.0]),
                f64v(&[]),
                boolv(&[]),
                Value::Integer(7)
            ]
        )
        .status,
        STATUS_DOMAIN
    );
}

fn order_args(kinds: &[u32], flags: i64, slots: &[Value], mask: &[u8]) -> Vec<Value> {
    let mut a = vec![u32v(kinds), Value::Integer(flags)];
    for s in 0..4 {
        let (f, i, u) = (f64v(&[]), Value::I64(vec![], None), u32v(&[]));
        let mut slot = [f, i, u];
        if let Some(v) = slots.get(s) {
            let at = match v {
                Value::F64(..) => 0,
                Value::I64(..) => 1,
                _ => 2,
            };
            slot[at] = v.clone();
        }
        a.extend(slot);
    }
    a.push(boolv(mask));
    a
}

#[test]
fn orders_gathers_and_windows() {
    let a = order_args(&[3, 1], 0b0100, &[u32v(&[1, 0, 1, 0]), f64v(&[0.5, 0.1, 0.9, 0.3])], &[]);
    assert_eq!(ok("argsort", &a)[0], u32v(&[3, 1, 2, 0]));
    let a2 = order_args(&[3, 1], 0b0001, &[u32v(&[1, 0, 1, 0]), f64v(&[0.5, 0.1, 0.9, 0.3])], &[]);
    assert_eq!(ok("argsort", &a2)[0], u32v(&[0, 2, 1, 3]));
    let mut t = a.clone();
    t.push(Value::Integer(2));
    assert_eq!(ok("topk", &t)[0], u32v(&[3, 1]));
    assert_eq!(call("argsort", &order_args(&[4], 0, &[], &[])).status, STATUS_DOMAIN);
    let v = ok("gather_f64", &[Value::F64(vec![1.5, 2.5], Some(vec![0b01])), u32v(&[1, 0, 0])]);
    assert_eq!(v, [f64v(&[0.0, 1.5, 1.5]), boolv(&[0, 1, 1])]);
    assert_eq!(
        ok("gather_i64", &[Value::I64(vec![4, 5], None), u32v(&[1])])[0],
        Value::I64(vec![5], None)
    );
    assert_eq!(ok("gather_u32", &[u32v(&[4, 5]), u32v(&[0])])[0], u32v(&[4]));
    let block = Value::Matrix(vec![1.0, 2.0, 10.0, 20.0, 100.0, 200.0], 3, 2);
    assert_eq!(
        ok("matrix_group_sum", &[block, u32v(&[1, 0, 1]), Value::Integer(2)])[0],
        Value::Matrix(vec![10.0, 20.0, 101.0, 202.0], 2, 2)
    );
    let x = f64v(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        ok("cumulate", &[x.clone(), Value::Integer(0), u32v(&[]), u32v(&[])])[0],
        f64v(&[1.0, 3.0, 6.0, 10.0])
    );
    let v = ok(
        "rolling",
        &[x.clone(), Value::Integer(2), Value::Integer(3), u32v(&[]), u32v(&[3, 2, 1, 0])],
    );
    assert_eq!(v[0], f64v(&[1.5, 2.5, 3.5, 4.0]));
    let v = ok(
        "lag_diff",
        &[x.clone(), Value::Integer(1), Value::Boolean(true), u32v(&[0, 1, 0, 1]), u32v(&[])],
    );
    assert_eq!(v, [f64v(&[0.0, 0.0, 2.0, 2.0]), boolv(&[0, 0, 1, 1])]);
    let v = ok(
        "rank",
        &[f64v(&[3.0, 1.0, 3.0]), Value::Boolean(false), Value::Integer(4), u32v(&[])],
    );
    assert_eq!(v[0], f64v(&[2.5, 1.0, 2.5]));
    assert_eq!(
        call("rolling", &[x, Value::Integer(5), Value::Integer(0), u32v(&[]), u32v(&[])]).status,
        STATUS_DOMAIN
    );
}

#[test]
fn codes_that_may_not_be_missing_are_refused() {
    let holey = Value::U32(vec![0, 1], Some(vec![0b01]));
    let r = call("gather_f64", &[f64v(&[1.0, 2.0]), holey.clone()]);
    assert_eq!(
        (r.status, r.message.as_str()),
        (STATUS_DOMAIN, "index may not have a missing value: row 1 is missing")
    );
    let r = call("mask_in", &[u32v(&[0, 1]), holey.clone()]);
    assert_eq!(r.message, "wanted may not have a missing value: row 1 is missing");
    let r = call("cumulate", &[f64v(&[1.0, 2.0]), Value::Integer(0), u32v(&[]), holey.clone()]);
    assert_eq!(r.message, "order may not have a missing value: row 1 is missing");
    let e = u32v(&[]);
    let r = call("key_combine", &[u32v(&[0]), u32v(&[0]), e.clone(), e.clone(), holey.clone()]);
    assert_eq!(r.message, "sizes may not have a missing value: row 1 is missing");
    let mut a = order_args(&[1, 1], 0, &[f64v(&[1.0]), f64v(&[2.0])], &[]);
    a[0] = Value::U32(vec![1, 1], Some(vec![0b10]));
    assert_eq!(call("argsort", &a).message, "kinds may not have a missing value: row 0 is missing");
    // a bitmap with every row present is no hole
    assert_eq!(
        call("gather_f64", &[f64v(&[1.0, 2.0]), Value::U32(vec![1], Some(vec![0b1]))]).status,
        STATUS_OK
    );
}

/// The 24 key slots of a join (left then right): each side's keys go into the array of their kind in slot s.
fn join_slots(left: &[Value], right: &[Value]) -> Vec<Value> {
    let mut a = Vec::new();
    for side in [left, right] {
        for s in 0..4 {
            let mut slot = [f64v(&[]), Value::I64(vec![], None), u32v(&[])];
            if let Some(v) = side.get(s) {
                let at = match v {
                    Value::F64(..) => 0,
                    Value::I64(..) => 1,
                    _ => 2,
                };
                slot[at] = v.clone();
            }
            a.extend(slot);
        }
    }
    a
}

fn kinds_of(keys: &[Value]) -> Value {
    u32v(&keys
        .iter()
        .map(|v| match v {
            Value::F64(..) => 1,
            Value::I64(..) => 2,
            _ => 3,
        })
        .collect::<Vec<_>>())
}

fn join_args(how: i64, cap: i64, left: &[Value], right: &[Value]) -> Vec<Value> {
    let mut a = vec![Value::Integer(how), Value::Integer(cap), kinds_of(left), kinds_of(right)];
    a.extend(join_slots(left, right));
    a
}

fn asof_args(left_on: Value, right_on: Value, tolerance: f64, left: &[Value], right: &[Value]) -> Vec<Value> {
    let on = |v: Value| match v {
        Value::I64(..) => vec![Value::Integer(2), f64v(&[]), v],
        _ => vec![Value::Integer(1), v, Value::I64(vec![], None)],
    };
    let mut a = on(left_on);
    a.extend(on(right_on));
    a.push(Value::Number(tolerance));
    a.push(kinds_of(left));
    a.push(kinds_of(right));
    a.extend(join_slots(left, right));
    a
}

#[test]
fn joins_answer_the_kernel_pairs() {
    use drishti_math_kernel::column::Keys;
    // u32 codes with a missing left key (row 3): inner and left, against the kernel itself
    let lk = Value::U32(vec![1, 2, 2, 7, 1], Some(vec![0b10111]));
    let rk = u32v(&[2, 1, 2, 9]);
    let v = ok("join_pairs", &join_args(0, 0, &[lk.clone()], &[rk.clone()]));
    let lkeys = [1u32, 2, 2, 7, 1];
    let want = hash_join(
        &[JoinKey::U32(Keys::new(&lkeys, Some(&[0b10111])).unwrap())],
        &[JoinKey::U32(Keys::new(&[2, 1, 2, 9], None).unwrap())],
        JoinHow::Inner,
        MAX_JOIN_PAIRS,
    )
    .unwrap();
    assert_eq!(v[0], u32v(&want.left));
    assert_eq!(v[1], u32v(&want.right));
    assert_eq!(v[0], u32v(&[0, 1, 1, 2, 2, 4]));
    assert_eq!(v[1], u32v(&[1, 0, 2, 0, 2, 1]));
    assert_eq!(v[2], boolv(&[1; 6]));
    let v = ok("join_pairs", &join_args(1, 0, &[lk.clone()], &[rk.clone()]));
    assert_eq!(v[0], u32v(&[0, 1, 1, 2, 2, 3, 4]));
    assert_eq!(v[2], boolv(&[1, 1, 1, 1, 1, 0, 1]));
    // two keys of other kinds: f64 (-0.0 equals 0.0) and i64
    let v = ok(
        "join_pairs",
        &join_args(
            0,
            0,
            &[f64v(&[0.0, 1.5]), Value::I64(vec![5, 6], None)],
            &[f64v(&[1.5, -0.0]), Value::I64(vec![6, 5], None)],
        ),
    );
    assert_eq!((&v[0], &v[1]), (&u32v(&[0, 1]), &u32v(&[1, 0])));
    // the cap: counted before anything is written, refused in words
    let r = call("join_pairs", &join_args(0, 2, &[lk.clone()], &[rk.clone()]));
    assert_eq!((r.status, r.message.as_str()), (STATUS_DOMAIN, "the join gives 6 pairs, above the cap of 2"));
    // the kernel's words for keys of two kinds; the wrapper's for a fifth key and a wrong how
    let r = call("join_pairs", &join_args(0, 0, &[lk.clone()], &[f64v(&[1.0])]));
    assert_eq!(r.message, "key column 0 is u32 on the left and f64 on the right");
    let mut a = join_args(0, 0, &[lk.clone()], &[rk.clone()]);
    a[2] = u32v(&[3, 3, 3, 3, 3]);
    assert_eq!(call("join_pairs", &a).message, "a join takes 1 to 4 key columns a side: 5 on the left");
    assert_eq!(call("join_pairs", &join_args(2, 0, &[lk], &[rk])).message, "how (inner, left) must be 0 to 1: 2");
}

#[test]
fn as_of_joins_answer_one_entry_a_left_row() {
    // by a u32 key; i64 times; tolerance 5
    let v = ok(
        "join_asof",
        &asof_args(
            Value::I64(vec![10, 20, 30, 40], None),
            Value::I64(vec![8, 12, 19, 39], None),
            5.0,
            &[u32v(&[0, 1, 0, 1])],
            &[u32v(&[0, 0, 1, 0])],
        ),
    );
    // row 0 (key 0, t 10) -> right 0 (t 8); row 1 (key 1, t 20) -> right 2 (t 19); row 2 (key 0, t 30) -> right 1 (t 12) is 18 away;
    // row 3 (key 1, t 40) -> right 2 (t 19) is 21 away
    assert_eq!(v[0], u32v(&[0, 2, 0, 0]));
    assert_eq!(v[1], boolv(&[1, 1, 0, 0]));
    // no by keys, f64 times, no tolerance
    let v = ok(
        "join_asof",
        &asof_args(f64v(&[1.0, 2.5, 9.0]), f64v(&[2.0, 3.0]), f64::INFINITY, &[], &[]),
    );
    assert_eq!((&v[0], &v[1]), (&u32v(&[0, 0, 1]), &boolv(&[0, 1, 1])));
    // Java's words, with the on column named 'on' for the caller to replace
    let r = call(
        "join_asof",
        &asof_args(f64v(&[2.0, 1.0]), f64v(&[1.0]), f64::INFINITY, &[], &[]),
    );
    assert_eq!(
        (r.status, r.message.as_str()),
        (STATUS_DOMAIN, "join_asof needs the left side sorted ascending by 'on' (row 1 is lower than the row before)")
    );
    let r = call(
        "join_asof",
        &asof_args(f64v(&[1.0]), Value::I64(vec![1], None), f64::INFINITY, &[], &[]),
    );
    assert_eq!(r.message, "join_asof 'on' column 'on' must be a number of the same type on both sides");
}
