#![allow(clippy::unwrap_used)] // Testhilfen ausserhalb von #[test]

use kw_ir::*;

/// Ein Graph, in dem jede Operation mit jedem Attribut vorkommt.
fn every_op() -> Graph {
    let mut g = Graph::new();
    let x = g.input(Ty::new(DType::F32, [2, 4, 6, 6])).unwrap();
    let w = g.input(Ty::new(DType::F32, [6, 2, 3, 3])).unwrap();
    let i = g.input(Ty::new(DType::I64, [5])).unwrap();
    let mut outs = vec![];
    let mut add = |g: &mut Graph, op| {
        let id = g.add(op).unwrap();
        outs.push(id);
        id
    };
    add(
        &mut g,
        Op::Composite(Composite::Conv2d {
            x,
            w,
            stride: [2, 1],
            dilation: [1, 2],
            groups: 2,
        }),
    );
    add(&mut g, Op::Composite(Composite::MatMul { a: x, b: x }));
    for &u in UnaryOp::ALL {
        if u != UnaryOp::Not {
            add(&mut g, Op::Unary(u, x));
        }
    }
    for &b in BinaryOp::ALL {
        if !matches!(b, BinaryOp::And | BinaryOp::Or) {
            add(&mut g, Op::Binary(b, x, x));
        }
    }
    let mut c = x;
    for &o in CmpOp::ALL {
        c = add(&mut g, Op::Compare(o, x, x));
    }
    add(&mut g, Op::Unary(UnaryOp::Not, c));
    add(&mut g, Op::Binary(BinaryOp::And, c, c));
    add(&mut g, Op::Binary(BinaryOp::Or, c, c));
    add(
        &mut g,
        Op::Select {
            cond: c,
            t: x,
            f: x,
        },
    );
    for d in DType::ALL {
        add(&mut g, Op::Cast(d, x));
    }
    for &op in ReduceOp::ALL {
        let axes = [1, 3].into();
        add(&mut g, Op::Reduce { op, axes, x });
    }
    let views = [
        ViewOp::Reshape(Shape::new([8, 36])),
        ViewOp::Permute([3, 1, 0, 2].into()),
        ViewOp::Expand(Shape::new([2, 4, 6, 6])),
        ViewOp::Pad {
            lo: [0, 1, 0, 2].into(),
            hi: [1, 0, 0, 0].into(),
            value: Scalar::F32(0x7fc0_1234),
        },
        ViewOp::Slice {
            start: [0, 1, 0, 5].into(),
            len: [2, 2, 0, 1].into(),
            step: [1, 2, 1, 9].into(),
        },
        ViewOp::Window {
            axis: 2,
            size: 2,
            stride: 3,
            dilation: 2,
        },
    ];
    for v in views {
        add(&mut g, Op::View(v, x));
    }
    add(
        &mut g,
        Op::Gather {
            data: x,
            axis: 1,
            index: i,
        },
    );
    g.set_outputs(outs).unwrap();
    g
}

#[test]
fn round_trip_every_op() {
    let g = every_op();
    verify(&g).unwrap();
    let text = g.to_string();
    let back = parse(&text).unwrap();
    assert_eq!(back, g, "{text}");
    assert_eq!(back.to_string(), text);
}

#[test]
fn scalars_round_trip_by_bits() {
    for b in 0..=u16::MAX {
        for s in [Scalar::F16(b), Scalar::BF16(b)] {
            assert_eq!(parse_scalar(s.dtype(), &format_scalar(s)), Some(s));
        }
    }
    let mut x = 7u32;
    for _ in 0..200_000 {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let s = Scalar::F32(x);
        assert_eq!(parse_scalar(DType::F32, &format_scalar(s)), Some(s));
    }
    for s in [
        Scalar::I64(i64::MIN),
        Scalar::I32(-1),
        Scalar::Bool(true),
        Scalar::f32(-0.0),
        Scalar::f32(f32::NEG_INFINITY),
    ] {
        assert_eq!(parse_scalar(s.dtype(), &format_scalar(s)), Some(s));
    }
}

#[test]
fn hash_consing_keeps_signed_zeros_apart() {
    let mut g = Graph::new();
    let a = g.add(Op::Const(Scalar::f32(0.0))).unwrap();
    let b = g.add(Op::Const(Scalar::f32(-0.0))).unwrap();
    assert_ne!(a, b);
    assert_eq!(a, g.add(Op::Const(Scalar::f32(0.0))).unwrap());
}

#[test]
fn syntax_errors_name_the_line() {
    let cases = [
        ("%0 = input 0 : f32[2]\n%1 = frob %0 : f32[2]\nreturn %1", 2),
        ("%0 = input 0 : f32[2]\n%2 = neg %0 : f32[2]\nreturn %2", 2),
        ("%0 = input 0 : f99[2]\nreturn %0", 1),
        ("%0 = input 0 : f32[2]\n%1 = add %0 : f32[2]\nreturn %1", 2),
        ("%0 = input 0 : f32[2]", 1),
        ("%0 = input 0 : f32[2]\nreturn %0\n%1 = neg %0 : f32[2]", 3),
        ("%0 = const 3000000000 : i32[]\nreturn %0", 1),
        (
            "%0 = input 0 : f32[2]\n%1 = reduce.sum %0 : f32[]\nreturn %1",
            2,
        ),
    ];
    for (t, line) in cases {
        assert_eq!(parse(t).unwrap_err().line, line, "{t}");
    }
}

#[test]
fn lowering_preserves_the_type() {
    let g = every_op();
    for n in g.nodes() {
        if let Op::Composite(c) = &n.op {
            let mut h = g.clone();
            let id = lower_composite(&mut h, c).unwrap();
            assert_eq!(h.ty(id), &n.ty);
            h.set_outputs(vec![id]).unwrap();
            verify(&h).unwrap();
        }
    }
}
