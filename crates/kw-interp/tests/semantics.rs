//! Von Hand gerechnete Faelle; der breite Vergleich laeuft ueber `kw fuzz` gegen PyTorch.
#![allow(clippy::unwrap_used)]

use kw_interp::{Bound, InterpError, Tensor, bounds, eval, eval_outputs};
use kw_ir::{DType, Graph, Scalar, Ty, parse};

fn f(dims: &[u64], xs: &[f32]) -> Tensor {
    let data = xs.iter().map(|&x| Scalar::f32(x)).collect();
    Tensor::new(Ty::new(DType::F32, dims), data).unwrap()
}

fn i(xs: &[i32]) -> Tensor {
    let data = xs.iter().map(|&x| Scalar::I32(x)).collect();
    Tensor::new(Ty::new(DType::I32, [xs.len() as u64]), data).unwrap()
}

fn run(text: &str, inputs: &[Tensor]) -> Tensor {
    eval_outputs(&parse(text).unwrap(), inputs)
        .unwrap()
        .remove(0)
}

fn floats(t: &Tensor) -> Vec<f64> {
    t.data().iter().map(|s| s.as_float().unwrap()).collect()
}

fn last_bounds(g: &Graph, inputs: &[Tensor]) -> Vec<Bound> {
    bounds(g, &eval(g, inputs).unwrap()).unwrap().pop().unwrap()
}

const UNARY: &str = "%0 = input 0 : f32[N]\n%1 = OP %0 : f32[N]\nreturn %1";
const BINARY: &str =
    "%0 = input 0 : f32[N]\n%1 = input 1 : f32[N]\n%2 = OP %0, %1 : f32[N]\nreturn %2";

fn with(t: &str, op: &str, n: usize) -> String {
    t.replace("OP", op).replace('N', &n.to_string())
}

#[test]
fn sums_start_at_positive_zero() {
    let t = "%0 = input 0 : f32[2, N]\n%1 = reduce.sum axes=[1] %0 : f32[2]\nreturn %1";
    let zeros = run(&t.replace('N', "2"), &[f(&[2, 2], &[-0.0; 4])]);
    assert!(zeros.data().iter().all(|&s| s == Scalar::f32(0.0)));
    let empty = run(&t.replace('N', "0"), &[f(&[2, 0], &[])]);
    assert!(empty.data().iter().all(|&s| s == Scalar::f32(0.0)));
}

#[test]
fn max_and_rem_edge_cases() {
    let nan = f32::NAN;
    let a = f(&[4], &[nan, 1.0, -2.0, 3.0]);
    let b = f(&[4], &[1.0, nan, 5.0, -4.0]);
    let r = floats(&run(&with(BINARY, "max", 4), &[a, b]));
    assert!(r[0].is_nan() && r[1].is_nan());
    assert_eq!(r[2..], [5.0, 3.0]);
    let a = f(&[3], &[-7.0, 7.0, 1e38]);
    let b = f(&[3], &[3.0, -3.0, 1e-38]);
    let r = floats(&run(&with(BINARY, "rem", 3), &[a, b]));
    assert_eq!(r[..2], [-1.0, 1.0]);
    assert!(
        r[2] >= 0.0 && r[2] < 1e-38,
        "f32-fmod ergaebe hier NaN: {}",
        r[2]
    );
}

#[test]
fn window_gather_and_conv() {
    let x = f(&[5], &[0.0, 1.0, 2.0, 3.0, 4.0]);
    let w = "%0 = input 0 : f32[5]\n%1 = window axis=0 size=2 stride=1 dilation=3 %0 : f32[2, 2]\nreturn %1";
    assert_eq!(
        floats(&run(w, std::slice::from_ref(&x))),
        [0.0, 3.0, 1.0, 4.0]
    );
    let g = "%0 = input 0 : f32[5]\n%1 = input 1 : i32[3]\n%2 = gather axis=0 %0, %1 : f32[3]\nreturn %2";
    assert_eq!(
        floats(&run(g, &[x.clone(), i(&[4, 0, 4])])),
        [4.0, 0.0, 4.0]
    );
    let bad = eval(&parse(g).unwrap(), &[x, i(&[0, -1, 0])]);
    assert_eq!(
        bad,
        Err(InterpError::IndexOutOfRange {
            index: -1,
            bound: 5
        })
    );
    // Depthwise: zwei Kanaele, je ein 1x2-Kern
    let c = "%0 = input 0 : f32[1, 2, 1, 3]\n%1 = input 1 : f32[2, 1, 1, 2]\n%2 = conv2d stride=[1, 1] dilation=[1, 1] groups=2 %0, %1 : f32[1, 2, 1, 2]\nreturn %2";
    let x = f(&[1, 2, 1, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let w = f(&[2, 1, 1, 2], &[1.0, 10.0, 0.0, 1.0]);
    assert_eq!(floats(&run(c, &[x, w])), [21.0, 32.0, 5.0, 6.0]);
}

#[test]
fn bounds_follow_the_table() {
    // Exakt darstellbar: keine Freiheit. Gerundet: hoechstens 1 ULP je Seite.
    let g = parse(&with(BINARY, "add", 2)).unwrap();
    let b = last_bounds(&g, &[f(&[2], &[1.0, 1.0]), f(&[2], &[2.0, 1e-9])]);
    assert_eq!(b[0], Bound::Exact);
    let eps = f64::from(f32::EPSILON);
    assert!(b[1].admits(Scalar::f32(1.0), Scalar::f32(1.0 + f32::EPSILON)));
    assert!(!b[1].admits(Scalar::f32(1.0), Scalar::f32(1.0 + 2.0 * f32::EPSILON)));
    // Zwei unabhaengig gerundete Werte: Ausloeschung und Pol. sin(x) und cos(x - pi/2) sind
    // verschiedene Knoten, hier genuegen zwei verschieden geformte Kopien von sin(1).
    let two = "%0 = input 0 : f32[1]\n%1 = input 1 : f32[1]\n%2 = sin %0 : f32[1]\n%3 = sin %1 : f32[1]\n%4 = sub %2, %3 : f32[1]\n";
    let x = [f(&[1], &[1.0]), f(&[1], &[1.0])];
    let g = parse(&format!("{two}return %4")).unwrap();
    let Bound::Range(lo, hi) = last_bounds(&g, &x)[0] else {
        unreachable!()
    };
    assert!(lo < 0.0 && hi > 0.0 && hi <= 2.1 * eps, "{lo} {hi}");
    let g = parse(&format!("{two}%5 = recip %4 : f32[1]\nreturn %5")).unwrap();
    assert_eq!(last_bounds(&g, &x), [Bound::Unknown]);
}

/// Derselbe Knoten auf beiden Seiten ist korreliert: das Ergebnis steht fest.
#[test]
fn same_operand_is_decidable() {
    for op in ["sub", "div", "rem", "cmp.eq", "cmp.lt"] {
        let ty = if op.starts_with("cmp") { "bool" } else { "f32" };
        let g = parse(&format!(
            "%0 = input 0 : f32[1]\n%1 = sin %0 : f32[1]\n%2 = {op} %1, %1 : {ty}[1]\nreturn %2"
        ))
        .unwrap();
        assert_eq!(last_bounds(&g, &[f(&[1], &[1.0])]), [Bound::Exact], "{op}");
    }
}

/// Die Schranke fuer Summen muss eine stagnierende f32-Summe ablehnen (D8).
#[test]
fn stagnating_sum_is_rejected() {
    let n = 1 << 25;
    let g = parse(&format!(
        "%0 = input 0 : f32[{n}]\n%1 = reduce.sum axes=[0] %0 : f32[]\nreturn %1"
    ))
    .unwrap();
    let x = f(&[n], &vec![1.0; n as usize]);
    let v = eval(&g, std::slice::from_ref(&x)).unwrap();
    let naive = x
        .data()
        .iter()
        .fold(0f32, |s, x| s + x.as_float().unwrap() as f32);
    assert_eq!(naive, 16_777_216.0);
    let b = bounds(&g, &v).unwrap()[1][0];
    assert!(b.admits(v[1].data()[0], Scalar::f32(n as f32)));
    assert!(!b.admits(v[1].data()[0], Scalar::f32(naive)));
}

#[test]
fn unary_keeps_nan_and_infinity() {
    let x = f(&[3], &[f32::NAN, f32::INFINITY, -1.0]);
    let g = parse(&with(UNARY, "log", 3)).unwrap();
    let r = floats(&eval_outputs(&g, std::slice::from_ref(&x)).unwrap()[0]);
    assert!(r[0].is_nan() && r[1] == f64::INFINITY && r[2].is_nan());
    assert_eq!(last_bounds(&g, &[x]), [Bound::Exact; 3]);
}

/// Fund von `kw fuzz`, Seed 258: 3 * MAX laeuft gerundet ueber, mit FMA nicht. Ein echtes inf im
/// Operanden bleibt dagegen verbindlich.
#[test]
fn product_overflow_inside_matmul_is_implementation_defined() {
    let g = parse("%0 = input 0 : f32[1, 2]\n%1 = input 1 : f32[2, 1]\n%2 = matmul %0, %1 : f32[1, 1]\nreturn %2").unwrap();
    let a = f(&[1, 2], &[1.0, f32::MAX]);
    let b = last_bounds(&g, &[a.clone(), f(&[2, 1], &[f32::NEG_INFINITY, 3.0])]);
    assert_eq!(b, [Bound::Unknown]);
    let b = last_bounds(&g, &[a, f(&[2, 1], &[f32::NEG_INFINITY, 0.5])]);
    assert_eq!(b, [Bound::Exact]);
}

/// Gefunden durch `kw mutants`: eine falsche Referenz darf ihre eigene Schranke nicht aufweiten.
#[test]
fn wrong_reference_value_is_not_absorbed() {
    let g = parse(&with(BINARY, "add", 1)).unwrap();
    let mut v = eval(&g, &[f(&[1], &[1.0]), f(&[1], &[1e-9])]).unwrap();
    let right = v[2].data()[0];
    for wrong in [1.0 + 4.0 * f32::EPSILON, f32::INFINITY, f32::NAN] {
        let wrong = Scalar::f32(wrong);
        v[2] = Tensor::new(v[2].ty().clone(), vec![wrong]).unwrap();
        let b = bounds(&g, &v).unwrap()[2][0];
        assert!(
            !b.admits(wrong, right) && !b.admits(wrong, wrong),
            "{wrong:?}"
        );
    }
}

/// Fund von `kw fuzz`, Seed 87749: 2 ULP zaehlen ab dem gerundeten, nicht ab dem exakten Wert.
#[test]
fn transcendental_bound_counts_from_the_rounded_value() {
    let g = parse(&with(UNARY, "cos", 1)).unwrap();
    let x = f(&[1], &[29.59483]);
    let want = eval(&g, std::slice::from_ref(&x)).unwrap()[1].data()[0];
    let Scalar::F32(bits) = want else {
        unreachable!()
    };
    let b = last_bounds(&g, &[x])[0];
    for (d, ok) in [(-3, false), (-2, true), (2, true), (3, false)] {
        assert_eq!(
            b.admits(want, Scalar::F32(bits.wrapping_add_signed(d))),
            ok,
            "{d}"
        );
    }
    // Weit ueber dem Formatbereich steht inf fest.
    let g = parse(&with(UNARY, "exp", 1)).unwrap();
    assert_eq!(last_bounds(&g, &[f(&[1], &[100.0])]), [Bound::Exact]);
}

#[test]
fn pow_is_monotone_down_to_zero() {
    let g = parse("%0 = input 0 : f32[1]\n%1 = input 1 : f32[1]\n%2 = sin %0 : f32[1]\n%3 = sin %1 : f32[1]\n%4 = sub %2, %3 : f32[1]\n%5 = abs %4 : f32[1]\n%6 = input 2 : f32[1]\n%7 = pow %5, %6 : f32[1]\nreturn %7").unwrap();
    let one = || f(&[1], &[1.0]);
    let b = |y: f32| last_bounds(&g, &[one(), one(), f(&[1], &[y])])[0];
    assert!(matches!(b(0.5), Bound::Range(lo, hi) if lo <= 0.0 && hi > 0.0 && hi < 1e-3));
    assert_eq!(b(-0.5), Bound::Unknown); // Pol
}
