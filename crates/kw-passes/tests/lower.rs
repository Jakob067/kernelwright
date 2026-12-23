//! Struktur und Sonderfaelle der Absenkung. Ob die Werte stimmen, prueft im Grossen
//! `kw fuzz --against loops`.
#![allow(clippy::unwrap_used)]

use kw_interp::{Platform, Tensor, bounds, eval, run_program};
use kw_ir::loops::{
    Exec, Kernel, Program, ProgramError, Slot, Stmt, verify_kernel, verify_program,
};
use kw_ir::{DType, Graph, Scalar, Ty, parse, verify};
use kw_passes::{LowerError, Options, estimate, lower, lower_fixed};

const SEQUENTIAL: Options = Options::NONE;

fn graph(text: &str) -> Graph {
    let g = parse(text).unwrap();
    verify(&g).unwrap();
    g
}

fn program(text: &str) -> Program {
    lower(&graph(text), SEQUENTIAL).unwrap()
}

fn slots(p: &Program) -> Vec<Slot> {
    p.buffers.iter().map(|b| b.slot).collect()
}

/// Rechnet alle Varianten der Absenkung und vergleicht mit dem Graph-Interpreter.
fn agrees(g: &Graph, inputs: &[Tensor]) {
    let values = eval(g, inputs).unwrap();
    let allowed = bounds(g, &values, Platform::TorchCpu).unwrap();
    for skip in ["all", "fuse,tiles", "fuse", "tiles", "layout", ""] {
        let options = Options::without(skip.split_terminator(',')).unwrap();
        let p = lower(g, options).unwrap();
        let got = run_program(&p, inputs).unwrap();
        for (t, o) in got.iter().zip(g.outputs()) {
            let want = values[o.index()].data();
            for (i, (w, v)) in want.iter().zip(t.data()).enumerate() {
                let b = allowed[o.index()][i];
                assert!(b.admits(*w, *v), "Element {i}: {w:?} {v:?} {b:?}");
            }
        }
    }
}

fn floats(dims: &[u64], f: impl Fn(usize) -> f32) -> Tensor {
    let ty = Ty::new(DType::F32, dims);
    let n = ty.shape.numel() as usize;
    Tensor::new(ty, (0..n).map(|i| Scalar::f32(f(i))).collect()).unwrap()
}

#[test]
fn matmul_is_one_kernel_without_a_product_buffer() {
    let p = program(
        "%0 = input 0 : f32[8, 16]\n%1 = input 1 : f32[16, 4]\n\
         %2 = matmul %0, %1 : f32[8, 4]\nreturn %2",
    );
    assert_eq!(slots(&p), [Slot::Input(0), Slot::Input(1), Slot::Output(0)]);
    assert_eq!(
        p.kernels[0].to_string(),
        "\
kernel {
  m0 = buffer f32[128]
  m1 = buffer f32[64]
  m2 = buffer mut f32[32]
  a0 = reduce.sum f32
  for i0 in 0..8 seq {
    for i1 in 0..4 seq {
      for i2 in 0..16 seq carries a0 {
        %0 = load m0[i0*16 + i2] : f32
        %1 = load m1[i1 + i2*4] : f32
        %2 = mul %0, %1 : f32
        a0 <- %2
      }
      %3 = read a0 : f32
      m2[i0*4 + i1] <- %3
    }
  }
}
"
    );
}

#[test]
fn outputs_share_a_buffer_only_through_reshape() {
    let p = program(
        "%0 = input 0 : f32[2, 3]\n%1 = exp %0 : f32[2, 3]\n%2 = reshape %1 : f32[6]\n\
         %3 = permute perm=[1, 0] %1 : f32[3, 2]\n%4 = const 2.0 : f32[]\n%5 = sin %0 : f32[2, 3]\n\
         return %2, %1, %3, %0, %4",
    );
    // %2 liegt im Puffer von %1; Wiederholung, Permutation, Eingabe und Konstante sind Kopien.
    // %5 wird nicht gelesen und nicht gerechnet.
    let want: Vec<_> = [Slot::Input(0)]
        .into_iter()
        .chain((0..5).map(Slot::Output))
        .collect();
    assert_eq!(slots(&p), want);
    let args: Vec<_> = p.launches.iter().map(|l| l.args.clone()).collect();
    assert_eq!(
        args,
        [vec![0, 1], vec![1, 2], vec![1, 3], vec![0, 4], vec![5]]
    );
}

#[test]
fn equal_kernels_are_compiled_once() {
    let p = program(
        "%0 = input 0 : f32[4]\n%1 = exp %0 : f32[4]\n%2 = exp %1 : f32[4]\n\
         %3 = exp %2 : f32[4]\nreturn %3",
    );
    assert_eq!((p.kernels.len(), p.launches.len()), (1, 3));
}

#[test]
fn empty_tensors_need_no_kernel_but_empty_sums_are_zero() {
    let g = graph(
        "%0 = input 0 : f32[0, 3]\n%1 = exp %0 : f32[0, 3]\n%2 = reduce.sum axes=[0] %0 : f32[3]\n\
         %3 = pad lo=[1, 0] hi=[1, 0] value=-0.5 %0 : f32[2, 3]\nreturn %1, %2, %3",
    );
    let p = lower(&g, SEQUENTIAL).unwrap();
    assert_eq!(p.launches.len(), 2);
    let out = run_program(&p, &[floats(&[0, 3], |_| 0.0)]).unwrap();
    assert!(out[0].data().is_empty());
    assert_eq!(out[1].data(), [Scalar::f32(0.0); 3]);
    assert_eq!(out[2].data(), [Scalar::f32(-0.5); 6]);
}

/// 0 + x ist nicht x: aus -0.0 wird +0.0, auch wenn nur ueber Einsen summiert wird.
#[test]
fn sum_over_unit_axes_clears_the_sign_of_zero() {
    let g = graph("%0 = input 0 : f32[1, 2]\n%1 = reduce.sum axes=[0] %0 : f32[2]\nreturn %1");
    let p = lower(&g, SEQUENTIAL).unwrap();
    let out = run_program(&p, &[floats(&[1, 2], |_| -0.0)]).unwrap();
    assert_eq!(out[0].data(), [Scalar::f32(0.0); 2]);
}

/// D8 erlaubt min(n - 1, 4*Wurzel(n)) Rundungen. Gleiche Werte sind der unguenstige Fall: die
/// Zwischensumme waechst, und jede Rundung geht in dieselbe Richtung.
#[test]
fn long_sums_of_equal_values_stay_within_the_bound() {
    for n in [17, 18, 255, 256, 1000, 4097, 1 << 17, (1 << 20) + 3] {
        let g = graph(&format!(
            "%0 = input 0 : f32[{n}]\n%1 = reduce.sum axes=[0] %0 : f32[]\nreturn %1"
        ));
        agrees(&g, &[floats(&[n], |_| 0.1)]);
    }
}

/// Groesste Zahl von Rundungen, die ein Summand durchlaeuft: je Akkumulator eine Addition pro
/// Durchlauf, die erste (0 + x) ist exakt. Spuren vereinigt ein Baum.
fn depth(k: &Kernel, body: &[Stmt]) -> i64 {
    body.iter()
        .map(|s| match s {
            Stmt::Loop {
                var,
                exec,
                carries,
                body,
            } if !carries.is_empty() => {
                let n = k.vars[var.index()] as u64;
                let own = match exec {
                    Exec::Lane => n.next_power_of_two().ilog2().into(),
                    _ => n as i64 - 1,
                };
                own + depth(k, body)
            }
            Stmt::Loop { body, .. } | Stmt::Let { body, .. } => depth(k, body),
            _ => 0,
        })
        .sum()
}

#[test]
fn summation_depth_meets_the_tolerance() {
    let shapes = (2..2000)
        .chain([4095, 4096, 4097, 1 << 20, (1 << 21) - 1, 1 << 30])
        .map(|n| vec![n])
        .chain([
            vec![16, 16],
            vec![2; 10],
            vec![17, 2],
            vec![100, 3, 40],
            vec![16; 5],
        ]);
    for dims in shapes {
        let axes: Vec<_> = (0..dims.len()).collect();
        let g = graph(&format!(
            "%0 = input 0 : f32{dims:?}\n%1 = reduce.sum axes={axes:?} %0 : f32[]\nreturn %1"
        ));
        let n: u64 = dims.iter().product();
        for options in [SEQUENTIAL, Options::default()] {
            let p = lower(&g, options).unwrap();
            let d = depth(&p.kernels[0], &p.kernels[0].body);
            let allowed = (n as f64 - 1.0).min(4.0 * (n as f64).sqrt());
            assert!(d as f64 <= allowed, "{dims:?}: {d} > {allowed}");
        }
    }
}

#[test]
fn schedule_covers_the_iteration_space() {
    for n in [1, 2, 255, 256, 257, 512, 1000] {
        let g = graph(&format!(
            "%0 = input 0 : f32[{n}, 3]\n%1 = permute perm=[1, 0] %0 : f32[3, {n}]\n\
             %2 = exp %1 : f32[3, {n}]\nreturn %2"
        ));
        agrees(&g, &[floats(&[n, 3], |i| i as f32 * 0.01)]);
        let k = &lower(&g, Options::default()).unwrap().kernels[0];
        let grid = k.grid();
        assert!(grid.threads[0] <= 256);
        assert!(grid.groups[0] * grid.threads[0] >= 3 * n);
        assert!((grid.groups[0] - 1) * grid.threads[0] < 3 * n);
    }
}

/// Elementweise Kernel brauchen nach dem Zusammenfassen der Schleifen keine Division mehr.
#[test]
fn collapsed_elementwise_kernels_have_linear_indices() {
    let p = lower(
        &graph("%0 = input 0 : f32[7, 11, 13]\n%1 = exp %0 : f32[7, 11, 13]\nreturn %1"),
        Options::default(),
    )
    .unwrap();
    let text = p.kernels[0].to_string();
    assert!(
        text.contains("load m0[i2]") && text.contains("m1[i2] <-"),
        "{text}"
    );
    assert!(!text.contains("div("), "{text}");
}

/// Reduktionen entlang des Speichers laufen auf den 32 Spuren einer SIMD-Gruppe, quer dazu rechnet
/// jeder Thread ein Ergebnis.
#[test]
fn reductions_use_lanes_only_along_memory() {
    for (n, axis, lanes) in [(9, 1, true), (32, 1, true), (100, 1, true), (100, 0, false)] {
        let g = graph(&format!(
            "%0 = input 0 : f32[{n}, {n}]\n%1 = reduce.sum axes=[{axis}] %0 : f32[{n}]\n\
             %2 = reduce.max axes=[0] %1 : f32[]\nreturn %1, %2"
        ));
        agrees(&g, &[floats(&[n, n], |i| (i as f32).sin())]);
        let p = lower(&g, Options::default()).unwrap();
        assert_eq!(
            p.kernels[p.launches[0].kernel].uses_simd(),
            lanes,
            "{n} {axis}"
        );
        p.kernels.iter().for_each(|k| verify_kernel(k).unwrap());
    }
}

/// Regression: die Zeilen von %1 haben im Puffer von %0 keinen Schritt.
#[test]
fn repeated_operands_are_not_tiled() {
    let g = graph(
        "%0 = input 0 : f32[1, 2]\n%1 = expand %0 : f32[2, 2]\n%2 = input 1 : f32[2, 1]\n\
         %3 = matmul %1, %2 : f32[2, 1]\nreturn %3",
    );
    agrees(
        &g,
        &[
            floats(&[1, 2], |i| i as f32),
            floats(&[2, 1], |i| 3.0 - i as f32),
        ],
    );
}

/// Matmul und Conv werden Kacheln, auch mit Rand, Stapel, Gruppen, Schrittweite und Achsen der
/// Laenge 1; jede Kachel gehoert einer SIMD-Gruppe.
#[test]
fn contractions_become_tiles() {
    for (shapes, op, tiled) in [
        (["20, 7", "7, 33"], "matmul %0, %1 : f32[20, 33]", true),
        (
            ["3, 17, 5", "3, 5, 9"],
            "matmul %0, %1 : f32[3, 17, 9]",
            true,
        ),
        (["1, 5", "5, 40"], "matmul %0, %1 : f32[1, 40]", true),
        (["4, 1", "1, 4"], "matmul %0, %1 : f32[4, 4]", true),
        (
            ["2, 8, 9, 9", "8, 1, 3, 3"],
            "conv2d stride=[1, 1] dilation=[1, 1] groups=8 %0, %1 : f32[2, 8, 7, 7]",
            true,
        ),
        (
            ["2, 3, 9, 8", "5, 3, 3, 3"],
            "conv2d stride=[2, 1] dilation=[1, 2] groups=1 %0, %1 : f32[2, 5, 4, 4]",
            true,
        ),
    ] {
        let [a, b] = shapes;
        let g = graph(&format!(
            "%0 = input 0 : f32[{a}]\n%1 = input 1 : f32[{b}]\n%2 = {op}\nreturn %2"
        ));
        let dims = |s: &str| {
            s.split(", ")
                .map(|d| d.parse().unwrap())
                .collect::<Vec<u64>>()
        };
        let inputs = [
            floats(&dims(a), |i| (i as f32).sin()),
            floats(&dims(b), |i| (i as f32).cos()),
        ];
        agrees(&g, &inputs);
        let p = lower(&g, Options::default()).unwrap();
        let text = p.kernels[p.launches[p.launches.len() - 1].kernel].to_string();
        assert_eq!(text.contains("tile a0"), tiled, "{op}\n{text}");
    }
}

#[test]
fn impossible_graphs_are_typed_errors() {
    let big = "%0 = input 0 : f32[1048576, 1]\n\
               %1 = expand %0 : f32[1048576, 2097152]\nreturn %1";
    let e = lower(&graph(big), SEQUENTIAL).unwrap_err();
    assert_eq!(e, LowerError::TooLarge(1 << 41));
    let empty = "%0 = input 0 : f32[0, 2]\n%1 = input 1 : i64[3]\n\
                 %2 = gather axis=0 %0, %1 : f32[3, 2]\nreturn %2";
    let e = lower(&graph(empty), SEQUENTIAL).unwrap_err();
    assert!(matches!(e, LowerError::GatherFromEmpty(_)), "{e}");
}

/// Kernelstarts mit und ohne Fusion.
fn launches(text: &str) -> [usize; 2] {
    let unfused = Options::without(["fuse"]).unwrap();
    [unfused, Options::default()].map(|o| lower(&graph(text), o).unwrap().launches.len())
}

/// Die drei Arten aus dem Auftrag: elementweise in elementweise, elementweise in Reduktion,
/// Reduktion in elementweise. Softmax enthaelt alle.
#[test]
fn softmax_is_one_kernel() {
    let softmax = "%0 = input 0 : f32[4096, 256]\n%1 = reduce.max axes=[1] %0 : f32[4096]\n\
         %2 = reshape %1 : f32[4096, 1]\n%3 = expand %2 : f32[4096, 256]\n\
         %4 = sub %0, %3 : f32[4096, 256]\n%5 = exp %4 : f32[4096, 256]\n\
         %6 = reduce.sum axes=[1] %5 : f32[4096]\n%7 = reshape %6 : f32[4096, 1]\n\
         %8 = expand %7 : f32[4096, 256]\n%9 = div %5, %8 : f32[4096, 256]\nreturn %9";
    assert_eq!(launches(softmax), [5, 1]);
    let small = softmax.replace("4096", "3").replace("256", "70");
    agrees(&graph(&small), &[floats(&[3, 70], |i| (i as f32).sin())]);
}

/// Bias, Normalisierung und Aktivierung laufen auf den Elementen der Kachel. Ein zweites
/// Matrixprodukt bekommt einen eigenen Kernel, ebenso ein Produkt vor dem Matmul.
#[test]
fn tiles_take_their_epilogue_but_no_second_product() {
    let mlp = "%0 = input 0 : f32[64, 128]\n%1 = input 1 : f32[128, 128]\n\
         %2 = input 2 : f32[128]\n%3 = matmul %0, %1 : f32[64, 128]\n\
         %4 = reshape %2 : f32[1, 128]\n%5 = expand %4 : f32[64, 128]\n\
         %6 = add %3, %5 : f32[64, 128]\n%7 = const 0.0 : f32[]\n%8 = reshape %7 : f32[1, 1]\n\
         %9 = expand %8 : f32[64, 128]\n%10 = max %6, %9 : f32[64, 128]\n\
         %11 = matmul %10, %1 : f32[64, 128]\nreturn %11";
    assert_eq!(launches(mlp), [4, 2]);
    let p = lower(&graph(mlp), Options::default()).unwrap();
    for k in &p.kernels {
        assert!(k.to_string().contains("tile a0"), "{k}");
    }
    let small = mlp.replace("128", "5").replace("64", "3");
    let inputs = [
        floats(&[3, 5], |i| (i as f32).sin()),
        floats(&[5, 5], |i| (i as f32).cos()),
        floats(&[5], |i| i as f32 - 2.0),
    ];
    agrees(&graph(&small), &inputs);
}

/// Fusionsgrenze Doppelarbeit: Teures wird je Zeile gerechnet statt je Paar, Billiges geht im
/// Speicherzugriff unter.
#[test]
fn expensive_values_are_not_recomputed_per_copy() {
    let text = |op: &str| {
        let chain = (1..=8).map(|i| format!("%{i} = {op} %{} : f32[4096]\n", i - 1));
        format!(
            "%0 = input 0 : f32[4096]\n{}%9 = reshape %8 : f32[1, 4096]\n\
             %10 = expand %9 : f32[4096, 4096]\n%11 = input 1 : f32[4096, 4096]\n\
             %12 = add %10, %11 : f32[4096, 4096]\nreturn %12",
            chain.collect::<String>()
        )
    };
    assert_eq!(launches(&text("tanh")), [9, 2]);
    assert_eq!(launches(&text("neg")), [9, 1]);
}

/// Eine Ausgabe behaelt ihren Puffer, auch wenn ein anderer Kernel sie weiterverwendet.
#[test]
fn outputs_survive_fusion() {
    let g = graph(
        "%0 = input 0 : f32[7]\n%1 = exp %0 : f32[7]\n%2 = neg %1 : f32[7]\n\
         %3 = reduce.sum axes=[0] %2 : f32[]\nreturn %1, %3, %1",
    );
    let p = lower(&g, Options::default()).unwrap();
    assert_eq!(
        slots(&p)
            .iter()
            .filter(|s| matches!(s, Slot::Temp { .. }))
            .count(),
        0
    );
    agrees(&g, &[floats(&[7], |i| i as f32 * 0.3)]);
}

/// Kette aus Matmuls: jedes Zwischenergebnis lebt nur bis zum naechsten Start, zwei Plaetze reichen.
fn chain(n: usize) -> Graph {
    let mut text = "%0 = input 0 : f32[8, 8]\n".to_owned();
    for i in 1..=n {
        text += &format!("%{i} = matmul %{}, %0 : f32[8, 8]\n", i - 1);
    }
    graph(&(text + &format!("return %{n}")))
}

#[test]
fn temporaries_with_disjoint_lifetimes_share_memory() {
    let bytes = |skip: &[&str]| {
        let options = Options::without(skip.iter().copied()).unwrap();
        lower(&chain(9), options).unwrap().temp_bytes()
    };
    let apart = bytes(&["fuse", "reuse"]);
    assert_eq!((apart, bytes(&["fuse"])), (8 * 256, 2 * 256));
    agrees(&chain(5), &[floats(&[8, 8], |i| (i as f32).sin() * 0.3)]);
}

/// Der Verifier rechnet die Lebensdauern selbst nach.
#[test]
fn overlapping_live_buffers_are_rejected() {
    let good = lower(&chain(5), Options::without(["fuse"]).unwrap()).unwrap();
    verify_program(&good).unwrap();
    let temps: Vec<usize> = (0..good.buffers.len())
        .filter(|&b| matches!(good.buffers[b].slot, Slot::Temp { .. }))
        .collect();
    let mut found = 0;
    for &a in &temps {
        for &b in temps.iter().filter(|&&b| b != a) {
            let mut bad = good.clone();
            bad.buffers[a].slot = bad.buffers[b].slot;
            let error = verify_program(&bad).is_err();
            assert_eq!(error, lifetimes_collide(&bad), "{a} auf {b}");
            found += usize::from(error);
        }
    }
    assert!(found > 0);
    let mut bad = good.clone();
    bad.buffers[temps[0]].fill = Some(Scalar::f32(0.0));
    assert!(matches!(
        verify_program(&bad),
        Err(ProgramError::Overlap { .. })
    ));
}

/// Unabhaengige Rechnung: leben zwei Puffer mit gemeinsamem Speicher gleichzeitig?
fn lifetimes_collide(p: &Program) -> bool {
    let life = |b: usize| {
        let mut uses = (0..p.launches.len()).filter(|&i| p.launches[i].args.contains(&b));
        let from = uses.next().unwrap();
        (from, uses.next_back().unwrap_or(from))
    };
    let place = |b: usize| match p.buffers[b].slot {
        Slot::Temp { offset } => Some((offset, offset + p.buffers[b].bytes())),
        _ => None,
    };
    let meet = |a: (usize, usize), b: (usize, usize)| a.0 <= b.1 && b.0 <= a.1;
    (0..p.buffers.len()).any(|a| {
        (0..a).any(|b| match (place(a), place(b)) {
            (Some(x), Some(y)) => x.0 < y.1 && y.0 < x.1 && meet(life(a), life(b)),
            _ => false,
        })
    })
}

/// Ein Tensor, den zwei Faltungen mit verschiedenem Rand und zwei andere Knoten lesen, dazu eine 1x1-
/// und eine Gruppenfaltung. Er liegt einmal im Speicher, mit dem groessten Rand, und keine Kachel
/// fragt den Rand ab.
/// Fund an GPT-2: das zweite Produkt las durch die Umsortierung der Koepfe und fiel auf Schleifen zurueck.
#[test]
fn a_product_writes_the_order_the_next_one_reads() {
    let g = graph(
        "%0 = input 0 : f32[12, 128, 128]
%1 = input 1 : f32[12, 128, 64]
%2 = input 2 : f32[768, 768]
%3 = matmul %0, %1 : f32[12, 128, 64]
%4 = permute perm=[1, 0, 2] %3 : f32[128, 12, 64]
%5 = reshape %4 : f32[128, 768]
%6 = matmul %5, %2 : f32[128, 768]
return %6",
    );
    let p = lower(&g, Options::default()).unwrap();
    let tiled = |k: &Kernel| k.to_string().contains("tile");
    assert_eq!(p.kernels.iter().map(tiled).collect::<Vec<_>>(), [true; 2]);
    assert_eq!(p.launches.len(), 2);
}

#[test]
fn convolution_inputs_are_stored_once_with_their_margin() {
    let conv = "dilation=[1, 1] groups";
    let g = graph(&format!(
        "%0 = input 0 : f32[2, 4, 6, 5]\n%1 = input 1 : f32[3, 4, 3, 3]\n\
         %2 = input 2 : f32[3, 4, 1, 1]\n%3 = input 3 : f32[4, 2, 3, 3]\n\
         %4 = exp %0 : f32[2, 4, 6, 5]\n\
         %5 = pad lo=[0, 0, 1, 1] hi=[0, 0, 1, 1] value=0.0 %4 : f32[2, 4, 8, 7]\n\
         %6 = conv2d stride=[1, 1] {conv}=1 %5, %1 : f32[2, 3, 6, 5]\n\
         %7 = conv2d stride=[1, 1] {conv}=1 %4, %2 : f32[2, 3, 6, 5]\n\
         %8 = pad lo=[0, 0, 0, 2] hi=[0, 0, 1, 0] value=0.0 %4 : f32[2, 4, 7, 7]\n\
         %9 = conv2d stride=[2, 1] {conv}=2 %8, %3 : f32[2, 4, 3, 5]\n\
         %10 = add %6, %7 : f32[2, 3, 6, 5]\n\
         %11 = neg %4 : f32[2, 4, 6, 5]\n\
         return %10, %9, %11, %4"
    ));
    let wave = |dims: &[u64], w: f32| floats(dims, |i| (i as f32 * w).sin());
    let inputs = [
        wave(&[2, 4, 6, 5], 0.7),
        wave(&[3, 4, 3, 3], 1.3),
        wave(&[3, 4, 1, 1], 0.9),
        wave(&[4, 2, 3, 3], 1.7),
    ];
    agrees(&g, &inputs);
    let p = lower(&g, Options::without(["fuse"]).unwrap()).unwrap();
    let margins: Vec<i64> = p
        .buffers
        .iter()
        .filter(|b| b.fill.is_some())
        .map(|b| b.len)
        .collect();
    assert_eq!(margins, [2 * (1 + 6 + 1) * (2 + 5 + 1) * 4]);
    let tiles: Vec<String> = p.kernels.iter().map(Kernel::to_string).collect();
    let tiles: Vec<&String> = tiles.iter().filter(|k| k.contains("tile a0")).collect();
    assert!(tiles.len() >= 2, "{tiles:?}");
    assert!(!tiles.iter().any(|k| k.contains("inside")), "{tiles:?}");
}

/// Der Rand bleibt ueber mehrere Laeufe gleich dem Fuellwert: niemand schreibt ihn, und kein anderer
/// Puffer liegt darauf.
#[test]
fn a_stored_margin_belongs_to_one_buffer() {
    let g = graph(
        "%0 = input 0 : f32[1, 2, 8, 8]\n%1 = input 1 : f32[2, 2, 3, 3]\n\
         %2 = pad lo=[0, 0, 1, 1] hi=[0, 0, 1, 1] value=0.0 %0 : f32[1, 2, 10, 10]\n\
         %3 = conv2d stride=[1, 1] dilation=[1, 1] groups=1 %2, %1 : f32[1, 2, 8, 8]\n\
         %4 = pad lo=[0, 0, 1, 1] hi=[0, 0, 1, 1] value=0.0 %3 : f32[1, 2, 10, 10]\n\
         %5 = conv2d stride=[1, 1] dilation=[1, 1] groups=1 %4, %1 : f32[1, 2, 8, 8]\n\
         %6 = matmul %5, %5 : f32[1, 2, 8, 8]\nreturn %6",
    );
    let p = lower(&g, Options::without(["fuse"]).unwrap()).unwrap();
    let place = |b: &kw_ir::loops::Buffer| match b.slot {
        Slot::Temp { offset } => Some(offset..offset + b.bytes()),
        _ => None,
    };
    let filled: Vec<usize> = (0..p.buffers.len())
        .filter(|&b| p.buffers[b].fill.is_some())
        .collect();
    assert_eq!(filled.len(), 2);
    for &a in &filled {
        let r = place(&p.buffers[a]).unwrap();
        for b in (0..p.buffers.len()).filter(|&b| b != a) {
            let clash = place(&p.buffers[b]).is_some_and(|o| o.start < r.end && r.start < o.end);
            assert!(!clash, "Puffer {a} und {b}");
        }
    }
}

/// Was nur von festen Eingaben abhaengt, laeuft einmal; der Verifier nimmt keinen Start als
/// vorbereitend an, der eine veraenderliche Eingabe liest oder eine Ausgabe schreibt.
#[test]
fn fixed_work_is_prepared_once() {
    let g = graph(
        "%0 = input 0 : f32[1, 32, 16, 16]\n%1 = input 1 : f32[32, 32, 3, 3]\n\
         %2 = conv2d stride=[1, 1] dilation=[1, 1] groups=1 %0, %1 : f32[1, 32, 14, 14]\n\
         return %2",
    );
    let count = |p: &Program| (p.prepared, p.launches.len());
    let moving = lower(&g, Options::default()).unwrap();
    let mut p = lower_fixed(&g, &[1], Options::default()).unwrap();
    assert_eq!((count(&moving), count(&p)), ((0, 2), (1, 2)));
    let skipped = lower_fixed(&g, &[1], Options::without(["prepare"]).unwrap()).unwrap();
    assert_eq!(skipped.prepared, 0);
    p.prepared = 2;
    let e = verify_program(&p).unwrap_err();
    assert!(matches!(e, ProgramError::Prepared { .. }), "{e}");
    p.prepared = 1;
    p.fixed = vec![0];
    assert!(verify_program(&p).is_err());
}

/// Eine Kette von Faltungen, die nur von festen Eingaben abhaengt. Vorbereiten kostet je Lauf fast
/// nichts, darf die Faltungen aber trotzdem nicht ineinander rechnen.
#[test]
fn prepared_work_is_not_multiplied_by_fusion() {
    let mut text =
        "%0 = input 0 : f32[1, 32, 32, 32]\n%1 = input 1 : f32[32, 32, 3, 3]\n".to_owned();
    let mut x = 0;
    for i in 0..6 {
        let (p, c) = (2 + 2 * i, 3 + 2 * i);
        text += &format!(
            "%{p} = pad lo=[0, 0, 1, 1] hi=[0, 0, 1, 1] value=0.0 %{x} : f32[1, 32, 34, 34]\n\
             %{c} = conv2d stride=[1, 1] dilation=[1, 1] groups=1 %{p}, %1 : f32[1, 32, 32, 32]\n"
        );
        x = c;
    }
    let g = graph(
        &(text
            + "%14 = input 2 : f32[1, 32, 32, 32]\n\
         %15 = add %13, %14 : f32[1, 32, 32, 32]\nreturn %15"),
    );
    let p = lower_fixed(&g, &[0, 1], Options::default()).unwrap();
    assert!(p.prepared >= 6, "{} vorbereitend", p.prepared);
    let slowest = p.kernels.iter().map(estimate).fold(0.0, f64::max);
    assert!(slowest < 1e-3, "{slowest} s");
}

/// Vier Tangens auf 2^40 Elementen haelt keine GPU aus; das darf sie nie erreichen.
#[test]
fn endless_kernels_are_refused() {
    let ty = "f32[4194304, 262144]";
    let g = graph(&format!(
        "%0 = input 0 : f32[4194304, 1]\n%1 = input 1 : f32[1, 262144]\n\
         %2 = expand %0 : {ty}\n%3 = expand %1 : {ty}\n%4 = mul %2, %3 : {ty}\n\
         %5 = tanh %4 : {ty}\n%6 = tanh %5 : {ty}\n%7 = tanh %6 : {ty}\n%8 = tanh %7 : {ty}\n\
         %9 = reduce.sum axes=[1] %8 : f32[4194304]\nreturn %9"
    ));
    let e = lower(&g, Options::default()).unwrap_err();
    assert!(matches!(e, LowerError::TooSlow(_)), "{e}");
}
