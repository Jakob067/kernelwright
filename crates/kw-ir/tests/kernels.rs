//! Verifier und Textform der Schleifen-IR.
#![allow(clippy::unwrap_used)]

use kw_ir::loops::{KernelError, parse_kernel, verify_kernel};

/// Zeilensumme mit Gather, Pad-Muster und geteilter paralleler Schleife.
const GOOD: &str = "\
kernel {
  m0 = buffer f32[30]
  m1 = buffer i64[10]
  m2 = buffer mut f16[10]
  a0 = reduce.sum f32
  a1 = reduce.max f32
  for i0 in 0..3 group.0 {
    for i1 in 0..4 thread.0 {
      let i2 in 0..10 = i0*4 + i1 {
        %0 = load m1[i2] : i64
        for i3 in 0..3 seq carries a0, a1 {
          %1 = load m0[i3 + clamp(%0, 10)*3] : f32
          %2 = inside(i3 + -1, 2) : bool
          %3 = const -0.5 : f32
          %4 = select %2, %1, %3 : f32
          a0 <- %4
          a1 <- %1
        }
        %5 = read a0 : f32
        %6 = read a1 : f32
        %7 = div %5, %6 : f32
        %8 = cast %7 : f16
        m2[i2] <- %8
      }
    }
  }
}
";

fn check(text: &str) -> Result<(), KernelError> {
    verify_kernel(&parse_kernel(text).unwrap())
}

#[test]
fn text_round_trips() {
    let k = parse_kernel(GOOD).unwrap();
    assert_eq!(k.to_string(), GOOD);
    assert_eq!(parse_kernel(&k.to_string()).unwrap(), k);
    verify_kernel(&k).unwrap();
    let g = k.grid();
    assert_eq!((g.groups, g.threads), ([3, 1, 1], [4, 1, 1]));
}

/// (ersetze, durch, erwarteter Teil der Meldung)
const BROKEN: &[(&str, &str, &str)] = &[
    ("load m1[i2]", "load m7[i2]", "m7 existiert nicht"),
    ("a0 <- %4", "a5 <- %4", "a5 existiert nicht"),
    (
        "i3 + clamp(%0, 10)*3",
        "i4 + clamp(%0, 10)*3",
        "i4 ausserhalb",
    ),
    ("m2[i2] <- %8", "m2[i3] <- %8", "i3 ausserhalb"),
    (
        "%8 = cast %7",
        "%8 = cast %1",
        "%1 ist hier nicht definiert",
    ),
    (
        "%8 = cast %7",
        "%8 = cast %8",
        "%8 ist hier nicht definiert",
    ),
    (
        "%7 = div %5, %6 : f32",
        "%7 = and %5, %6 : f32",
        "and ist auf f32",
    ),
    (
        "%7 = div %5, %6 : f32",
        "%7 = div %5, %0 : f32",
        "f32 und i64 passen nicht",
    ),
    (
        "%8 = cast %7 : f16",
        "%8 = neg %7 : f16",
        "Typ f16 angegeben, f32 folgt",
    ),
    (
        "%2 = inside(i3 + -1, 2) : bool",
        "%2 = inside(i3 + -1, 2) : i32",
        "bool folgt",
    ),
    ("select %2, %1, %3", "select %1, %1, %3", "passen nicht"),
    ("for i3 in 0..3", "for i3 in 0..0", "leeren Bereich"),
    // Zugriffe
    ("i3 + clamp(%0, 10)*3", "i3 + %0*3", "verlaesst 0..30"),
    (
        "i3 + clamp(%0, 10)*3",
        "i3 + clamp(%0, 11)*3",
        "0..=32 verlaesst 0..30",
    ),
    (
        "load m1[i2]",
        "load m1[i0*4 + i1]",
        "0..=11 verlaesst 0..10",
    ),
    ("load m1[i2]", "load m1[i2 + -1]", "-1..=8 verlaesst"),
    (
        "m0 = buffer f32[30]",
        "m0 = buffer f32[29]",
        "verlaesst 0..29",
    ),
    (
        "load m1[i2]",
        "load m1[div(i2 + -1, 2)]",
        "Division eines moeglicherweise negativen",
    ),
    ("load m1[i2]", "load m1[mod(i2, 0)]", "muss positiv sein"),
    (
        "inside(i3 + -1, 2)",
        "inside(i3 + -1, 0)",
        "muss positiv sein",
    ),
    (
        "clamp(%0, 10)*3",
        "clamp(%5, 10)*3",
        "%5 ist hier nicht definiert",
    ),
    (
        "m1 = buffer i64[10]",
        "m1 = buffer f32[10]",
        "Typ i64 angegeben, f32 folgt",
    ),
    // Stores
    (
        "m2 = buffer mut f16[10]",
        "m2 = buffer f16[10]",
        "nur lesbaren Puffer",
    ),
    (
        "m0 = buffer f32[30]",
        "m0 = buffer mut f32[30]",
        "Load aus beschreibbarem",
    ),
    ("m2[i2] <- %8", "m2[i2] <- %7", "anderem Datentyp"),
    (
        "m2[i2] <- %8",
        "m2[i1] <- %8",
        "nicht nachweislich disjunkt",
    ),
    (
        "m2[i2] <- %8",
        "m2[i0*3 + i1] <- %8",
        "nicht nachweislich disjunkt",
    ),
    (
        "m2[i2] <- %8",
        "m2[mod(i2, 5)] <- %8",
        "nicht nachweislich disjunkt",
    ),
    (
        "m2[i2] <- %8",
        "m2[i2] <- %8\nm2[i2] <- %8",
        "mehr als ein Store",
    ),
    ("        m2[i2] <- %8\n", "", "ohne Store"),
    // Akkumulatoren
    (
        "seq carries a0, a1",
        "seq carries a0",
        "ausserhalb der tragenden",
    ),
    (
        "a0 <- %4",
        "%9 = read a0 : f32",
        "bevor die tragende Schleife",
    ),
    (
        "a0 = reduce.sum f32",
        "a0 = reduce.sum f16",
        "anderen Datentyp",
    ),
    (
        "a0 = reduce.sum f32",
        "a0 = reduce.sum bool",
        "nicht erlaubt",
    ),
    (
        "seq carries a0, a1",
        "seq carries a0, a1, a0",
        "doppelt genannt",
    ),
    ("thread.0 {", "thread.0 carries a0 {", "gibt es noch nicht"),
    // Parallele Schleifen
    ("group.0", "seq", "innerhalb einer sequenziellen"),
    ("group.0", "thread.0", "Achse doppelt"),
    ("thread.0", "group.0", "Achse doppelt"),
    ("group.0", "thread.1", "0..=11"),
    ("group.0", "group.3", "Achse groesser"),
    (
        "i3 in 0..3 seq carries a0, a1",
        "i3 in 0..3 thread.1",
        "allein in ihrem Rumpf",
    ),
];

#[test]
fn verifier_rejects_broken_kernels_for_the_right_reason() {
    for (from, to, want) in BROKEN {
        assert!(GOOD.contains(from), "{from}");
        let text = GOOD.replacen(from, to, 1);
        // thread.1 aussen, thread.0 innen ist erlaubt.
        if *to == "thread.1" {
            check(&text).unwrap();
            continue;
        }
        match check(&text) {
            Ok(()) => panic!("angenommen: {to}"),
            Err(e) => assert!(e.to_string().contains(want), "{to}: '{e}' statt '{want}'"),
        }
    }
    assert!(BROKEN.len() > 40);
}

#[test]
fn a_loop_between_carrying_loops_must_carry() {
    let k = |inner: &str| {
        format!(
            "kernel {{\nm0 = buffer i32[6]\nm1 = buffer mut i32[1]\na0 = reduce.sum i32\n\
             for i0 in 0..2 seq carries a0 {{\nfor i1 in 0..3 seq{inner} {{\n\
             %0 = load m0[i0*3 + i1] : i32\na0 <- %0\n}}\n}}\n%1 = read a0 : i32\nm1[0] <- %1\n}}"
        )
    };
    check(&k(" carries a0")).unwrap();
    let e = check(&k("")).unwrap_err().to_string();
    assert!(e.contains("ausserhalb der tragenden"), "{e}");
}

#[test]
fn parser_reports_line_and_cause() {
    for (from, to, line, want) in [
        ("load m1[i2]", "load m1[i2", 10, "load m[ix] erwartet"),
        ("load m1[i2]", "load m1[i2 +]", 10, "Zahl erwartet"),
        ("thread.0", "warp.0", 8, "Schleifenart 'warp.0' unbekannt"),
        ("%8 = cast %7", "%9 = cast %7", 26, "%8 fehlt"),
        ("%8 = cast %7", "%8 = sinh %7", 22, "Operation 'sinh'"),
        (
            "let i2 in 0..10",
            "let i1 in 0..10",
            9,
            "i1 zweimal gebunden",
        ),
        ("m1 = buffer", "m4 = buffer", 3, "naechste Puffernummer"),
    ] {
        let e = parse_kernel(&GOOD.replacen(from, to, 1)).unwrap_err();
        assert!(e.message.contains(want), "{to}: {e}");
        assert!(e.line == line || want.contains("fehlt"), "{to}: {e}");
    }
}
