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
    (
        "thread.0 {",
        "thread.0 carries a0 {",
        "nur ueber sequenzielle",
    ),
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
        ("load m1[i2]", "load m1[i2", 10, "'mN[ix]' erwartet"),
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

/// Eine Kachel mit Rand und Stapel aus zwei Achsen, danach eine Reduktion ueber Spuren.
const TILES: &str = "\
kernel {
  m0 = buffer f16[2100]
  m1 = buffer f16[231]
  m2 = buffer mut f32[13860]
  a0 = reduce.sum f32
  for i0 in 0..21 group.0 {
    for i1 in 0..2 group.1 {
      for i2 in 0..2 simd {
        tile a0 = m0[i0*100 + i4*5 + i7] x m1[i6 + i7*33] {
          rows i3 in 0..16 to i4 in 0..20 from i1*16
          cols i5 in 0..32 to i6 in 0..33 from i2*32
          inner i7 in 0..5
          %0 = read a0 : f32
          m2[i4*33 + i6 + div(i0, 3)*660 + mod(i0, 3)*4620] <- %0
        }
      }
    }
  }
}
";

#[test]
fn tiles_and_lanes_round_trip() {
    let k = parse_kernel(TILES).unwrap();
    assert_eq!(k.to_string(), TILES);
    verify_kernel(&k).unwrap();
    assert_eq!(
        (k.grid().groups, k.grid().threads),
        ([21, 2, 1], [64, 1, 1])
    );
    assert!(k.uses_simd());
    let k = parse_kernel(LANES).unwrap();
    assert_eq!(k.to_string(), LANES);
    verify_kernel(&k).unwrap();
}

const LANES: &str = "\
kernel {
  m0 = buffer f32[600]
  m1 = buffer mut f32[600]
  a0 = reduce.sum f32
  for i0 in 0..6 simd {
    for i1 in 0..32 lane carries a0 {
      for i2 in 0..4 seq carries a0 {
        let i3 in 0..100 = i1 + i2*32 {
          %0 = load m0[i0*100 + i3] : f32
          a0 <- %0
        }
      }
    }
    %1 = read a0 : f32
    for i4 in 0..4 seq {
      for i5 in 0..25 lane {
        m1[i0*100 + i4*25 + i5] <- %1
      }
    }
  }
}
";

const BROKEN_TILES: &[(&str, &str, &str, &str)] = &[
    (TILES, "simd", "thread.0", "nicht in einer SIMD-Gruppe"),
    (
        TILES,
        "reduce.sum f32",
        "reduce.max f32",
        "summiert nur in f32",
    ),
    (TILES, "i7*33", "i7*33 + mod(i4, 2)", "nicht linear"),
    (
        TILES,
        "x m1[i6 + i7*33]",
        "x m1[i4 + i7*33]",
        "nicht linear",
    ),
    (
        TILES,
        "m1[i6 + i7*33]",
        "m1[i6*2 + i7*33]",
        "ein Schritt muss 1 sein",
    ),
    (TILES, "from i1*16", "from i1*20", "Anfang liegt ausserhalb"),
    (
        TILES,
        "m1 = buffer f16",
        "m1 = buffer f32",
        "denselben Gleitkommatyp",
    ),
    (
        TILES,
        "for i0 in 0..21 group.0",
        "for i0 in 0..21 lane",
        "Lane ausserhalb",
    ),
    // Eine Stelle fehlt, eine ist zu kurz.
    (
        TILES,
        "div(i0, 3)*660 + mod(i0, 3)*4620",
        "mod(i0, 3)*4620",
        "disjunkt",
    ),
    (TILES, "mod(i0, 3)*4620", "mod(i0, 2)*4620", "disjunkt"),
    (TILES, "div(i0, 3)*660", "div(i0, 3)*659", "disjunkt"),
    (
        LANES,
        "0..32 lane",
        "0..33 lane",
        "mehr Iterationen als Spuren",
    ),
    (
        LANES,
        "i4 in 0..4 seq",
        "i4 in 0..4 lane",
        "Lane innerhalb von Lane",
    ),
    (LANES, "0..6 simd", "0..6 thread.0", "Lane ausserhalb"),
    (LANES, "i4*25 + i5", "i4*24 + i5", "disjunkt"),
];

#[test]
fn verifier_rejects_broken_tiles_and_lanes() {
    for (good, from, to, want) in BROKEN_TILES {
        assert!(good.contains(from), "{from}");
        match check(&good.replacen(from, to, 1)) {
            Ok(()) => panic!("angenommen: {to}"),
            Err(e) => assert!(e.to_string().contains(want), "{to}: '{e}' statt '{want}'"),
        }
    }
}

/// Bloecke von 4 x 8 Threads auf 60 x 64: Gruppen- und Threadnummer stehen je zur Haelfte in der Zeile
/// und in der Spalte.
const BLOCKS: &str = "\
kernel {
  m0 = buffer f32[3840]
  m1 = buffer mut f32[3840]
  for i0 in 0..120 group.0 {
    for i1 in 0..32 thread.0 {
      let i2 in 0..60 = div(i0, 8)*4 + div(i1, 8) {
        let i3 in 0..64 = mod(i0, 8)*8 + mod(i1, 8) {
          %0 = load m0[i2*64 + i3] : f32
          m1[i2*64 + i3] <- %0
        }
      }
    }
  }
}
";

#[test]
fn a_block_determines_group_and_thread_from_both_axes() {
    assert_eq!(check(BLOCKS), Ok(()));
    for (from, to) in [
        // Von der Gruppennummer fehlt eine Stelle, ueberlappt eine oder zaehlt eine Achse doppelt.
        ("mod(i0, 8)*8", "mod(i0, 4)*8"),
        ("div(i0, 8)*4", "div(i0, 16)*4"),
        ("div(i0, 8)*4 + div(i1, 8)", "div(i0, 8)*3 + div(i1, 8)"),
        ("mod(i1, 8) {", "mod(i1, 4) {"),
        ("m1[i2*64 + i3]", "m1[i2*63 + i3]"),
    ] {
        assert!(BLOCKS.contains(from), "{from}");
        match check(&BLOCKS.replacen(from, to, 1)) {
            Ok(()) => panic!("angenommen: {to}"),
            Err(e) => assert!(e.to_string().contains("disjunkt"), "{to}: '{e}'"),
        }
    }
}

/// Zwei Phasen in einer Gruppe: 4 SIMD-Gruppen summieren eine Zeile, 2 verteilen die Ausgabe.
const PHASES: &str = "\
kernel {
  m0 = buffer f32[384]
  m1 = buffer mut f32[180]
  m2 = buffer mut f32[3]
  a0 = reduce.sum f32
  a1 = reduce.sum f32
  for i0 in 0..3 group.0 {
    for i1 in 0..4 simd carries a0 {
      for i2 in 0..32 lane carries a1 {
        %0 = load m0[i0*128 + i1*32 + i2] : f32
        a1 <- %0
      }
      %1 = read a1 : f32
      a0 <- %1
    }
    %2 = read a0 : f32
    m2[i0] <- %2
    for i3 in 0..2 simd {
      for i4 in 0..30 lane {
        m1[i0*60 + i3*30 + i4] <- %2
      }
    }
  }
}
";

#[test]
fn phases_share_a_group() {
    assert_eq!(check(PHASES), Ok(()));
    let grid = parse_kernel(PHASES).unwrap().grid();
    assert_eq!((grid.groups, grid.threads), ([3, 1, 1], [128, 1, 1]));
    for (from, to, want) in [
        // Nur Simd-Schleifen kennen die Barriere.
        ("0..2 simd", "0..2 thread.0", "allein in ihrem Rumpf"),
        ("0..4 simd carries a0", "0..4 thread.0 carries a0", "allein"),
        ("0..3 group.0", "0..3 seq", "innerhalb einer sequenziellen"),
        ("0..3 group.0", "0..3 group.0 carries a0", "Reduktion nur"),
        (
            "0..4 simd carries a0",
            "0..33 simd carries a0",
            "mehr SIMD-Gruppen",
        ),
        ("m2[i0]", "m2[0]", "disjunkt"),
    ] {
        assert!(PHASES.contains(from), "{from}");
        match check(&PHASES.replacen(from, to, 1)) {
            Ok(()) => panic!("angenommen: {to}"),
            Err(e) => assert!(e.to_string().contains(want), "{to}: '{e}' statt '{want}'"),
        }
    }
}
