use kw_cli::case::{Case, tensors};
use kw_cli::check::Stats;
use kw_cli::edges::{Edge, edges};
use kw_cli::fuzz::{Config, Failure, Verdict, judge, run};
use kw_cli::generate::generate;
use kw_cli::model::Model;
use kw_cli::mutate::MUTANTS;
use kw_cli::subject::{Against, Lowering, Recorded};
use kw_codegen::msl;
use kw_interp::Platform;
use kw_ir::{Op, format_scalar};
use kw_passes::{Options, lower_fixed};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "\
kw fuzz    [--seeds A..B] [--jobs N]   Zufallsgraphen gegen den Interpreter; Gate A ist --seeds 0..10000
kw mutants [--seeds A..B] [--jobs N]   jeder absichtliche Fehler muss gefunden werden
kw edges                               jede Operation auf Randwerten und allen 16-Bit-Mustern
kw replay  DATEI...                    gespeicherte Faelle erneut pruefen (tests/cases)
kw judge   FALL AUSGABEN               fremde Ausgaben (data-Zeilen) gegen einen Fall pruefen;
                                       --against waehlt nur die Schranken: torch oder metal
kw show    SEED                        Fall zu einem Seed ausgeben
kw profile SEED|DATEI                  GPU-Zeit je Kernelstart, gemessen und geschaetzt
kw search  DATEI...                    besten Plan je Kernel dieser Modelle suchen (bench/graphs);
                                       was in der Datenbank steht, wird nicht neu gesucht
kw plans   DATEI...                    gefundene Plaene abspielen, nachmessen und pruefen (Gate D)
kw times   DATEI                       Zeit je Kernel mit den Plaenen der Datenbank, als Tabelle
kw learn   DATEI...                    Kostenmodell auf der Datenbank lernen und auf ungesehenen
                                       Familien und Modellen pruefen, mit Ablation; ohne GPU
kw guided  DATEI...                    Suche mit dem Kostenmodell gegen Messsuche, Zufall und
                                       Schaetzung, mit wenigen GPU-Messungen (Gate E)
kw kernels SEED|DATEI                  abgesenkte Kernel und ihren Metal-Quelltext ausgeben
Optionen:
  --against torch|loops|metal          Gegenseite: PyTorch auf der CPU (Standard), die abgesenkte
                                       Schleifen-IR im Interpreter oder die GPU
  --skip PASS,...                      Passes weglassen: parallelize, tiles, layout, fuse, prepare,
                                       reuse oder all
  --plans fixed|random                 Plan je Kernel: festes Regelwerk (Standard) oder zufaellig
                                       aus dem Suchraum
  --fixed N,A..B,...                   fuer profile und kernels: Eingaben, die gleich bleiben; sonst
                                       gilt die Zeile `# fest` der Datei
  --db DATEI                           fuer search und plans: Messdatenbank, sonst
                                       bench/results/search.txt
  --learn DATEI                        fuer search: aus dieser Datenbank ein Kostenmodell lernen und
                                       je Kernel nur dessen vier beste Vorschlaege messen
  --python PFAD, --oracle PFAD         fuer torch: .venv/bin/python, tests/oracle.py";

/// Hoechstanteil unentscheidbarer Elemente je Lauf (DECISIONS.md, D8).
const MAX_UNDECIDABLE: f64 = 0.01;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match command(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("Fehler: {e}");
            ExitCode::from(2)
        }
    }
}

fn command(args: &[String]) -> Result<bool, String> {
    let (name, rest) = args.split_first().ok_or(USAGE)?;
    let (mut python, mut script) = (".venv/bin/python".into(), "tests/oracle.py".into());
    let (mut against, mut options) = ("torch", Options::default());
    let mut random = false;
    let mut db = PathBuf::from("bench/results/search.txt");
    let mut learn: Option<PathBuf> = None;
    let mut cfg = Config {
        seeds: 0..1000,
        // Darueber hinaus landen Prozesse auf den Effizienzkernen und bremsen den Rechner.
        jobs: std::thread::available_parallelism().map_or(1, |n| n.get().min(6)),
        against: Against::Loops(Lowering::default()),
        max_failures: 10,
    };
    let mut positional = Vec::new();
    let mut it = rest.iter();
    let mut fixed: Vec<usize> = Vec::new();
    while let Some(a) = it.next() {
        let mut value = || it.next().ok_or(format!("{a} braucht einen Wert"));
        match a.as_str() {
            "--seeds" => {
                let v = value()?;
                let (from, to) = v.split_once("..").ok_or("--seeds A..B")?;
                let num = |s: &str| s.parse().map_err(|_| format!("Seed '{s}'"));
                cfg.seeds = num(from)?..num(to)?;
            }
            "--fixed" => {
                let num = |s: &str| s.parse().map_err(|_| format!("Eingabe '{s}'"));
                for part in value()?.split(',') {
                    match part.split_once("..") {
                        Some((from, to)) => fixed.extend(num(from)?..num(to)?),
                        None => fixed.push(num(part)?),
                    }
                }
            }
            "--db" => db = value()?.into(),
            "--learn" => learn = Some(value()?.into()),
            "--jobs" => cfg.jobs = value()?.parse().map_err(|_| "--jobs N")?,
            "--python" => python = value()?.into(),
            "--oracle" => script = value()?.into(),
            "--against" => against = value()?,
            "--skip" => {
                options = Options::without(value()?.split(','))
                    .map_err(|p| format!("Pass '{p}' unbekannt oder nicht abschaltbar"))?;
            }
            "--plans" => {
                random = match value()?.as_str() {
                    "fixed" => false,
                    "random" => true,
                    p => return Err(format!("--plans '{p}': erlaubt sind fixed und random")),
                }
            }
            s if s.starts_with("--") => return Err(format!("Option {s} unbekannt\n{USAGE}")),
            s => positional.push(s.to_owned()),
        }
    }
    cfg.against = match against {
        "torch" => Against::Torch { python, script },
        "loops" => Against::Loops(Lowering { options, random }),
        "metal" => Against::Metal(Lowering { options, random }),
        a => return Err(format!("Gegenseite '{a}' unbekannt")),
    };
    match (name.as_str(), positional.as_slice()) {
        ("fuzz", []) => fuzz(&cfg),
        ("mutants", []) => mutants(&cfg),
        ("edges", []) => check_edges(&cfg),
        ("replay", files) if !files.is_empty() => replay(&cfg, files),
        ("judge", [case, outputs]) => judge_recorded(&cfg, case, outputs),
        ("show", [seed]) => {
            let seed = seed.parse().map_err(|_| "SEED ist keine Zahl")?;
            print!("{}", generate(seed)?.to_text());
            Ok(true)
        }
        ("profile" | "search" | "plans" | "times" | "guided", files) if !files.is_empty() => {
            on_gpu(name, files, &db, learn.as_deref(), &fixed, options)
        }
        ("learn", files) if !files.is_empty() => {
            kw_cli::learn::offline(files, &db)?;
            Ok(true)
        }
        ("kernels", [what]) => {
            let Model { graph, fixed } = model(what, &fixed)?;
            let p = lower_fixed(&graph, &fixed, options).map_err(|e| e.to_string())?;
            print!("{graph}");
            for (i, b) in p.buffers.iter().enumerate() {
                println!("Puffer {i}: {}[{}] {:?}", b.dtype, b.len, b.slot);
            }
            println!("Zwischenspeicher: {} Byte", p.temp_bytes());
            for l in &p.launches {
                println!("Kernel {} auf {:?}", l.kernel, l.args);
            }
            for (i, k) in p.kernels.iter().enumerate() {
                let source = msl(k, &format!("kernel_{i}")).map_err(|e| e.to_string())?;
                print!("\n# {i}\n{k}\n{source}");
            }
            Ok(true)
        }
        _ => Err(USAGE.into()),
    }
}

/// Befehle, die auf der GPU messen.
#[cfg(target_os = "macos")]
fn on_gpu(
    name: &str,
    files: &[String],
    db: &Path,
    learn: Option<&Path>,
    fixed: &[usize],
    options: Options,
) -> Result<bool, String> {
    use kw_cli::tune::{Method, kernels, plans, search};
    match (name, files) {
        ("profile", [what]) => {
            let m = model(what, fixed)?;
            print!("{}", kw_cli::profile::profile(&m.graph, &m.fixed, options)?);
        }
        ("search", _) => search(files, db, learn.map_or(Method::Measure, Method::Learn))?,
        ("plans", _) => return plans(files, db),
        ("times", [file]) => kernels(file, db)?,
        ("guided", _) => return kw_cli::guided::gate(files, db),
        _ => return Err(USAGE.into()),
    }
    Ok(true)
}

#[cfg(not(target_os = "macos"))]
fn on_gpu(
    name: &str,
    _: &[String],
    _: &Path,
    _: Option<&Path>,
    _: &[usize],
    _: Options,
) -> Result<bool, String> {
    Err(format!(
        "kw {name} misst auf der GPU, und Metal gibt es nur auf macOS"
    ))
}

fn judge_recorded(cfg: &Config, case: &str, outputs: &str) -> Result<bool, String> {
    let case = load(case)?;
    let text = std::fs::read_to_string(outputs).map_err(|e| format!("{outputs}: {e}"))?;
    let types = case.graph.outputs().iter().map(|&o| case.graph.ty(o));
    let mut subject = Recorded {
        platform: match cfg.against {
            Against::Metal(_) => Platform::Metal,
            Against::Torch { .. } | Against::Loops(_) => Platform::TorchCpu,
        },
        outputs: tensors(&text, &types.collect::<Vec<_>>())?,
    };
    let v = judge(&case, &mut subject, None).map_err(|e| e.to_string())?;
    let Verdict::Pass(s) = v else {
        println!("{}", describe(&v));
        return Ok(false);
    };
    let (n, unknown, wide) = (s.elements, s.undecidable, s.wide);
    println!("bestanden: {n} Elemente, {unknown} unentscheidbar, {wide} breiter als 1 %");
    Ok(true)
}

fn load(file: &str) -> Result<Case, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    Case::from_text(&text).map_err(|e| format!("{file}: {e}"))
}

/// Graph zu einem Seed oder aus einer Datei. Welche Eingaben gleich bleiben, sagt die Datei, falls
/// `fixed` leer ist.
fn model(what: &str, fixed: &[usize]) -> Result<Model, String> {
    let mut m = match what.parse() {
        Ok(seed) => Model {
            graph: generate(seed)?.graph,
            fixed: Vec::new(),
        },
        Err(_) => Model::read(what)?,
    };
    if !fixed.is_empty() {
        m.fixed = fixed.to_vec();
    }
    Ok(m)
}

fn describe(v: &Verdict) -> String {
    match v {
        Verdict::Pass(s) => format!("bestanden, {} Elemente", s.elements),
        Verdict::Mismatch(m) => m.to_string(),
        Verdict::Rejected(m) => m.clone(),
    }
}

fn fuzz(cfg: &Config) -> Result<bool, String> {
    let start = Instant::now();
    let r = run(cfg, None)?;
    println!(
        "Seeds {:?}: {} Graphen, {} Knoten, {} Fehlschlaege, {:.1} s mit {} Prozessen",
        cfg.seeds,
        r.graphs,
        r.nodes,
        r.failures.len(),
        start.elapsed().as_secs_f64(),
        cfg.jobs
    );
    let s = r.stats;
    let row = |name: &str, n: u64| {
        let share = 100.0 * n as f64 / s.elements.max(1) as f64;
        println!("  {name:<24} {n:>10} {share:>8.3} %");
    };
    println!("verglichene Ausgabeelemente: {}", s.elements);
    row("bitgleich gefordert", s.exact);
    row("  davon NaN", s.nan);
    row("mit Schranke", s.ranged);
    row("  davon breiter als 1 %", s.wide);
    row("unentscheidbar", s.undecidable);
    let mut o: Vec<_> = r.undecidable_ops.iter().collect();
    o.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    let o: Vec<_> = o
        .iter()
        .take(6)
        .map(|(op, n)| format!("{op}: {n}"))
        .collect();
    println!("unentscheidbar durch: {}", o.join(", "));
    for f in &r.failures {
        report_failure(f)?;
    }
    let decidable = s.undecidable as f64 <= MAX_UNDECIDABLE * s.elements as f64;
    let ok = r.failures.is_empty() && decidable && r.graphs == cfg.seeds.end - cfg.seeds.start;
    println!("{}", if ok { "GRUEN" } else { "ROT" });
    Ok(ok)
}

fn report_failure(f: &Failure) -> Result<(), String> {
    let dir = Path::new("target/fuzz");
    let save = |name: String, c: &Case| -> Result<PathBuf, String> {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let p = dir.join(name);
        std::fs::write(&p, c.to_text()).map_err(|e| e.to_string())?;
        Ok(p)
    };
    save(format!("seed-{}.txt", f.seed), &f.case)?;
    let p = save(format!("seed-{}.min.txt", f.seed), &f.shrunk)?;
    println!("\nSeed {}: {}", f.seed, describe(&f.verdict));
    println!(
        "verkleinert von {} auf {} Knoten: {}",
        f.case.graph.nodes().len(),
        f.shrunk.graph.nodes().len(),
        p.display()
    );
    print!("{}", f.shrunk.to_text());
    Ok(())
}

fn mutants(cfg: &Config) -> Result<bool, String> {
    let mut all_found = true;
    println!(
        "{:<44} {:>10} {:>14} {:>16}",
        "Mutant", "Seed", "Knoten", "davon Operationen"
    );
    for m in MUTANTS {
        let cfg = Config {
            max_failures: 1,
            ..cfg.clone()
        };
        let r = run(&cfg, Some(m))?;
        match r.failures.first() {
            Some(f) => {
                let nodes = f.shrunk.graph.nodes();
                let ops = nodes
                    .iter()
                    .filter(|n| !matches!(n.op, Op::Input(_) | Op::Const(_)))
                    .count();
                let before = f.case.graph.nodes().len();
                println!(
                    "{:<44} {:>10} {:>8} -> {:>2} {:>16}",
                    m.name,
                    f.seed,
                    before,
                    nodes.len(),
                    ops
                );
            }
            None => {
                all_found = false;
                println!("{:<44} NICHT GEFUNDEN in {} Graphen", m.name, r.graphs);
            }
        }
    }
    println!("{}", if all_found { "GRUEN" } else { "ROT" });
    Ok(all_found)
}

fn check_edges(cfg: &Config) -> Result<bool, String> {
    let start = Instant::now();
    let mut subject = cfg.against.spawn().map_err(|e| e.to_string())?;
    let (mut stats, mut failed) = (Stats::default(), 0);
    let all = edges()?;
    for Edge { name, case } in &all {
        let verdict = judge(case, subject.as_mut(), None).map_err(|e| format!("{name}: {e}"))?;
        if let Verdict::Pass(s) = verdict {
            stats.add(s);
            continue;
        }
        failed += 1;
        println!("{name}: {}", describe(&verdict));
        if let Verdict::Mismatch(m) = verdict {
            // Alle Operationen hier sind elementweise; bei anderen sagt der Index nichts.
            let operands: Vec<_> = case
                .inputs
                .iter()
                .filter_map(|t| t.data().get(m.element).map(|&s| format_scalar(s)))
                .collect();
            println!("  Operanden an dieser Stelle: {}", operands.join(", "));
        }
    }
    println!(
        "{} Operationen, {} Elemente, davon {} unentscheidbar, {failed} Fehlschlaege, {:.1} s",
        all.len(),
        stats.elements,
        stats.undecidable,
        start.elapsed().as_secs_f64()
    );
    println!("{}", if failed == 0 { "GRUEN" } else { "ROT" });
    Ok(failed == 0)
}

fn replay(cfg: &Config, files: &[String]) -> Result<bool, String> {
    let mut subject = cfg.against.spawn().map_err(|e| e.to_string())?;
    let mut ok = true;
    for file in files {
        let v = judge(&load(file)?, subject.as_mut(), None).map_err(|e| e.to_string())?;
        println!("{file}: {}", describe(&v));
        ok &= matches!(v, Verdict::Pass(_));
    }
    Ok(ok)
}
