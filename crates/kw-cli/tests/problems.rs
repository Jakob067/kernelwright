//! Herausgeloeste Kernel sind dieselben wie im ganzen Programm.
#![allow(clippy::unwrap_used, clippy::panic)] // Testhilfen ausserhalb von #[test]

use kw_cli::generate::generate;
use kw_cli::model::Model;
use kw_ir::Graph;
use kw_passes::{Options, Problem, lower_planned};

fn check(g: &Graph, fixed: &[usize], name: &str) -> usize {
    let plan = Options::default().schedule();
    let planned = lower_planned(g, fixed, Options::default(), &mut |_| plan.clone());
    let (whole, problems) = planned.unwrap();
    assert_eq!(problems.len(), whole.launches.len(), "{name}");
    for (p, launch) in problems.iter().zip(&whole.launches) {
        assert_eq!(&Problem::parse(&p.to_string()).unwrap(), p, "{name}");
        let alone = p
            .lower(&plan)
            .unwrap_or_else(|e| panic!("{name}: {e}\n{p}"));
        assert_eq!(
            alone.launches.len(),
            1 + usize::from(p.margin),
            "{name}\n{p}"
        );
        let kernel = &alone.kernels[alone.launches[0].kernel];
        assert_eq!(&whole.kernels[launch.kernel], kernel, "{name}\n{p}");
    }
    problems.len()
}

#[test]
fn extracted_kernels_are_the_kernels_of_the_program() {
    let mut n = 0;
    for seed in 0..3000 {
        let g = generate(seed).unwrap().graph;
        let fixed: Vec<usize> = (1..g.input_types().len()).step_by(2).collect();
        n += check(&g, &fixed, &format!("Seed {seed}"));
    }
    assert!(n > 3000, "{n}");
}

#[test]
fn extraction_covers_the_test_models() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/graphs");
    for f in std::fs::read_dir(dir).unwrap() {
        let path = f.unwrap().path().display().to_string();
        let m = Model::read(&path).unwrap();
        assert!(!m.fixed.is_empty(), "{path}");
        check(&m.graph, &m.fixed, &path);
        check(&m.graph, &[], &path);
    }
}
