//! Der Shrinker ohne PyTorch: die "fehlerhafte Implementierung" ist hier ein Mutant.
#![allow(clippy::unwrap_used)]

use kw_cli::case::Case;
use kw_cli::check::Reference;
use kw_cli::generate::generate;
use kw_cli::mutate::MUTANTS;
use kw_cli::shrink::shrink;
use kw_interp::eval_outputs;
use kw_ir::{Op, verify};

fn ops(c: &Case) -> usize {
    c.graph
        .nodes()
        .iter()
        .filter(|n| !matches!(n.op, Op::Input(_) | Op::Const(_)))
        .count()
}

#[test]
fn every_mutant_shrinks_to_a_single_operation() {
    for m in MUTANTS {
        let mut fails = |c: &Case| {
            let right = eval_outputs(&c.graph, &c.inputs).unwrap();
            let wrong = Reference::new(c, kw_interp::Platform::TorchCpu, Some(m)).unwrap();
            wrong.compare(&right).unwrap().1.is_some()
        };
        let case = (0..20_000)
            .filter(|s| s % 250 != 249) // grosse Reduktionen sind hier nur langsam
            .map(|s| generate(s).unwrap())
            .find(|c| c.graph.nodes().len() >= 8 && fails(c))
            .unwrap_or_else(|| unreachable!("{}: kein Seed", m.name));
        let small = shrink(case.clone(), &mut fails);
        assert!(fails(&small), "{}", m.name);
        verify(&small.graph).unwrap();
        assert_eq!(ops(&small), 1, "{}\n{}", m.name, small.to_text());
        assert_eq!(small.graph.outputs().len(), 1);
    }
}
