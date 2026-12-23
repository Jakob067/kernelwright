use crate::graph::{Graph, IrError, check_shape};
use crate::op::{NodeId, Op};
use crate::types::Ty;
use std::collections::HashMap;
use std::fmt;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum VerifyError {
    /// Operand hat keine kleinere ID: Vorwaertsreferenz, Selbstbezug oder nicht vorhanden.
    NotTopological {
        node: NodeId,
        operand: NodeId,
    },
    Rule {
        node: NodeId,
        error: IrError,
    },
    WrongType {
        node: NodeId,
        declared: Ty,
        inferred: Ty,
    },
    /// Hash-Consing verletzt.
    Duplicate {
        node: NodeId,
        first: NodeId,
    },
    /// Eingabenummern sind nicht genau 0..n in Arena-Reihenfolge.
    InputNumber {
        node: NodeId,
        expected: u32,
        got: u32,
    },
    NoOutputs,
    UnknownOutput(NodeId),
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotTopological { node, operand } => {
                write!(f, "%{}: Operand %{} liegt nicht davor", node.0, operand.0)
            }
            Self::Rule { node, error } => write!(f, "%{}: {error}", node.0),
            Self::WrongType {
                node,
                declared,
                inferred,
            } => write!(f, "%{}: Typ {declared} angegeben, {inferred} folgt", node.0),
            Self::Duplicate { node, first } => write!(f, "%{}: Duplikat von %{}", node.0, first.0),
            Self::InputNumber {
                node,
                expected,
                got,
            } => write!(f, "%{}: Eingabe {got} statt {expected}", node.0),
            Self::NoOutputs => write!(f, "Graph ohne Ausgaben"),
            Self::UnknownOutput(o) => write!(f, "Ausgabe %{} existiert nicht", o.0),
        }
    }
}

impl std::error::Error for VerifyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Rule { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// Prueft alle Invarianten der Graph-IR und meldet die erste Verletzung.
pub fn verify(g: &Graph) -> Result<(), VerifyError> {
    let mut seen = HashMap::new();
    let mut inputs = 0;
    for (node, n) in g.ids().zip(g.nodes()) {
        if let Some(operand) = n.op.operands().into_iter().find(|o| *o >= node) {
            return Err(VerifyError::NotTopological { node, operand });
        }
        let rule = |error| VerifyError::Rule { node, error };
        if let Op::Input(got) = n.op {
            if got != inputs {
                return Err(VerifyError::InputNumber {
                    node,
                    expected: inputs,
                    got,
                });
            }
            inputs += 1;
            check_shape(&n.ty.shape).map_err(rule)?;
        } else {
            let inferred = g.infer(&n.op).map_err(rule)?;
            if inferred != n.ty {
                return Err(VerifyError::WrongType {
                    node,
                    declared: n.ty.clone(),
                    inferred,
                });
            }
        }
        if let Some(&first) = seen.get(n) {
            return Err(VerifyError::Duplicate { node, first });
        }
        seen.insert(n, node);
    }
    if g.outputs().is_empty() {
        return Err(VerifyError::NoOutputs);
    }
    match g.outputs().iter().find(|o| o.index() >= g.nodes().len()) {
        Some(&o) => Err(VerifyError::UnknownOutput(o)),
        None => Ok(()),
    }
}
