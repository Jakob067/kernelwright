use kw_interp::Tensor;
use kw_ir::{Graph, Ty, format_scalar, parse, parse_scalar, verify};

/// Graph mit konkreten Eingaben.
#[derive(Clone, PartialEq, Debug)]
pub struct Case {
    pub graph: Graph,
    pub inputs: Vec<Tensor>,
}

impl Case {
    /// Textform: Graph, danach je Eingabe eine Zeile `data <i> <werte...>`.
    pub fn to_text(&self) -> String {
        let mut s = self.graph.to_string();
        for (i, t) in self.inputs.iter().enumerate() {
            s.push_str(&format!("data {i}"));
            for &x in t.data() {
                s.push(' ');
                s.push_str(&format_scalar(x));
            }
            s.push('\n');
        }
        s
    }

    pub fn from_text(text: &str) -> Result<Self, String> {
        let at = text.find("\ndata ").map_or(text.len(), |i| i + 1);
        let (graph, data) = text.split_at(at);
        let graph = parse(graph).map_err(|e| e.to_string())?;
        verify(&graph).map_err(|e| e.to_string())?;
        let types: Vec<Ty> = graph.input_types().into_iter().cloned().collect();
        let lines: Vec<&str> = data.lines().filter(|l| !l.trim().is_empty()).collect();
        if lines.len() != types.len() {
            return Err(format!("{} data-Zeilen statt {}", lines.len(), types.len()));
        }
        let mut inputs = Vec::new();
        for (i, (line, ty)) in lines.iter().zip(types).enumerate() {
            let mut words = line.split_whitespace();
            if words.next() != Some("data") || words.next() != Some(i.to_string().as_str()) {
                return Err(format!("'data {i}' erwartet: {line}"));
            }
            let values = words
                .map(|w| parse_scalar(ty.dtype, w).ok_or_else(|| format!("Wert '{w}'")))
                .collect::<Result<_, _>>()?;
            inputs.push(Tensor::new(ty, values).map_err(|e| e.to_string())?);
        }
        Ok(Self { graph, inputs })
    }
}
