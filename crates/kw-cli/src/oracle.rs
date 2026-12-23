use crate::case::Case;
use kw_interp::Tensor;
use std::fmt;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

/// Dauerhafter Python-Prozess mit `tests/oracle.py`. Rahmen: u32-Laenge (LE) + Bytes.
/// Anfrage: Graphtext, dann je Eingabe die Rohdaten. Antwort: "ok" und je Ausgabe die Rohdaten,
/// oder "error" und die Meldung.
pub struct Oracle {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum OracleError {
    /// Prozess oder Protokoll defekt; der Lauf muss abbrechen.
    Process(String),
    /// PyTorch hat den Graphen abgelehnt; zaehlt als Fehlschlag dieses Graphen.
    Torch(String),
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Process(m) => write!(f, "Orakel-Prozess: {m}"),
            Self::Torch(m) => write!(f, "PyTorch: {m}"),
        }
    }
}

impl std::error::Error for OracleError {}

impl From<io::Error> for OracleError {
    fn from(e: io::Error) -> Self {
        Self::Process(e.to_string())
    }
}

impl Oracle {
    pub fn spawn(python: &Path, script: &Path) -> Result<Self, OracleError> {
        let mut child = Command::new(python)
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| OracleError::Process(format!("{}: {e}", python.display())))?;
        match (child.stdin.take(), child.stdout.take()) {
            (Some(stdin), Some(stdout)) => Ok(Self {
                child,
                stdin,
                stdout,
            }),
            _ => Err(OracleError::Process("keine Pipes".into())),
        }
    }

    pub fn run(&mut self, case: &Case) -> Result<Vec<Tensor>, OracleError> {
        self.send(case.graph.to_string().as_bytes())?;
        for t in &case.inputs {
            self.send(&t.to_bytes())?;
        }
        self.stdin.flush()?;
        if self.receive()? != b"ok" {
            let m = self.receive()?;
            return Err(OracleError::Torch(String::from_utf8_lossy(&m).into_owned()));
        }
        let mut out = Vec::new();
        for &o in case.graph.outputs() {
            let bytes = self.receive()?;
            let t = Tensor::from_bytes(case.graph.ty(o).clone(), &bytes)
                .map_err(|e| OracleError::Process(e.to_string()))?;
            out.push(t);
        }
        Ok(out)
    }

    fn send(&mut self, b: &[u8]) -> io::Result<()> {
        let n = u32::try_from(b.len()).map_err(io::Error::other)?;
        self.stdin.write_all(&n.to_le_bytes())?;
        self.stdin.write_all(b)
    }

    fn receive(&mut self) -> io::Result<Vec<u8>> {
        let mut n = [0; 4];
        self.stdout.read_exact(&mut n)?;
        let mut b = vec![0; u32::from_le_bytes(n) as usize];
        self.stdout.read_exact(&mut b)?;
        Ok(b)
    }
}

impl Drop for Oracle {
    fn drop(&mut self) {
        // Fehler hier sind folgenlos: der Prozess ist dann schon beendet.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
