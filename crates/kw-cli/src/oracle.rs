use crate::case::Case;
use crate::subject::{RunError, Subject};
use kw_interp::{Platform, Tensor};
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

fn broken(e: impl fmt::Display) -> RunError {
    RunError::Broken(format!("Orakel-Prozess: {e}"))
}

impl Oracle {
    pub fn spawn(python: &Path, script: &Path) -> Result<Self, RunError> {
        let mut child = Command::new(python)
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| broken(format!("{}: {e}", python.display())))?;
        match (child.stdin.take(), child.stdout.take()) {
            (Some(stdin), Some(stdout)) => Ok(Self {
                child,
                stdin,
                stdout,
            }),
            _ => Err(broken("keine Pipes")),
        }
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

impl Subject for Oracle {
    fn platform(&self) -> Platform {
        Platform::TorchCpu
    }

    fn run(&mut self, case: &Case) -> Result<Vec<Tensor>, RunError> {
        self.send(case.graph.to_string().as_bytes())
            .map_err(broken)?;
        for t in &case.inputs {
            self.send(&t.to_bytes()).map_err(broken)?;
        }
        self.stdin.flush().map_err(broken)?;
        if self.receive().map_err(broken)? != b"ok" {
            let m = self.receive().map_err(broken)?;
            let m = String::from_utf8_lossy(&m);
            return Err(RunError::Rejected(format!("PyTorch: {m}")));
        }
        let mut out = Vec::new();
        for &o in case.graph.outputs() {
            let bytes = self.receive().map_err(broken)?;
            out.push(Tensor::from_bytes(case.graph.ty(o).clone(), &bytes).map_err(broken)?);
        }
        Ok(out)
    }
}

impl Drop for Oracle {
    fn drop(&mut self) {
        // Fehler hier sind folgenlos: der Prozess ist dann schon beendet.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
