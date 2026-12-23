//! Das Programm `kw` von aussen.

use std::process::Command;

/// Ohne Metal kam statt eines Grundes nur die Hilfe. Laeuft in der CI, dort gibt es keine GPU.
#[cfg(not(target_os = "macos"))]
#[test]
fn gpu_commands_say_what_is_missing() {
    for name in ["profile", "search", "plans", "times", "guided"] {
        let kw = env!("CARGO_BIN_EXE_kw");
        let out = Command::new(kw).args([name, "1"]).output().unwrap();
        let said = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{name}: {said}");
        assert!(said.contains("nur auf macOS"), "{name}: {said}");
    }
}

#[test]
fn incomplete_commands_show_the_usage() {
    let mut incomplete = vec![&["profile"][..], &["show"], &["show", "1", "2"], &[]];
    if cfg!(target_os = "macos") {
        incomplete.push(&["times", "a", "b"]);
    }
    for args in incomplete {
        let kw = env!("CARGO_BIN_EXE_kw");
        let out = Command::new(kw).args(args).output().unwrap();
        let said = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {said}");
        assert!(said.contains("Optionen:"), "{args:?}: {said}");
    }
}
