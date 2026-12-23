/// Fester Plan eines Kernels. Die Suche (Etappe D) waehlt spaeter andere Werte.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Schedule {
    /// Aus: alles laeuft sequenziell in einem Thread.
    pub parallel: bool,
    /// Matrixprodukte mit `Stmt::Tile` rechnen, sofern die Speicherlage es zulaesst.
    pub tiles: bool,
    /// Threads je Gruppe; mit Spuren wird auf ganze SIMD-Gruppen abgerundet.
    pub threads: i64,
    /// Reduktionen auf die Spuren einer SIMD-Gruppe verteilen. `None`: wenn die reduzierte Achse
    /// die im Speicher zusammenhaengende ist.
    pub lanes: Option<bool>,
    /// Zeilen x Spalten je Kachel. `None`: die Groesse, die am wenigsten Rand mitrechnet.
    pub tile: Option<[i64; 2]>,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            parallel: true,
            tiles: true,
            threads: 256,
            lanes: None,
            tile: None,
        }
    }
}
