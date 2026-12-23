/// Plan eines Kernels. `default` ist das feste Regelwerk; die Suche (`kw-search`) aendert einzelne Felder.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Schedule {
    /// Aus: alles laeuft sequenziell in einem Thread.
    pub parallel: bool,
    /// Matrixprodukte mit `Stmt::Tile` rechnen, sofern die Speicherlage es zulaesst.
    pub tiles: bool,
    /// Zeilen x Spalten je Kachel. `None`: nach `default_tile`, und nur, wenn die Schaetzung Kacheln
    /// fuer schneller haelt als Schleifen.
    pub tile: Option<[i64; 2]>,
    /// Kacheln (Zeilen x Spalten) je Threadgruppe, je Kachel eine SIMD-Gruppe. Nachbarn einer Gruppe
    /// lesen dieselben Operanden zur selben Zeit.
    pub gang: [i64; 2],
    /// Ohne Kacheln: Threads je Gruppe; mit Spuren wird auf ganze SIMD-Gruppen abgerundet.
    pub threads: i64,
    /// Ohne Kacheln: Ausschnitt der Domaene je Gruppe als (Achse, Laenge), die zuletzt genannte Achse
    /// laeuft am schnellsten. Leer: die Domaene zeilenweise in Stuecken von `threads`.
    pub block: Vec<(u8, i64)>,
    /// Reduktionen auf die Spuren einer SIMD-Gruppe verteilen. `None`: wenn die reduzierte Achse
    /// die im Speicher zusammenhaengende ist.
    pub lanes: Option<bool>,
    /// Reduktionen auf so viele SIMD-Gruppen verteilen. Mehr als 1: jede Gruppe rechnet genau ein
    /// Element der parallelen Achsen; `threads`, `block` und `lanes` gelten dann nicht.
    pub split: i64,
    /// Die innersten Reduktionsschleifen ausschreiben, solange das hoechstens so viele Kopien gibt.
    pub unroll: i64,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            parallel: true,
            tiles: true,
            tile: None,
            gang: [1, 1],
            threads: 256,
            block: Vec::new(),
            lanes: None,
            split: 1,
            unroll: 1,
        }
    }
}
