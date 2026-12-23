/// SplitMix64 (Steele, Lea, Flood 2014). Eigene Implementierung, damit Seeds ueber
/// Bibliotheksversionen hinweg dieselben Graphen ergeben.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5851_f42d_4c95_7f2d)
    }

    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Gleichverteilt in 0..n, n > 0. Der Modulo-Fehler ist bei kleinem n belanglos.
    pub fn below(&mut self, n: u64) -> u64 {
        self.bits() % n
    }

    /// Gleichverteilt in lo..=hi.
    pub fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }

    pub fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }

    pub fn unit(&mut self) -> f64 {
        (self.bits() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn pick<'a, T>(&mut self, xs: &'a [T]) -> Option<&'a T> {
        match xs.len() as u64 {
            0 => None,
            n => xs.get(self.below(n) as usize),
        }
    }
}
