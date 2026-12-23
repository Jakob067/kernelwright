//! Bitgenaue Umwandlung f64 <-> f16/bf16/f32, Rundung zur naechsten geraden Zahl.

/// IEEE-artiges Binaerformat mit `exp_bits` Exponenten- und `man_bits` gespeicherten Mantissenbits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FloatFormat {
    pub exp_bits: u32,
    pub man_bits: u32,
}

fn pow2(e: i32) -> f64 {
    // Nur fuer normale f64-Exponenten benutzt (|e| < 1022).
    f64::from_bits(((e + 1023) as u64) << 52)
}

impl FloatFormat {
    pub const F16: Self = Self {
        exp_bits: 5,
        man_bits: 10,
    };
    pub const BF16: Self = Self {
        exp_bits: 8,
        man_bits: 7,
    };
    pub const F32: Self = Self {
        exp_bits: 8,
        man_bits: 23,
    };

    /// Kleinster Exponent einer normalen Zahl.
    pub fn emin(self) -> i32 {
        2 - (1 << (self.exp_bits - 1))
    }

    /// Kleinste positive normale Zahl; Betraege darunter (ausser 0) sind subnormal.
    pub fn min_normal(self) -> f64 {
        pow2(self.emin())
    }

    fn inf_bits(self) -> u32 {
        ((1 << self.exp_bits) - 1) << self.man_bits
    }

    /// Betraege ab hier runden zu unendlich.
    pub fn overflow_threshold(self) -> f64 {
        let emax = 1 - self.emin();
        pow2(emax) * (2.0 - pow2(-(self.man_bits as i32) - 1))
    }

    /// Abstand benachbarter Werte an der Stelle `x` (endlich).
    pub fn ulp(self, x: f64) -> f64 {
        pow2(self.ulp_exponent(x))
    }

    fn ulp_exponent(self, x: f64) -> i32 {
        // Subnormale f64 haben Exponentenfeld 0 und fallen damit unter emin jedes Formats.
        let e = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
        e.max(self.emin()) - self.man_bits as i32
    }

    /// Relative Rundungseinheit u = 2^-p.
    pub fn unit_roundoff(self) -> f64 {
        pow2(-(self.man_bits as i32) - 1)
    }

    pub fn narrow(self, x: f64) -> u32 {
        let sign = u32::from(x.is_sign_negative()) << (self.exp_bits + self.man_bits);
        if x.is_nan() {
            return sign | self.inf_bits() | (1 << (self.man_bits - 1));
        }
        if x.is_infinite() {
            return sign | self.inf_bits();
        }
        let q = self.ulp_exponent(x);
        let units = (x.abs() * pow2(-q)).round_ties_even() as u32;
        let step = (q - (self.emin() - self.man_bits as i32)) as u32;
        // Ein Uebertrag aus der Mantisse erhoeht den Exponenten von selbst.
        let bits = u64::from(units) + (u64::from(step) << self.man_bits);
        sign | bits.min(u64::from(self.inf_bits())) as u32
    }

    /// Rundet `x` und geht `n` darstellbare Werte weiter (negativ: nach unten). Jenseits der
    /// groessten endlichen Zahl liegt unendlich. `x` ist nicht NaN.
    pub fn round_and_step(self, x: f64, n: i64) -> f64 {
        let sign = 1u32 << (self.exp_bits + self.man_bits);
        let bits = self.narrow(x);
        let mag = i64::from(bits & (sign - 1));
        let key = if bits & sign == 0 { mag } else { -mag } + n;
        let mag = key.unsigned_abs().min(self.inf_bits().into()) as u32;
        self.widen(if key < 0 { mag | sign } else { mag })
    }

    pub fn widen(self, bits: u32) -> f64 {
        let neg = bits >> (self.exp_bits + self.man_bits) & 1 == 1;
        let mag = bits & ((1 << (self.exp_bits + self.man_bits)) - 1);
        let man = mag & ((1 << self.man_bits) - 1);
        let exp = (mag >> self.man_bits) as i32;
        let qmin = self.emin() - self.man_bits as i32;
        let v = if mag > self.inf_bits() {
            f64::NAN
        } else if mag == self.inf_bits() {
            f64::INFINITY
        } else if exp == 0 {
            f64::from(man) * pow2(qmin)
        } else {
            f64::from(man | (1 << self.man_bits)) * pow2(qmin + exp - 1)
        };
        if neg { -v } else { v }
    }
}

/// i64 -> f64 mit Rundung zu ungerade. Danach darf ohne Doppelrundung auf <= 51 Bit gerundet werden.
pub fn int_to_f64_odd(x: i64) -> f64 {
    let m = x.unsigned_abs();
    let shift = (64 - m.leading_zeros()).saturating_sub(53);
    let kept = m >> shift;
    let sticky = u64::from(kept << shift != m);
    let v = (kept | sticky) as f64 * pow2(shift as i32);
    if x < 0 { -v } else { v }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixteen_bit_formats_round_trip_exhaustively() {
        for f in [FloatFormat::F16, FloatFormat::BF16] {
            for bits in 0..=0xffffu32 {
                let v = f.widen(bits);
                if v.is_nan() {
                    assert!(f.widen(f.narrow(v)).is_nan());
                } else {
                    assert_eq!(f.narrow(v), bits, "{f:?} {bits:#x}");
                }
            }
        }
    }

    /// Dieselbe Routine mit f32-Parametern muss die Hardware-Umwandlung treffen.
    #[test]
    fn generic_narrowing_matches_hardware_f32() {
        let mut s = 1u64;
        for _ in 0..2_000_000 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Exponent in den f32-Bereich (mit Rand) legen, sonst waere fast alles 0 oder inf.
            let e = 1023 - 160 + (s >> 33) % 300;
            let x = f64::from_bits((s & 0x800f_ffff_ffff_ffff) | (e << 52));
            assert_eq!(FloatFormat::F32.narrow(x), (x as f32).to_bits(), "{x:e}");
            let b = (s >> 32) as u32;
            let w = FloatFormat::F32.widen(b);
            let h = f64::from(f32::from_bits(b));
            assert!(w.to_bits() == h.to_bits() || (w.is_nan() && h.is_nan()));
        }
    }

    #[test]
    fn halfway_cases_go_to_even() {
        let f = FloatFormat::BF16;
        assert_eq!(f.widen(f.narrow(1.0 + pow2(-8))), 1.0);
        assert_eq!(f.widen(f.narrow(1.0 + 3.0 * pow2(-8))), 1.0 + pow2(-6));
        assert_eq!(
            FloatFormat::F16.widen(FloatFormat::F16.narrow(65519.9)),
            65504.0
        );
        assert!(
            FloatFormat::F16
                .widen(FloatFormat::F16.narrow(65520.0))
                .is_infinite()
        );
        assert_eq!(FloatFormat::F16.overflow_threshold(), 65520.0);
    }

    #[test]
    fn stepping_crosses_binades_zero_and_overflow() {
        let f = FloatFormat::F32;
        let below = f64::from(0.25f32.next_down());
        assert_eq!(f.round_and_step(below, 2), f64::from(0.25f32.next_up()));
        assert_eq!(f.round_and_step(0.25, -1), below);
        assert_eq!(f.round_and_step(f.ulp(0.0), -2), -f.ulp(0.0));
        assert!(f.round_and_step(f64::from(f32::MAX), 1).is_infinite());
        assert_eq!(f.round_and_step(f64::INFINITY, -1), f64::from(f32::MAX));
    }

    #[test]
    fn integers_do_not_round_twice() {
        // 2^62 + 2^54 ist in bf16 ein Gleichstand; +1 muss aufrunden, ueber naives f64 geht es verloren.
        let tie = (1i64 << 62) + (1 << 54);
        let f = FloatFormat::BF16;
        assert_eq!(f.widen(f.narrow(int_to_f64_odd(tie))), pow2(62));
        assert_eq!(
            f.widen(f.narrow(int_to_f64_odd(tie + 1))),
            pow2(62) + pow2(55)
        );
        assert_eq!(
            f.widen(f.narrow((tie + 1) as f64)),
            pow2(62),
            "naiver Weg rundet doppelt"
        );
        for x in [0, 1, -1, i64::MAX, i64::MIN, (1 << 53) + 1, -(1 << 24) - 1] {
            assert_eq!(int_to_f64_odd(x) as f32, x as f32, "{x}");
        }
    }
}
