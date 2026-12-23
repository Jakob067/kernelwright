use crate::float::FloatFormat;
use std::fmt;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DType {
    Bool,
    I32,
    I64,
    F16,
    BF16,
    F32,
}

impl DType {
    pub const ALL: [Self; 6] = [
        Self::Bool,
        Self::I32,
        Self::I64,
        Self::F16,
        Self::BF16,
        Self::F32,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F32 => "f32",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.name() == s)
    }

    pub fn float_format(self) -> Option<FloatFormat> {
        match self {
            Self::F16 => Some(FloatFormat::F16),
            Self::BF16 => Some(FloatFormat::BF16),
            Self::F32 => Some(FloatFormat::F32),
            Self::Bool | Self::I32 | Self::I64 => None,
        }
    }

    pub fn is_float(self) -> bool {
        self.float_format().is_some()
    }

    pub fn is_int(self) -> bool {
        matches!(self, Self::I32 | Self::I64)
    }

    pub fn size_bytes(self) -> usize {
        match self {
            Self::Bool => 1,
            Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 => 8,
        }
    }
}

/// Skalar als Bitmuster: Eq/Hash sind damit exakt (-0.0 != +0.0, NaN-Payload bleibt erhalten).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Scalar {
    Bool(bool),
    I32(i32),
    I64(i64),
    F16(u16),
    BF16(u16),
    F32(u32),
}

impl Scalar {
    pub fn dtype(self) -> DType {
        match self {
            Self::Bool(_) => DType::Bool,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::F16(_) => DType::F16,
            Self::BF16(_) => DType::BF16,
            Self::F32(_) => DType::F32,
        }
    }

    pub fn f32(x: f32) -> Self {
        Self::F32(x.to_bits())
    }

    /// Exakter Wert einer Gleitkommazahl; `None` fuer Bool und Integer.
    pub fn as_float(self) -> Option<f64> {
        match self {
            Self::F16(b) => Some(FloatFormat::F16.widen(u32::from(b))),
            Self::BF16(b) => Some(FloatFormat::BF16.widen(u32::from(b))),
            Self::F32(b) => Some(f64::from(f32::from_bits(b))),
            Self::Bool(_) | Self::I32(_) | Self::I64(_) => None,
        }
    }

    pub fn as_int(self) -> Option<i64> {
        match self {
            Self::I32(x) => Some(i64::from(x)),
            Self::I64(x) => Some(x),
            _ => None,
        }
    }

    /// Rundet einmal, zur naechsten geraden Zahl. `None`, wenn `dtype` keine Gleitkommazahl ist.
    pub fn from_f64(dtype: DType, x: f64) -> Option<Self> {
        match dtype {
            DType::F16 => Some(Self::F16(FloatFormat::F16.narrow(x) as u16)),
            DType::BF16 => Some(Self::BF16(FloatFormat::BF16.narrow(x) as u16)),
            DType::F32 => Some(Self::f32(x as f32)),
            DType::Bool | DType::I32 | DType::I64 => None,
        }
    }

    pub fn is_nan(self) -> bool {
        self.as_float().is_some_and(f64::is_nan)
    }

    pub fn write_le(self, out: &mut Vec<u8>) {
        match self {
            Self::Bool(b) => out.push(u8::from(b)),
            Self::I32(x) => out.extend(x.to_le_bytes()),
            Self::I64(x) => out.extend(x.to_le_bytes()),
            Self::F16(x) | Self::BF16(x) => out.extend(x.to_le_bytes()),
            Self::F32(x) => out.extend(x.to_le_bytes()),
        }
    }

    /// `None` bei falscher Laenge oder einem Bool ausserhalb {0, 1}.
    pub fn read_le(dtype: DType, b: &[u8]) -> Option<Self> {
        Some(match dtype {
            DType::Bool => match b {
                [0] => Self::Bool(false),
                [1] => Self::Bool(true),
                _ => return None,
            },
            DType::I32 => Self::I32(i32::from_le_bytes(b.try_into().ok()?)),
            DType::I64 => Self::I64(i64::from_le_bytes(b.try_into().ok()?)),
            DType::F16 => Self::F16(u16::from_le_bytes(b.try_into().ok()?)),
            DType::BF16 => Self::BF16(u16::from_le_bytes(b.try_into().ok()?)),
            DType::F32 => Self::F32(u32::from_le_bytes(b.try_into().ok()?)),
        })
    }
}

/// Dimension 0 ist erlaubt (leerer Tensor), Rang 0 ist ein Skalar.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Shape(Box<[u64]>);

impl Shape {
    pub fn new(dims: impl Into<Box<[u64]>>) -> Self {
        Self(dims.into())
    }

    pub fn scalar() -> Self {
        Self::new([])
    }

    pub fn dims(&self) -> &[u64] {
        &self.0
    }

    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// `None`, wenn das Produkt nicht in i64 passt. Die Pruefung ignoriert Nullen absichtlich:
    /// Strides einer leeren Shape muessen ebenfalls darstellbar sein.
    pub fn checked_numel(&self) -> Option<u64> {
        let p = self
            .0
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(d.max(1)))?;
        i64::try_from(p).ok()?;
        Some(if self.0.contains(&0) { 0 } else { p })
    }

    /// Nur fuer verifizierte Shapes; dort ist das Produkt darstellbar.
    pub fn numel(&self) -> u64 {
        self.0.iter().product()
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Ty {
    pub dtype: DType,
    pub shape: Shape,
}

impl Ty {
    pub fn new(dtype: DType, dims: impl Into<Box<[u64]>>) -> Self {
        Self {
            dtype,
            shape: Shape::new(dims),
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.dtype, self.shape)
    }
}
