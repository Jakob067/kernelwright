use kw_ir::{Scalar, Ty};
use std::fmt;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TensorError {
    Length { ty: Ty, expected: u64, got: usize },
    ElementType { ty: Ty, index: usize },
    BadBytes { ty: Ty, index: usize },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Length { ty, expected, got } => {
                write!(f, "{ty}: {got} statt {expected} Elemente/Bytes")
            }
            Self::ElementType { ty, index } => write!(f, "{ty}: Element {index} hat falschen Typ"),
            Self::BadBytes { ty, index } => write!(f, "{ty}: Element {index} nicht dekodierbar"),
        }
    }
}

impl std::error::Error for TensorError {}

/// Dicht, zeilenweise. Ein Enum je Element ist verschwenderisch, haelt den Interpreter aber simpel.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Tensor {
    ty: Ty,
    data: Vec<Scalar>,
}

impl Tensor {
    pub fn new(ty: Ty, data: Vec<Scalar>) -> Result<Self, TensorError> {
        let expected = ty.shape.numel();
        if data.len() as u64 != expected {
            let got = data.len();
            return Err(TensorError::Length { ty, expected, got });
        }
        if let Some(index) = data.iter().position(|s| s.dtype() != ty.dtype) {
            return Err(TensorError::ElementType { ty, index });
        }
        Ok(Self { ty, data })
    }

    pub fn ty(&self) -> &Ty {
        &self.ty
    }

    pub fn dims(&self) -> &[u64] {
        self.ty.shape.dims()
    }

    pub fn data(&self) -> &[Scalar] {
        &self.data
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.data.len() * self.ty.dtype.size_bytes());
        for s in &self.data {
            s.write_le(&mut out);
        }
        out
    }

    pub fn from_bytes(ty: Ty, bytes: &[u8]) -> Result<Self, TensorError> {
        let w = ty.dtype.size_bytes();
        let expected = ty.shape.numel().saturating_mul(w as u64);
        if bytes.len() as u64 != expected {
            let got = bytes.len();
            return Err(TensorError::Length { ty, expected, got });
        }
        let mut data = Vec::with_capacity(bytes.len() / w);
        for (index, b) in bytes.chunks_exact(w).enumerate() {
            match Scalar::read_le(ty.dtype, b) {
                Some(s) => data.push(s),
                None => return Err(TensorError::BadBytes { ty, index }),
            }
        }
        Ok(Self { ty, data })
    }
}
