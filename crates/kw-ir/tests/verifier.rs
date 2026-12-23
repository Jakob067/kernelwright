//! Gate A: der Verifier lehnt gezielt kaputte Graphen mit dem richtigen Grund ab.

#![allow(clippy::panic)] // Testhilfen ausserhalb von #[test]

use kw_ir::{IrError as E, VerifyError as V, parse, verify};

/// Rueckgabe des Fehlers zu einem syntaktisch gueltigen, semantisch kaputten Graphen.
fn reject(text: &str) -> V {
    let g =
        parse(text).unwrap_or_else(|e| panic!("Syntaxfehler statt Verifier-Fehler: {e}\n{text}"));
    match verify(&g) {
        Err(e) => e,
        Ok(()) => panic!("faelschlich akzeptiert:\n{text}"),
    }
}

macro_rules! broken {
    ($($name:ident: $text:expr => $pat:pat ),* $(,)?) => {
        $(#[test] fn $name() {
            let e = reject($text);
            assert!(matches!(&e, $pat), "falscher Grund: {e:?}");
        })*
    };
}

macro_rules! rule {
    ($p:pat) => {
        V::Rule { error: $p, .. }
    };
}

broken! {
    // Struktur
    self_reference: "%0 = input 0 : f32[2]\n%1 = neg %1 : f32[2]\nreturn %1" => V::NotTopological { .. },
    forward_reference: "%0 = neg %1 : f32[2]\n%1 = input 0 : f32[2]\nreturn %0" => V::NotTopological { .. },
    unknown_operand: "%0 = input 0 : f32[2]\n%1 = neg %7 : f32[2]\nreturn %1" => V::NotTopological { .. },
    duplicate_node: "%0 = input 0 : f32[2]\n%1 = neg %0 : f32[2]\n%2 = neg %0 : f32[2]\nreturn %2" => V::Duplicate { .. },
    no_outputs: "%0 = input 0 : f32[2]\nreturn" => V::NoOutputs,
    unknown_output: "%0 = input 0 : f32[2]\nreturn %1" => V::UnknownOutput(_),
    input_gap: "%0 = input 1 : f32[2]\nreturn %0" => V::InputNumber { .. },
    input_twice: "%0 = input 0 : f32[2]\n%1 = input 0 : f32[3]\nreturn %1" => V::InputNumber { .. },
    // Falsch deklarierte Typen
    wrong_shape: "%0 = input 0 : f32[2]\n%1 = neg %0 : f32[3]\nreturn %1" => V::WrongType { .. },
    wrong_dtype: "%0 = input 0 : f32[2]\n%1 = neg %0 : f16[2]\nreturn %1" => V::WrongType { .. },
    compare_not_bool: "%0 = input 0 : f32[2]\n%1 = cmp.lt %0, %0 : f32[2]\nreturn %1" => V::WrongType { .. },
    const_with_shape: "%0 = const 1.0 : f32[2]\nreturn %0" => V::WrongType { .. },
    // Datentypen
    exp_of_int: "%0 = input 0 : i32[2]\n%1 = exp %0 : i32[2]\nreturn %1" => rule!(E::DTypeNotAllowed { .. }),
    not_of_float: "%0 = input 0 : f32[2]\n%1 = not %0 : f32[2]\nreturn %1" => rule!(E::DTypeNotAllowed { .. }),
    add_of_bool: "%0 = input 0 : bool[2]\n%1 = add %0, %0 : bool[2]\nreturn %1" => rule!(E::DTypeNotAllowed { .. }),
    div_of_int: "%0 = input 0 : i64[2]\n%1 = div %0, %0 : i64[2]\nreturn %1" => rule!(E::DTypeNotAllowed { .. }),
    order_of_bool: "%0 = input 0 : bool[2]\n%1 = cmp.lt %0, %0 : bool[2]\nreturn %1" => rule!(E::DTypeNotAllowed { .. }),
    mixed_dtypes: "%0 = input 0 : f32[2]\n%1 = input 1 : f16[2]\n%2 = add %0, %1 : f32[2]\nreturn %2" => rule!(E::DTypeMismatch { .. }),
    select_on_float: "%0 = input 0 : f32[2]\n%1 = select %0, %0, %0 : f32[2]\nreturn %1" => rule!(E::DTypeNotAllowed { .. }),
    float_index: "%0 = input 0 : f32[2]\n%1 = gather axis=0 %0, %0 : f32[2]\nreturn %1" => rule!(E::DTypeNotAllowed { .. }),
    int_matmul: "%0 = input 0 : i32[2, 2]\n%1 = matmul %0, %0 : i32[2, 2]\nreturn %1" => rule!(E::DTypeNotAllowed { .. }),
    // Shapes
    implicit_broadcast: "%0 = input 0 : f32[2, 3]\n%1 = input 1 : f32[1, 3]\n%2 = add %0, %1 : f32[2, 3]\nreturn %2" => rule!(E::ShapeMismatch { .. }),
    select_shape: "%0 = input 0 : bool[1]\n%1 = input 1 : f32[2]\n%2 = select %0, %1, %1 : f32[2]\nreturn %2" => rule!(E::ShapeMismatch { .. }),
    reshape_count: "%0 = input 0 : f32[2, 3]\n%1 = reshape %0 : f32[5]\nreturn %1" => rule!(E::ReshapeChangesCount { .. }),
    expand_non_unit: "%0 = input 0 : f32[2]\n%1 = expand %0 : f32[4]\nreturn %1" => rule!(E::ExpandNonUnit { .. }),
    expand_rank: "%0 = input 0 : f32[2]\n%1 = expand %0 : f32[3, 2]\nreturn %1" => rule!(E::RankMismatch { .. }),
    permute_repeats: "%0 = input 0 : f32[2, 3]\n%1 = permute perm=[0, 0] %0 : f32[2, 2]\nreturn %1" => rule!(E::NotAPermutation(_)),
    permute_short: "%0 = input 0 : f32[2, 3]\n%1 = permute perm=[0] %0 : f32[2]\nreturn %1" => rule!(E::NotAPermutation(_)),
    slice_past_end: "%0 = input 0 : f32[4]\n%1 = slice start=[1] len=[2] step=[3] %0 : f32[2]\nreturn %1" => rule!(E::SliceOutOfRange { axis: 0 }),
    slice_zero_step: "%0 = input 0 : f32[4]\n%1 = slice start=[0] len=[2] step=[0] %0 : f32[2]\nreturn %1" => rule!(E::ZeroStep(_)),
    slice_overflow: "%0 = input 0 : f32[4]\n%1 = slice start=[1] len=[3] step=[18446744073709551615] %0 : f32[3]\nreturn %1" => rule!(E::SliceOutOfRange { axis: 0 }),
    pad_rank: "%0 = input 0 : f32[4]\n%1 = pad lo=[1, 1] hi=[0] value=0.0 %0 : f32[5]\nreturn %1" => rule!(E::RankMismatch { .. }),
    window_too_large: "%0 = input 0 : f32[4]\n%1 = window axis=0 size=3 stride=1 dilation=2 %0 : f32[1, 3]\nreturn %1" => rule!(E::WindowTooLarge { needs: 5, .. }),
    window_zero_stride: "%0 = input 0 : f32[4]\n%1 = window axis=0 size=2 stride=0 dilation=1 %0 : f32[3, 2]\nreturn %1" => rule!(E::ZeroStep(_)),
    shape_overflow: "%0 = input 0 : f32[4294967296, 4294967296]\nreturn %0" => rule!(E::ShapeTooLarge(_)),
    shape_overflow_hidden_by_zero: "%0 = input 0 : f32[4294967296, 0, 4294967296]\nreturn %0" => rule!(E::ShapeTooLarge(_)),
    // Reduktion, Gather, Composite
    reduce_no_axes: "%0 = input 0 : f32[4]\n%1 = reduce.sum axes=[] %0 : f32[4]\nreturn %1" => rule!(E::NoAxes),
    reduce_unsorted: "%0 = input 0 : f32[4, 4]\n%1 = reduce.sum axes=[1, 0] %0 : f32[]\nreturn %1" => rule!(E::AxesNotAscending(_)),
    reduce_repeated: "%0 = input 0 : f32[4, 4]\n%1 = reduce.sum axes=[1, 1] %0 : f32[4]\nreturn %1" => rule!(E::AxesNotAscending(_)),
    reduce_axis: "%0 = input 0 : f32[4]\n%1 = reduce.sum axes=[1] %0 : f32[4]\nreturn %1" => rule!(E::AxisOutOfRange { axis: 1, rank: 1 }),
    max_over_empty: "%0 = input 0 : f32[3, 0]\n%1 = reduce.max axes=[1] %0 : f32[3]\nreturn %1" => rule!(E::MaxOverEmptyAxis { axis: 1 }),
    gather_axis: "%0 = input 0 : f32[3]\n%1 = input 1 : i32[2]\n%2 = gather axis=1 %0, %1 : f32[2]\nreturn %2" => rule!(E::AxisOutOfRange { .. }),
    matmul_inner: "%0 = input 0 : f32[2, 3]\n%1 = matmul %0, %0 : f32[2, 3]\nreturn %1" => rule!(E::ShapeMismatch { .. }),
    matmul_vector: "%0 = input 0 : f32[3]\n%1 = matmul %0, %0 : f32[]\nreturn %1" => rule!(E::RankTooSmall { .. }),
    matmul_batch_broadcast: "%0 = input 0 : f32[1, 2, 2]\n%1 = input 1 : f32[5, 2, 2]\n%2 = matmul %0, %1 : f32[5, 2, 2]\nreturn %2" => rule!(E::ShapeMismatch { .. }),
    conv_channels: "%0 = input 0 : f32[1, 3, 4, 4]\n%1 = input 1 : f32[2, 2, 1, 1]\n%2 = conv2d stride=[1, 1] dilation=[1, 1] groups=1 %0, %1 : f32[1, 2, 4, 4]\nreturn %2" => rule!(E::Channels(_)),
    conv_groups: "%0 = input 0 : f32[1, 4, 4, 4]\n%1 = input 1 : f32[3, 2, 1, 1]\n%2 = conv2d stride=[1, 1] dilation=[1, 1] groups=2 %0, %1 : f32[1, 3, 4, 4]\nreturn %2" => rule!(E::Channels(_)),
}
