use std::simd::prelude::*;
use std::simd::{Mask, Simd, StdFloat};

use crate::mapping::Mapping;
use crate::{BucketKey, Result};

const LANES: usize = 8;
const LN_ABSOLUTE_ERROR: f64 = 1.0e-12;
const MANTISSA_MASK: u64 = 0x000f_ffff_ffff_ffff;
const ONE_BITS: u64 = 0x3ff0_0000_0000_0000;
const EXPONENT_MASK: u64 = 0x7ff;
// Split ln(2) constants from Sun fdlibm's e_log.c. The split reduces
// cancellation when exponent * ln(2) is added back after range reduction:
// https://netlib.org/fdlibm/e_log.c
const LN_2_HIGH: f64 = 6.931_471_803_691_238e-1;
const LN_2_LOW: f64 = 1.908_214_929_270_587_7e-10;
const SQRT_2: f64 = std::f64::consts::SQRT_2;
const TAGGED_NEGATIVE_INFINITY: i64 = i64::MIN;
const TAGGED_ZERO: i64 = i64::MAX - 1;
const TAGGED_POSITIVE_INFINITY: i64 = i64::MAX;

/// Vector classification result before exceptional lanes are repaired.
struct Classification {
    /// Candidate exact indices for lanes not selected by `fallback` or `zero`.
    indices: Simd<i64, LANES>,
    /// Lanes that require [`Mapping::key`] to preserve exact scalar semantics.
    fallback: Mask<i64, LANES>,
    /// Positive and negative zero lanes, counted outside the tagged key stream.
    zero: Mask<i64, LANES>,
}

/// Partitions a batch into negative, zero, and positive bucket keys using SIMD.
///
/// All scratch vectors must be empty. Normal finite lanes are classified and
/// tagged entirely in vectors; only lanes selected by the fallback mask call
/// the exact scalar mapper. The unified tagged stream is then split in one
/// sequential pass. Key outputs are intentionally unsorted for the batch layer.
///
/// On error, scratch vectors may contain partial output, but the owning sketch is
/// untouched; [`BatchWorkspace`](crate::BatchWorkspace) clears them before reuse.
pub(crate) fn partition(
    mapping: &Mapping,
    values: &[f64],
    tagged: &mut Vec<i64>,
    negative: &mut Vec<i64>,
    positive: &mut Vec<i64>,
) -> Result<u64> {
    let chunks = values.chunks_exact(LANES);
    let remainder = chunks.remainder();
    let mut zero_count = 0_u64;
    tagged.reserve(values.len());

    for chunk in chunks {
        let input = Simd::<f64, LANES>::from_slice(chunk);
        let classified = classify(mapping, input);
        let exceptional = classified.fallback | classified.zero;
        let safe_indices = exceptional.select(Simd::splat(0), classified.indices);
        let negative_tags = (input.to_bits() >> Simd::splat(63)).cast::<i64>();
        let mut tags = (safe_indices * Simd::splat(2) + negative_tags).to_array();
        let zero_bits = classified.zero.to_bitmask();
        zero_count += u64::from(zero_bits.count_ones());
        for (lane, tag) in tags.iter_mut().enumerate() {
            if zero_bits & (1 << lane) != 0 {
                *tag = TAGGED_ZERO;
            }
        }

        let mut fallback_bits = classified.fallback.to_bitmask();
        while fallback_bits != 0 {
            let lane = fallback_bits.trailing_zeros() as usize;
            tags[lane] = tag_key(mapping.key(chunk[lane])?)
                .expect("zero lanes are excluded from the fallback mask");
            fallback_bits &= fallback_bits - 1;
        }
        tagged.extend_from_slice(&tags);
    }

    for &value in remainder {
        match tag_key(mapping.key(value)?) {
            Some(tag) => tagged.push(tag),
            None => zero_count += 1,
        }
    }
    split_tagged(tagged, negative, positive);
    Ok(zero_count)
}

/// Computes candidate indices plus zero and exact-scalar-fallback masks.
///
/// Subnormals, infinities, NaNs, non-finite approximations, uncertain error
/// bounds, and coordinates close enough to an integer bucket boundary fall back.
fn classify(mapping: &Mapping, input: Simd<f64, LANES>) -> Classification {
    let bits = input.to_bits();
    let raw_exponent = (bits >> Simd::splat(52)) & Simd::splat(EXPONENT_MASK);
    let coordinates = approximate_ln_abs(input) * Simd::splat(mapping.inv_ln_gamma);
    let coordinate_error = Simd::splat(LN_ABSOLUTE_ERROR * mapping.inv_ln_gamma.abs())
        + coordinates.abs() * Simd::splat(f64::EPSILON * 8.0);
    let boundary_distance = (coordinates - coordinates.round()).abs();
    let zero = input.simd_eq(Simd::splat(0.0));
    let special = raw_exponent.simd_eq(Simd::splat(0))
        | raw_exponent.simd_eq(Simd::splat(EXPONENT_MASK))
        | !coordinates.is_finite()
        | coordinate_error.simd_ge(Simd::splat(0.25))
        | boundary_distance.simd_le(coordinate_error);

    Classification {
        indices: coordinates.ceil().cast::<i64>(),
        fallback: special & !zero,
        zero,
    }
}

/// Encodes a nonzero bucket into a compact signed/parity-tagged integer.
///
/// Finite positive keys are even and finite negative keys are odd. Signed
/// infinities use dedicated sentinels; zero is omitted and returned as `None`.
fn tag_key(key: BucketKey) -> Option<i64> {
    match key {
        BucketKey::Zero => None,
        BucketKey::Negative(crate::mapping::INFINITY_INDEX) => Some(TAGGED_NEGATIVE_INFINITY),
        BucketKey::Positive(crate::mapping::INFINITY_INDEX) => Some(TAGGED_POSITIVE_INFINITY),
        BucketKey::Negative(index) => Some(
            index
                .checked_mul(2)
                .and_then(|tag| tag.checked_add(1))
                .expect("finite bucket indices fit in a tagged i64"),
        ),
        BucketKey::Positive(index) => Some(
            index
                .checked_mul(2)
                .expect("finite bucket indices fit in a tagged i64"),
        ),
    }
}

/// Reverses [`tag_key`] for every nonzero tag.
fn decode_tagged(tag: i64) -> BucketKey {
    match tag {
        TAGGED_NEGATIVE_INFINITY => BucketKey::Negative(crate::mapping::INFINITY_INDEX),
        TAGGED_POSITIVE_INFINITY => BucketKey::Positive(crate::mapping::INFINITY_INDEX),
        _ if tag & 1 == 0 => BucketKey::Positive(tag / 2),
        _ => BucketKey::Negative((tag - 1) / 2),
    }
}

/// Splits unified tags into unsigned-by-sign index buffers in input order.
///
/// `TAGGED_ZERO` entries are skipped because their count is tracked separately.
/// Output vectors must be empty and remain unsorted after this pass.
fn split_tagged(tagged: &[i64], negative: &mut Vec<i64>, positive: &mut Vec<i64>) {
    negative.reserve(tagged.len());
    positive.reserve(tagged.len());
    for &tag in tagged {
        if tag == TAGGED_ZERO {
            continue;
        }
        match decode_tagged(tag) {
            BucketKey::Negative(index) => negative.push(index),
            BucketKey::Positive(index) => positive.push(index),
            BucketKey::Zero => unreachable!(),
        }
    }
}

/// Approximates `ln(abs(x))` for a vector of normal finite values.
///
/// Range reduction `x = 2^k * m` with `m` in `[1/sqrt(2), sqrt(2)]` and the
/// split `ln(2)` reconstruction follow Sun fdlibm's `e_log.c`:
/// <https://netlib.org/fdlibm/e_log.c>
///
/// For the reduced mantissa, `f = (m - 1) / (m + 1)` gives
/// `ln(m) = 2 * (f + f^3/3 + f^5/5 + ...)`. This follows from the logarithm
/// power series in NIST DLMF 4.6.1: <https://dlmf.nist.gov/4.6.E1>.
///
/// This crate's degree-21 SIMD series and exact scalar fallback near bucket
/// boundaries are project-specific adaptations, not fdlibm's minimax
/// polynomial. [`LN_ABSOLUTE_ERROR`] determines when fallback is required.
fn approximate_ln_abs(input: Simd<f64, LANES>) -> Simd<f64, LANES> {
    let bits = input.abs().to_bits();
    let raw_exponent = ((bits >> Simd::splat(52)) & Simd::splat(EXPONENT_MASK)).cast::<i64>();
    let mut exponent = raw_exponent - Simd::splat(1023);
    let mut mantissa =
        Simd::<f64, LANES>::from_bits((bits & Simd::splat(MANTISSA_MASK)) | Simd::splat(ONE_BITS));

    let upper_half = mantissa.simd_gt(Simd::splat(SQRT_2));
    mantissa = upper_half.select(mantissa * Simd::splat(0.5), mantissa);
    exponent = upper_half.select(exponent + Simd::splat(1), exponent);

    let f = (mantissa - Simd::splat(1.0)) / (mantissa + Simd::splat(1.0));
    let squared = f * f;
    let mut polynomial = Simd::splat(1.0 / 21.0);
    for denominator in [19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0] {
        polynomial = Simd::splat(1.0 / denominator) + squared * polynomial;
    }
    polynomial = Simd::splat(1.0) + squared * polynomial;
    let logarithm_mantissa = Simd::splat(2.0) * f * polynomial;
    let exponent = exponent.cast::<f64>();
    exponent * Simd::splat(LN_2_HIGH) + (logarithm_mantissa + exponent * Simd::splat(LN_2_LOW))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_classifier_keeps_ordinary_lanes_off_scalar_fallback() {
        let mapping = Mapping::new(0.01).unwrap();
        let values = [1.01, -1.01, 2.0, -2.0, 10.0, -10.0, 100.0, -100.0];
        let classified = classify(&mapping, Simd::from_array(values));

        assert_eq!(classified.fallback.to_bitmask(), 0);
        assert_eq!(classified.zero.to_bitmask(), 0);
        for (lane, value) in values.into_iter().enumerate() {
            let expected = match mapping.key(value).unwrap() {
                BucketKey::Negative(index) | BucketKey::Positive(index) => index,
                BucketKey::Zero => unreachable!(),
            };
            assert_eq!(classified.indices[lane], expected);
        }
    }

    #[test]
    fn vector_classifier_falls_back_only_for_special_and_boundary_lanes() {
        let mapping = Mapping::new(0.01).unwrap();
        let boundary = mapping.gamma.powi(3);
        let values = [
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(1),
            boundary,
            f64::NAN,
            1.01,
        ];
        let classified = classify(&mapping, Simd::from_array(values));

        assert_eq!(classified.zero.to_bitmask(), 0b0000_0011);
        assert_eq!(classified.fallback.to_bitmask(), 0b0111_1100);
    }

    #[test]
    fn tagged_keys_round_trip_every_bucket_kind() {
        for key in [
            BucketKey::Negative(-123),
            BucketKey::Negative(456),
            BucketKey::Positive(-123),
            BucketKey::Positive(456),
            BucketKey::Negative(crate::mapping::INFINITY_INDEX),
            BucketKey::Positive(crate::mapping::INFINITY_INDEX),
        ] {
            assert_eq!(decode_tagged(tag_key(key).unwrap()), key);
        }
        assert_eq!(tag_key(BucketKey::Zero), None);
    }
}
