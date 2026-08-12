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
const TAG_OFFSET: i64 = 1 << 60;
const TAGGED_NEGATIVE_INFINITY: i64 = i64::MIN;
const TAGGED_ZERO: i64 = 0;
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

/// Maps a batch into one order-preserving tagged-key stream using SIMD.
///
/// `tagged` must be empty. Natural integer order of the tags is numeric bucket
/// order: negative infinity, finite negatives, zero, finite positives, positive
/// infinity. Normal finite lanes are classified entirely in vectors; only lanes
/// selected by the fallback mask call the exact scalar mapper. Tags are left
/// unsorted for the batch layer to sort and run-length encode directly.
///
/// On error, `tagged` may contain partial output, but the owning sketch is
/// untouched; [`BatchWorkspace`](crate::BatchWorkspace) clears it before reuse.
pub(crate) fn partition(mapping: &Mapping, values: &[f64], tagged: &mut Vec<i64>) -> Result<u64> {
    let chunks = values.chunks_exact(LANES);
    let remainder = chunks.remainder();
    let mut zero_count = 0_u64;
    tagged.reserve(values.len());

    for chunk in chunks {
        let input = Simd::<f64, LANES>::from_slice(chunk);
        let classified = classify(mapping, input);
        let exceptional = classified.fallback | classified.zero;
        let safe_indices = exceptional.select(Simd::splat(0), classified.indices);
        let positive_tags = safe_indices + Simd::splat(TAG_OFFSET);
        let negative_tags = Simd::splat(-TAG_OFFSET) - safe_indices;
        let negative = (input.to_bits() >> Simd::splat(63)).simd_eq(Simd::splat(1));
        let mut tags = negative.select(negative_tags, positive_tags).to_array();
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

/// Encodes a bucket so signed integer order equals numeric bucket order.
///
/// [`TAG_OFFSET`] separates finite negative and positive domains around zero.
/// Signed infinities use `i64` extrema. Zero is omitted from scalar remainders
/// and represented by [`TAGGED_ZERO`] in full SIMD vectors.
fn tag_key(key: BucketKey) -> Option<i64> {
    match key {
        BucketKey::Zero => None,
        BucketKey::Negative(crate::mapping::INFINITY_INDEX) => Some(TAGGED_NEGATIVE_INFINITY),
        BucketKey::Positive(crate::mapping::INFINITY_INDEX) => Some(TAGGED_POSITIVE_INFINITY),
        BucketKey::Negative(index) => Some(
            (-TAG_OFFSET)
                .checked_sub(index)
                .expect("finite negative bucket index fits in the tag domain"),
        ),
        BucketKey::Positive(index) => Some(
            TAG_OFFSET
                .checked_add(index)
                .expect("finite positive bucket index fits in the tag domain"),
        ),
    }
}

/// Reverses [`tag_key`] and the SIMD zero sentinel for every valid tag.
pub(crate) fn decode_tagged(tag: i64) -> BucketKey {
    match tag {
        TAGGED_NEGATIVE_INFINITY => BucketKey::Negative(crate::mapping::INFINITY_INDEX),
        TAGGED_ZERO => BucketKey::Zero,
        TAGGED_POSITIVE_INFINITY => BucketKey::Positive(crate::mapping::INFINITY_INDEX),
        _ if tag < 0 => BucketKey::Negative(-TAG_OFFSET - tag),
        _ => BucketKey::Positive(tag - TAG_OFFSET),
    }
}

/// Splits tags by sign while preserving relative input order within each sign.
///
/// This is the sparse-range fallback for batch aggregation. Zero tags are skipped
/// because `partition` returns their count separately.
pub(crate) fn split_tagged(tagged: &[i64], negative: &mut Vec<i64>, positive: &mut Vec<i64>) {
    negative.reserve(tagged.len());
    positive.reserve(tagged.len());
    for &tag in tagged {
        match decode_tagged(tag) {
            BucketKey::Negative(index) => negative.push(index),
            BucketKey::Zero => {}
            BucketKey::Positive(index) => positive.push(index),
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
        let boundary = (3.0 * mapping.ln_gamma).exp();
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
    fn tagged_keys_sort_in_numeric_bucket_order() {
        let keys = [
            BucketKey::Negative(crate::mapping::INFINITY_INDEX),
            BucketKey::Negative(456),
            BucketKey::Negative(-123),
            BucketKey::Zero,
            BucketKey::Positive(-123),
            BucketKey::Positive(456),
            BucketKey::Positive(crate::mapping::INFINITY_INDEX),
        ];
        let tags: Vec<_> = keys
            .iter()
            .copied()
            .map(|key| tag_key(key).unwrap_or(TAGGED_ZERO))
            .collect();

        assert!(tags.windows(2).all(|pair| pair[0] < pair[1]));
        for (&key, tag) in keys.iter().zip(tags) {
            assert_eq!(decode_tagged(tag), key);
        }
    }

    #[test]
    fn minimum_error_finite_indices_fit_tag_domains() {
        let mapping = Mapping::new(crate::mapping::MIN_ERROR).unwrap();
        let (minimum, maximum) = mapping.finite_index_bounds();

        for index in [minimum, maximum] {
            let negative = tag_key(BucketKey::Negative(index)).unwrap();
            let positive = tag_key(BucketKey::Positive(index)).unwrap();
            assert!(TAGGED_NEGATIVE_INFINITY < negative && negative < 0);
            assert!(0 < positive && positive < TAGGED_POSITIVE_INFINITY);
            assert_eq!(decode_tagged(negative), BucketKey::Negative(index));
            assert_eq!(decode_tagged(positive), BucketKey::Positive(index));
        }
    }
}
