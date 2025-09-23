use std::simd::Simd;
use std::simd::prelude::*;

use crate::mapping::Mapping;
use crate::{BucketKey, Result};

const LANES: usize = 8;
const LN_ABSOLUTE_ERROR: f64 = 1.0e-12;
const MANTISSA_MASK: u64 = 0x000f_ffff_ffff_ffff;
const ONE_BITS: u64 = 0x3ff0_0000_0000_0000;
const EXPONENT_MASK: u64 = 0x7ff;
const LN_2_HIGH: f64 = 6.931_471_803_691_238e-1;
const LN_2_LOW: f64 = 1.908_214_929_270_587_7e-10;
const SQRT_2: f64 = std::f64::consts::SQRT_2;

pub(crate) fn partition(
    mapping: &Mapping,
    values: &[f64],
    negative: &mut Vec<i64>,
    positive: &mut Vec<i64>,
) -> Result<u64> {
    let mut zero_count = 0_u64;
    let chunks = values.chunks_exact(LANES);
    let remainder = chunks.remainder();
    for chunk in chunks {
        let input = Simd::<f64, LANES>::from_slice(chunk);
        let approximate_ln = approximate_ln_abs(input);
        let approximate_coordinates = approximate_ln * Simd::splat(mapping.inv_ln_gamma);
        let coordinates = approximate_coordinates.to_array();
        for lane in 0..LANES {
            emit_key(
                mapping,
                chunk[lane],
                coordinates[lane],
                negative,
                positive,
                &mut zero_count,
            )?;
        }
    }
    for &value in remainder {
        emit_scalar(mapping.key(value)?, negative, positive, &mut zero_count);
    }
    Ok(zero_count)
}

fn emit_key(
    mapping: &Mapping,
    value: f64,
    approximate_coordinate: f64,
    negative: &mut Vec<i64>,
    positive: &mut Vec<i64>,
    zero_count: &mut u64,
) -> Result<()> {
    let bits = value.to_bits();
    let raw_exponent = (bits >> 52) & EXPONENT_MASK;
    let coordinate_error = LN_ABSOLUTE_ERROR * mapping.inv_ln_gamma.abs()
        + approximate_coordinate.abs() * f64::EPSILON * 8.0;
    let boundary_distance = (approximate_coordinate - approximate_coordinate.round()).abs();
    let needs_scalar = raw_exponent == 0
        || raw_exponent == EXPONENT_MASK
        || !approximate_coordinate.is_finite()
        || coordinate_error >= 0.25
        || boundary_distance <= coordinate_error;

    let key = if needs_scalar {
        mapping.key(value)?
    } else {
        let index = approximate_coordinate.ceil() as i64;
        if value.is_sign_negative() {
            BucketKey::Negative(index)
        } else {
            BucketKey::Positive(index)
        }
    };
    emit_scalar(key, negative, positive, zero_count);
    Ok(())
}

fn emit_scalar(
    key: BucketKey,
    negative: &mut Vec<i64>,
    positive: &mut Vec<i64>,
    zero_count: &mut u64,
) {
    match key {
        BucketKey::Negative(index) => negative.push(index),
        BucketKey::Zero => *zero_count += 1,
        BucketKey::Positive(index) => positive.push(index),
    }
}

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
