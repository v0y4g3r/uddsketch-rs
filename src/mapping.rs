#[cfg(feature = "simd")]
pub(crate) mod simd;

use crate::{BucketKey, Error, Result};

pub(crate) const MIN_ERROR: f64 = 1e-12;
pub(crate) const INFINITY_INDEX: i64 = i64::MAX;
const MAX_COMPACTIONS: u8 = 63;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mapping {
    pub(crate) initial_error: f64,
    pub(crate) current_error: f64,
    pub(crate) gamma: f64,
    pub(crate) inv_ln_gamma: f64,
    pub(crate) compactions: u8,
}

impl Mapping {
    pub(crate) fn new(initial_error: f64) -> Result<Self> {
        if !initial_error.is_finite() || !(MIN_ERROR..1.0).contains(&initial_error) {
            return Err(Error::InvalidConfig(
                "initial error must be finite and in [1e-12, 1)",
            ));
        }
        let gamma = (1.0 + initial_error) / (1.0 - initial_error);
        Ok(Self {
            initial_error,
            current_error: initial_error,
            gamma,
            inv_ln_gamma: gamma.ln().recip(),
            compactions: 0,
        })
    }

    pub(crate) fn from_parts(initial_error: f64, compactions: u8) -> Result<Self> {
        let mut mapping = Self::new(initial_error)?;
        for _ in 0..compactions {
            mapping.compact()?;
        }
        Ok(mapping)
    }

    pub(crate) fn compact(&mut self) -> Result<()> {
        if self.compactions >= MAX_COMPACTIONS {
            return Err(Error::TooManyCompactions);
        }
        self.compactions += 1;
        self.inv_ln_gamma *= 0.5;
        self.gamma *= self.gamma;
        let alpha = self.current_error;
        self.current_error = 2.0 * alpha / (1.0 + alpha * alpha);
        Ok(())
    }

    pub(crate) fn key(&self, value: f64) -> Result<BucketKey> {
        if value.is_nan() {
            return Err(Error::InvalidInput("NaN values are not supported"));
        }
        if value == 0.0 {
            return Ok(BucketKey::Zero);
        }

        let index = if value.is_infinite() {
            INFINITY_INDEX
        } else {
            (value.abs().ln() * self.inv_ln_gamma).ceil() as i64
        };
        if value.is_sign_negative() {
            Ok(BucketKey::Negative(index))
        } else {
            Ok(BucketKey::Positive(index))
        }
    }

    pub(crate) fn finite_index_bounds(&self) -> (i64, i64) {
        let minimum = (f64::from_bits(1).ln() * self.inv_ln_gamma).ceil() as i64;
        let maximum = (f64::MAX.ln() * self.inv_ln_gamma).ceil() as i64;
        (minimum, maximum)
    }

    pub(crate) fn is_attainable_index(&self, index: i64) -> bool {
        if index == INFINITY_INDEX {
            return true;
        }
        let bounds = self.finite_index_bounds();
        if !(bounds.0..=bounds.1).contains(&index) {
            return false;
        }
        let minimum_normal_index = (f64::MIN_POSITIVE.ln() * self.inv_ln_gamma).ceil() as i64;
        if index >= minimum_normal_index {
            return true;
        }

        self.attainable_value(index).is_some()
    }

    fn attainable_value(&self, index: i64) -> Option<f64> {
        let representative = self.gamma.powf(index as f64 - 1.0) * (1.0 + self.current_error);
        let lower = self.gamma.powf(index as f64 - 1.0);
        let upper = self.gamma.powf(index as f64);
        [
            representative,
            representative.next_down(),
            representative.next_up(),
            lower,
            lower.next_up(),
            upper,
            upper.next_down(),
            f64::from_bits(1),
            f64::MAX,
        ]
        .into_iter()
        .filter(|candidate| candidate.is_finite() && *candidate > 0.0)
        .find(|candidate| {
            matches!(self.key(*candidate), Ok(BucketKey::Positive(candidate_index)) if candidate_index == index)
        })
    }

    pub(crate) fn bucket_value(&self, key: BucketKey) -> f64 {
        match key {
            BucketKey::Zero => 0.0,
            BucketKey::Positive(INFINITY_INDEX) => f64::INFINITY,
            BucketKey::Negative(INFINITY_INDEX) => f64::NEG_INFINITY,
            BucketKey::Positive(index) => self.finite_bucket_value(index),
            BucketKey::Negative(index) => -self.finite_bucket_value(index),
        }
    }

    fn finite_bucket_value(&self, index: i64) -> f64 {
        let representative = self.gamma.powf(index as f64 - 1.0) * (1.0 + self.current_error);
        if representative.is_finite()
            && representative > 0.0
            && matches!(self.key(representative), Ok(BucketKey::Positive(candidate)) if candidate == index)
        {
            return representative;
        }
        self.attainable_value(index)
            .unwrap_or_else(|| representative.clamp(f64::from_bits(1), f64::MAX))
    }
}
