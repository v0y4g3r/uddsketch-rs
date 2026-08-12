#[cfg(feature = "simd")]
pub(crate) mod simd;

use crate::{BucketKey, Error, Result};

pub(crate) const MIN_ERROR: f64 = 1e-12;
pub(crate) const INFINITY_INDEX: i64 = i64::MAX;
const MAX_COMPACTIONS: u8 = 63;

/// Logarithmic value-to-bucket mapping at one compaction level.
///
/// `ln_gamma` and `inv_ln_gamma` define bucket boundaries; `current_error` is
/// updated in lockstep whenever adjacent index pairs are compacted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mapping {
    pub(crate) initial_error: f64,
    pub(crate) current_error: f64,
    pub(crate) ln_gamma: f64,
    pub(crate) inv_ln_gamma: f64,
    pub(crate) compactions: u8,
}

impl Mapping {
    /// Creates an uncompacted mapping for a validated relative-error target.
    pub(crate) fn new(initial_error: f64) -> Result<Self> {
        if !initial_error.is_finite() || !(MIN_ERROR..1.0).contains(&initial_error) {
            return Err(Error::InvalidConfig(
                "initial error must be finite and in [1e-12, 1)",
            ));
        }
        // UDDSketch logarithmic mapping from Masson, Rim and Lee:
        // https://arxiv.org/abs/2004.08604
        let gamma = (1.0 + initial_error) / (1.0 - initial_error);
        let ln_gamma = gamma.ln();
        Ok(Self {
            initial_error,
            current_error: initial_error,
            ln_gamma,
            inv_ln_gamma: ln_gamma.recip(),
            compactions: 0,
        })
    }

    /// Reconstructs mapping metadata from its stable encoded representation.
    pub(crate) fn from_parts(initial_error: f64, compactions: u8) -> Result<Self> {
        let mut mapping = Self::new(initial_error)?;
        for _ in 0..compactions {
            mapping.compact()?;
        }
        Ok(mapping)
    }

    /// Advances one compaction level so old index `i` maps to `ceil(i / 2)`.
    pub(crate) fn compact(&mut self) -> Result<()> {
        if self.compactions >= MAX_COMPACTIONS {
            return Err(Error::TooManyCompactions);
        }
        self.compactions += 1;
        // Doubling ln_gamma merges adjacent logarithmic buckets; the
        // corresponding alpha update is equations (3) and (4) in the
        // UDDSketch paper: https://arxiv.org/abs/2004.08604
        //
        // Both chains are exact power-of-two scalings, so the key mapping
        // (inv_ln_gamma) and bucket representatives (ln_gamma) stay
        // self-consistent at every level within the constant 1-ulp reciprocal
        // rounding from construction. Repeatedly squaring a stored gamma
        // instead would accumulate one rounding per level and drift the two
        // apart. Exact halving also keeps the level-k key of a value equal to
        // k integer ceil-halving collapses of its level-0 key, so incremental
        // and batched ingestion agree bit for bit.
        self.ln_gamma *= 2.0;
        self.inv_ln_gamma *= 0.5;
        let alpha = self.current_error;
        self.current_error = 2.0 * alpha / (1.0 + alpha * alpha);
        Ok(())
    }

    /// Maps one value to its exact bucket key at the current compaction level.
    ///
    /// Signed zero shares the zero bucket, infinities use a stable sentinel, and
    /// NaN is rejected because it has no numeric ordering.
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
            // k = ceil(log_gamma(|value|)), the UDDSketch key mapping:
            // https://arxiv.org/abs/2004.08604
            (value.abs().ln() * self.inv_ln_gamma).ceil() as i64
        };
        if value.is_sign_negative() {
            Ok(BucketKey::Negative(index))
        } else {
            Ok(BucketKey::Positive(index))
        }
    }

    /// Returns inclusive coarse bounds for indices reachable by finite `f64`s.
    pub(crate) fn finite_index_bounds(&self) -> (i64, i64) {
        let minimum = (f64::from_bits(1).ln() * self.inv_ln_gamma).ceil() as i64;
        let maximum = (f64::MAX.ln() * self.inv_ln_gamma).ceil() as i64;
        (minimum, maximum)
    }

    /// Checks whether an index represents infinity or at least one finite `f64`.
    ///
    /// Bounds are sufficient for normal values. Sparse subnormal spacing requires
    /// probing candidate values to reject gaps that no floating-point value maps to.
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

    /// Finds a positive finite value that maps back to `index`, if one exists.
    fn attainable_value(&self, index: i64) -> Option<f64> {
        let representative = self.representative(index);
        let lower = ((index as f64 - 1.0) * self.ln_gamma).exp();
        let upper = (index as f64 * self.ln_gamma).exp();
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

    /// Returns the representative estimate for a bucket key.
    pub(crate) fn bucket_value(&self, key: BucketKey) -> f64 {
        match key {
            BucketKey::Zero => 0.0,
            BucketKey::Positive(INFINITY_INDEX) => f64::INFINITY,
            BucketKey::Negative(INFINITY_INDEX) => f64::NEG_INFINITY,
            BucketKey::Positive(index) => self.finite_bucket_value(index),
            BucketKey::Negative(index) => -self.finite_bucket_value(index),
        }
    }

    /// The nominal bucket representative `gamma^(index - 1) * (1 + alpha)`,
    /// computed as `exp((index - 1) * ln_gamma) * (1 + alpha)`, mirroring the
    /// reference C implementation's `exp(bid * log_gamma) * (1 - alpha)`.
    fn representative(&self, index: i64) -> f64 {
        ((index as f64 - 1.0) * self.ln_gamma).exp() * (1.0 + self.current_error)
    }

    /// Builds a finite representative, recovering from overflow or edge rounding.
    ///
    /// The normal formula is used when it maps back to the same bucket; extreme
    /// buckets fall back to an attainable boundary candidate.
    fn finite_bucket_value(&self, index: i64) -> f64 {
        let representative = self.representative(index);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression test: compaction must keep ln_gamma and inv_ln_gamma on
    /// exact power-of-two chains, so key() and bucket_value() stay consistent
    /// and incremental ingestion matches k-step integer collapse bit for bit.
    #[test]
    fn compaction_scales_log_chains_exactly() {
        let mut mapping = Mapping::new(0.01).unwrap();
        let initial_ln = mapping.ln_gamma;
        let initial_inv = mapping.inv_ln_gamma;
        assert_eq!(initial_inv, initial_ln.recip());
        for level in 1..=MAX_COMPACTIONS {
            mapping.compact().unwrap();
            let scale = 2.0_f64.powi(i32::from(level));
            assert_eq!(mapping.ln_gamma, initial_ln * scale);
            assert_eq!(mapping.inv_ln_gamma, initial_inv / scale);
        }
    }

    /// The initial mapping already derives the reciprocal from ln(gamma);
    /// compaction must not change that invariant at any level.
    #[test]
    fn key_mapping_and_bucket_value_stay_consistent_after_compactions() {
        let mut mapping = Mapping::new(0.001).unwrap();
        for _ in 0..10 {
            mapping.compact().unwrap();
            for index in -50..=50 {
                let representative = mapping.bucket_value(BucketKey::Positive(index));
                if representative.is_finite() && representative > 0.0 {
                    assert_eq!(
                        mapping.key(representative).unwrap(),
                        BucketKey::Positive(index)
                    );
                }
            }
        }
    }
}
