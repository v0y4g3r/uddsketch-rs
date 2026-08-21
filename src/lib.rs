#![forbid(unsafe_code)]
#![cfg_attr(feature = "simd", feature(portable_simd))]
#![doc = include_str!("../README.md")]

mod batch;
mod codec;
mod encoded;
mod error;
mod mapping;
#[cfg(feature = "serde")]
mod serde_impl;
mod store;

use std::num::NonZeroU32;

pub use batch::BatchWorkspace;
pub use codec::EncodeOptions;
pub use encoded::{DecodeLimits, EncodedBuckets, UddSketchRef};
pub use error::{DecodeError, Error, Result};
use mapping::Mapping;
use store::BucketStore;

/// Identifies a bucket in numeric iteration order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BucketKey {
    Negative(i64),
    Zero,
    Positive(i64),
}

/// A relative-error quantile sketch with a bounded number of buckets.
#[derive(Clone, Debug)]
pub struct UddSketch {
    buckets: BucketStore,
    max_buckets: NonZeroU32,
    mapping: Mapping,
    count: u64,
    sum: f64,
}

impl PartialEq for UddSketch {
    fn eq(&self, other: &Self) -> bool {
        self.buckets == other.buckets
            && self.max_buckets == other.max_buckets
            && self.mapping == other.mapping
            && self.count == other.count
            && self.sum.to_bits() == other.sum.to_bits()
    }
}

impl UddSketch {
    /// Creates an empty sketch.
    pub fn new(max_buckets: u32, initial_error: f64) -> Result<Self> {
        if max_buckets < 7 {
            return Err(Error::InvalidConfig(
                "max buckets must be at least seven to represent finite and infinite signed values plus zero",
            ));
        }
        let max_buckets = NonZeroU32::new(max_buckets).expect("validated nonzero bucket limit");
        Ok(Self {
            buckets: BucketStore::default(),
            max_buckets,
            mapping: Mapping::new(initial_error)?,
            count: 0,
            sum: 0.0,
        })
    }

    /// Returns the configured maximum number of buckets.
    pub fn max_buckets(&self) -> u32 {
        self.max_buckets.get()
    }

    /// Returns the error requested when the sketch was created.
    pub fn initial_error(&self) -> f64 {
        self.mapping.initial_error
    }

    /// Adds one value to the sketch.
    pub fn add(&mut self, value: f64) -> Result<()> {
        let key = self.mapping.key(value)?;
        let count = self.count.checked_add(1).ok_or(Error::CountOverflow)?;
        self.buckets.increment(key)?;
        self.count = count;
        self.sum += value;
        while self.bucket_count() > self.max_buckets.get() as usize {
            self.compact()?;
        }
        Ok(())
    }

    /// Merges another sketch with identical initial configuration.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if self.max_buckets != other.max_buckets {
            return Err(Error::IncompatibleSketch("maximum bucket counts differ"));
        }
        if self.mapping.initial_error.to_bits() != other.mapping.initial_error.to_bits() {
            return Err(Error::IncompatibleSketch("initial errors differ"));
        }
        if other.count == 0 {
            return Ok(());
        }
        if self.count == 0 {
            *self = other.clone();
            return Ok(());
        }

        let count = self
            .count
            .checked_add(other.count)
            .ok_or(Error::CountOverflow)?;
        let mut left = self.clone();
        let mut right = other.clone();
        while left.times_compacted() < right.times_compacted() {
            left.compact()?;
        }
        while right.times_compacted() < left.times_compacted() {
            right.compact()?;
        }

        left.buckets = left.buckets.merge(&right.buckets)?;
        left.count = count;
        left.sum += right.sum;
        while left.bucket_count() > left.max_buckets.get() as usize {
            left.compact()?;
        }
        *self = left;
        Ok(())
    }

    /// Compacts adjacent logarithmic buckets once.
    pub fn compact(&mut self) -> Result<()> {
        self.mapping.compact()?;
        self.buckets.compact();
        Ok(())
    }

    /// Returns the current maximum relative error.
    pub fn max_error(&self) -> f64 {
        self.mapping.current_error
    }

    /// Returns the number of compactions performed.
    pub fn times_compacted(&self) -> u8 {
        self.mapping.compactions
    }

    /// Returns the number of values added to the sketch.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Returns the sum of all input values.
    pub fn sum(&self) -> f64 {
        self.sum
    }

    /// Returns the arithmetic mean, or `None` for an empty sketch.
    pub fn mean(&self) -> Option<f64> {
        (self.count != 0).then(|| self.sum / self.count as f64)
    }

    /// Returns heap bytes reserved by owned bucket vectors.
    pub fn heap_size(&self) -> usize {
        (self.buckets.negative.capacity() + self.buckets.positive.capacity())
            * std::mem::size_of::<store::Bucket>()
    }

    /// Returns the sketch structure plus its owned heap capacity in bytes.
    pub fn allocated_size(&self) -> usize {
        std::mem::size_of_val(self) + self.heap_size()
    }

    /// Returns the number of populated buckets.
    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    /// Iterates over populated buckets in numeric order.
    pub fn buckets(&self) -> impl Iterator<Item = (BucketKey, u64)> + '_ {
        self.buckets.iter()
    }

    /// Estimates a value at `quantile` using the nearest-rank definition.
    pub fn quantile(&self, quantile: f64) -> Result<Option<f64>> {
        if !quantile.is_finite() || !(0.0..=1.0).contains(&quantile) {
            return Err(Error::InvalidQuantile);
        }
        if self.count == 0 {
            return Ok(None);
        }

        let target = nearest_rank(self.count, quantile);
        let mut seen = 0_u64;
        for (key, count) in self.buckets() {
            seen += count;
            if seen >= target {
                return Ok(Some(self.mapping.bucket_value(key)));
            }
        }
        unreachable!("bucket counts must equal the sketch count")
    }

    /// Estimates the quantile rank of `value` using bucket midpoints.
    ///
    /// UDDSketch retains a count for each bucket, but not the ordering of values
    /// within a bucket. If buckets below `value` contain `below` values and the
    /// bucket containing `value` has count `matching`, this method returns
    /// `(below + matching / 2.0) / total`. Values that map to the same
    /// bucket therefore have the same estimated rank.
    ///
    /// A query below every populated bucket returns `0.0`, and a query above
    /// every populated bucket returns `1.0`. An empty sketch returns `None`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when `value` is NaN and the sketch is
    /// non-empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use uddsketch::UddSketch;
    ///
    /// let mut sketch = UddSketch::new(128, 0.01)?;
    /// sketch.add_batch(&[1.0, 2.0, 3.0, 100.0])?;
    ///
    /// // Two values are below 3.0, and its bucket contributes half a count.
    /// assert_eq!(sketch.rank(3.0)?, Some(0.625));
    /// assert_eq!(sketch.rank(-1.0)?, Some(0.0));
    /// assert_eq!(sketch.rank(1_000.0)?, Some(1.0));
    /// # Ok::<(), uddsketch::Error>(())
    /// ```
    pub fn rank(&self, value: f64) -> Result<Option<f64>> {
        if self.count == 0 {
            return Ok(None);
        }
        let target = self.mapping.key(value)?;
        let mut below = 0.0;
        for (key, count) in self.buckets() {
            if bucket_key_cmp(key, target).is_lt() {
                below += count as f64;
            } else {
                if key == target {
                    below += count as f64 / 2.0;
                }
                return Ok(Some(below / self.count as f64));
            }
        }
        Ok(Some(1.0))
    }
}

/// Computes the one-based nearest-rank target without converting `count` to `f64`.
///
/// Decomposing the binary64 quantile into an integer significand and power-of-two
/// denominator preserves exact rank decisions when `count` exceeds `2^53`.
fn nearest_rank(count: u64, quantile: f64) -> u64 {
    if quantile == 1.0 {
        return count;
    }
    let bits = quantile.to_bits();
    let raw_exponent = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    let (significand, shift) = if raw_exponent == 0 {
        (fraction, 1074)
    } else {
        ((1_u64 << 52) | fraction, 1075 - raw_exponent)
    };
    let product = count as u128 * significand as u128;
    let floor = if shift >= 128 {
        0
    } else {
        (product >> shift) as u64
    };
    floor.saturating_add(1).min(count)
}

/// Orders bucket keys by represented numeric values, not enum discriminants.
fn bucket_key_cmp(left: BucketKey, right: BucketKey) -> std::cmp::Ordering {
    use BucketKey::{Negative, Positive, Zero};
    match (left, right) {
        (Negative(a), Negative(b)) => a.cmp(&b).reverse(),
        (Positive(a), Positive(b)) => a.cmp(&b),
        (Negative(_), Zero | Positive(_)) | (Zero, Positive(_)) => std::cmp::Ordering::Less,
        (Zero | Positive(_), Negative(_)) | (Positive(_), Zero) => std::cmp::Ordering::Greater,
        (Zero, Zero) => std::cmp::Ordering::Equal,
    }
}
