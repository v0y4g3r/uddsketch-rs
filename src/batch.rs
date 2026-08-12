use std::mem::size_of;

use crate::store::{Bucket, BucketStore};
use crate::{BucketKey, Error, Result, UddSketch};

const BATCH_THRESHOLD: usize = 32;
#[cfg(feature = "simd")]
const DENSE_TAG_RANGE_LIMIT: usize = 1 << 16;

/// Reusable scratch storage for batch ingestion.
#[derive(Debug, Default)]
pub struct BatchWorkspace {
    tagged_keys: Vec<i64>,
    tagged_counts: Vec<u64>,
    negative_keys: Vec<i64>,
    positive_keys: Vec<i64>,
    negative_runs: Vec<Bucket>,
    positive_runs: Vec<Bucket>,
}

impl BatchWorkspace {
    /// Clears logical contents while retaining all scratch allocations for reuse.
    fn clear(&mut self) {
        self.tagged_keys.clear();
        self.tagged_counts.clear();
        self.negative_keys.clear();
        self.positive_keys.clear();
        self.negative_runs.clear();
        self.positive_runs.clear();
    }

    /// Returns heap bytes retained by the workspace.
    pub fn allocated_size(&self) -> usize {
        (self.tagged_keys.capacity()
            + self.negative_keys.capacity()
            + self.positive_keys.capacity())
            * size_of::<i64>()
            + self.tagged_counts.capacity() * size_of::<u64>()
            + (self.negative_runs.capacity() + self.positive_runs.capacity()) * size_of::<Bucket>()
    }

    /// Reduces every scratch buffer to at most `capacity` elements.
    pub fn shrink_to(&mut self, capacity: usize) {
        self.clear();
        self.tagged_keys.shrink_to(capacity);
        self.tagged_counts.shrink_to(capacity);
        self.negative_keys.shrink_to(capacity);
        self.positive_keys.shrink_to(capacity);
        self.negative_runs.shrink_to(capacity);
        self.positive_runs.shrink_to(capacity);
    }
}

impl UddSketch {
    /// Adds a contiguous batch of values.
    pub fn add_batch(&mut self, values: &[f64]) -> Result<()> {
        self.add_batch_with_workspace(values, &mut BatchWorkspace::default())
    }

    /// Adds a batch through the exact scalar mapper.
    pub fn add_batch_scalar(&mut self, values: &[f64]) -> Result<()> {
        self.add_batch_impl(values, &mut BatchWorkspace::default(), false)
    }

    /// Adds a batch through the portable-SIMD mapper.
    #[cfg(feature = "simd")]
    pub fn add_batch_simd(&mut self, values: &[f64]) -> Result<()> {
        self.add_batch_impl(values, &mut BatchWorkspace::default(), true)
    }

    /// Adds a batch using caller-owned reusable scratch storage.
    pub fn add_batch_with_workspace(
        &mut self,
        values: &[f64],
        workspace: &mut BatchWorkspace,
    ) -> Result<()> {
        self.add_batch_impl(values, workspace, false)
    }

    /// Maps, sorts, run-length encodes, and merges one batch transactionally.
    ///
    /// All fallible work is applied to a clone and `self` is replaced only after
    /// mapping, count arithmetic, merge, and any required compaction succeed.
    /// Scalar and sparse-SIMD batches sort signed partitions in `O(n log n)`;
    /// compact SIMD tag ranges use dense counting in `O(n + range)`. Both paths
    /// retain `O(n)` scratch capacity.
    fn add_batch_impl(
        &mut self,
        values: &[f64],
        workspace: &mut BatchWorkspace,
        use_simd: bool,
    ) -> Result<()> {
        if values.iter().any(|value| value.is_nan()) {
            return Err(Error::InvalidInput("NaN values are not supported"));
        }
        let batch_count = u64::try_from(values.len()).map_err(|_| Error::CountOverflow)?;
        let new_count = self
            .count
            .checked_add(batch_count)
            .ok_or(Error::CountOverflow)?;
        if values.len() < BATCH_THRESHOLD {
            let mut next = self.clone();
            for &value in values {
                next.add(value)?;
            }
            *self = next;
            return Ok(());
        }

        workspace.clear();
        let mut new_sum = self.sum;
        for &value in values {
            new_sum += value;
        }
        #[cfg(feature = "simd")]
        let zero_count = if use_simd {
            let zero_count =
                crate::mapping::simd::partition(&self.mapping, values, &mut workspace.tagged_keys)?;
            if !Self::try_aggregate_dense_tags(
                &workspace.tagged_keys,
                &mut workspace.tagged_counts,
                &mut workspace.negative_runs,
                &mut workspace.positive_runs,
            ) {
                crate::mapping::simd::split_tagged(
                    &workspace.tagged_keys,
                    &mut workspace.negative_keys,
                    &mut workspace.positive_keys,
                );
                Self::sort_and_aggregate_scalar(workspace);
            }
            zero_count
        } else {
            let zero_count = self.partition_scalar(values, workspace)?;
            Self::sort_and_aggregate_scalar(workspace);
            zero_count
        };
        #[cfg(not(feature = "simd"))]
        let zero_count = {
            let _ = use_simd;
            let zero_count = self.partition_scalar(values, workspace)?;
            Self::sort_and_aggregate_scalar(workspace);
            zero_count
        };

        let incoming = BucketStore {
            negative: workspace.negative_runs.clone(),
            zero_count,
            positive: workspace.positive_runs.clone(),
        };
        let mut next = self.clone();
        next.buckets = next.buckets.merge(&incoming)?;
        next.count = new_count;
        next.sum = new_sum;
        while next.bucket_count() > next.max_buckets.get() as usize {
            next.compact()?;
        }
        *self = next;
        Ok(())
    }

    /// Maps values exactly and appends nonzero indices to the signed key buffers.
    ///
    /// The caller must clear `workspace` first. Negative keys are not ordered yet;
    /// zeroes are returned separately so they do not occupy scratch elements.
    fn partition_scalar(&self, values: &[f64], workspace: &mut BatchWorkspace) -> Result<u64> {
        let mut zero_count = 0_u64;
        for &value in values {
            match self.mapping.key(value)? {
                BucketKey::Negative(index) => workspace.negative_keys.push(index),
                BucketKey::Zero => zero_count += 1,
                BucketKey::Positive(index) => workspace.positive_keys.push(index),
            }
        }
        Ok(zero_count)
    }

    /// Sorts scalar key partitions and run-length encodes them into bucket runs.
    fn sort_and_aggregate_scalar(workspace: &mut BatchWorkspace) {
        workspace
            .negative_keys
            .sort_unstable_by(|left, right| right.cmp(left));
        workspace.positive_keys.sort_unstable();
        Self::aggregate_keys(&workspace.negative_keys, &mut workspace.negative_runs);
        Self::aggregate_keys(&workspace.positive_keys, &mut workspace.positive_runs);
    }

    /// Run-length encodes sorted bucket indices into `output`.
    ///
    /// Equal indices must be contiguous and `output` must be empty. The function
    /// preserves the input order, which is descending for negative buckets and
    /// ascending for positive buckets.
    fn aggregate_keys(keys: &[i64], output: &mut Vec<Bucket>) {
        for &index in keys {
            if let Some(last) = output.last_mut()
                && last.index == index
            {
                last.count += 1;
                continue;
            }
            output.push(Bucket { index, count: 1 });
        }
    }

    /// Aggregates compact tag ranges with dense counters and no comparison sort.
    ///
    /// Returns `false` when finite tag spans are too sparse; the caller then uses
    /// the order-preserving sign split and comparison-sort fallback. Infinity and
    /// zero sentinels are counted outside the dense finite ranges.
    #[cfg(feature = "simd")]
    fn try_aggregate_dense_tags(
        tags: &[i64],
        counts: &mut Vec<u64>,
        negative: &mut Vec<Bucket>,
        positive: &mut Vec<Bucket>,
    ) -> bool {
        use crate::mapping::INFINITY_INDEX;

        let mut minimum_negative = 0_i64;
        let mut maximum_negative = i64::MIN;
        let mut minimum_positive = i64::MAX;
        let mut maximum_positive = 0_i64;
        let mut negative_infinity_count = 0_u64;
        let mut positive_infinity_count = 0_u64;
        for &tag in tags {
            match crate::mapping::simd::decode_tagged(tag) {
                BucketKey::Negative(INFINITY_INDEX) => negative_infinity_count += 1,
                BucketKey::Positive(INFINITY_INDEX) => positive_infinity_count += 1,
                BucketKey::Negative(_) => {
                    minimum_negative = minimum_negative.min(tag);
                    maximum_negative = maximum_negative.max(tag);
                }
                BucketKey::Positive(_) => {
                    minimum_positive = minimum_positive.min(tag);
                    maximum_positive = maximum_positive.max(tag);
                }
                BucketKey::Zero => {}
            }
        }

        let Some(negative_range) = Self::tag_range(minimum_negative, maximum_negative) else {
            return false;
        };
        let Some(positive_range) = Self::tag_range(minimum_positive, maximum_positive) else {
            return false;
        };
        let Some(total_range) = negative_range.checked_add(positive_range) else {
            return false;
        };
        let relative_limit = tags.len().saturating_mul(2).max(256);
        if total_range > relative_limit || total_range > DENSE_TAG_RANGE_LIMIT {
            return false;
        }

        counts.resize(total_range, 0);
        for &tag in tags {
            if tag > i64::MIN && tag < 0 {
                counts[(tag - minimum_negative) as usize] += 1;
            } else if tag > 0 && tag < i64::MAX {
                counts[negative_range + (tag - minimum_positive) as usize] += 1;
            }
        }

        if negative_infinity_count != 0 {
            negative.push(Bucket {
                index: INFINITY_INDEX,
                count: negative_infinity_count,
            });
        }
        for (offset, &count) in counts[..negative_range].iter().enumerate() {
            if count != 0 {
                let tag = minimum_negative + offset as i64;
                let BucketKey::Negative(index) = crate::mapping::simd::decode_tagged(tag) else {
                    unreachable!("negative tag range must decode as negative")
                };
                negative.push(Bucket { index, count });
            }
        }
        for (offset, &count) in counts[negative_range..].iter().enumerate() {
            if count != 0 {
                let tag = minimum_positive + offset as i64;
                let BucketKey::Positive(index) = crate::mapping::simd::decode_tagged(tag) else {
                    unreachable!("positive tag range must decode as positive")
                };
                positive.push(Bucket { index, count });
            }
        }
        if positive_infinity_count != 0 {
            positive.push(Bucket {
                index: INFINITY_INDEX,
                count: positive_infinity_count,
            });
        }
        true
    }

    #[cfg(feature = "simd")]
    fn tag_range(minimum: i64, maximum: i64) -> Option<usize> {
        if maximum < minimum {
            return Some(0);
        }
        usize::try_from(maximum as i128 - minimum as i128 + 1).ok()
    }
}

#[cfg(all(test, feature = "simd"))]
mod tests {
    use super::*;
    use crate::mapping::{INFINITY_INDEX, Mapping};

    #[test]
    fn dense_tags_aggregate_directly_in_store_order() {
        let mapping = Mapping::new(0.01).unwrap();
        let values = [
            f64::NEG_INFINITY,
            -2.0,
            -2.0,
            -1.0,
            0.0,
            1.0,
            2.0,
            2.0,
            f64::INFINITY,
        ];
        let mut tags = Vec::new();
        let zero_count = crate::mapping::simd::partition(&mapping, &values, &mut tags).unwrap();
        let mut counts = Vec::new();
        let mut negative = Vec::new();
        let mut positive = Vec::new();

        assert!(UddSketch::try_aggregate_dense_tags(
            &tags,
            &mut counts,
            &mut negative,
            &mut positive,
        ));
        assert_eq!(zero_count, 1);
        assert_eq!(
            negative.first(),
            Some(&Bucket {
                index: INFINITY_INDEX,
                count: 1,
            })
        );
        assert_eq!(
            positive.last(),
            Some(&Bucket {
                index: INFINITY_INDEX,
                count: 1,
            })
        );
        assert!(
            negative
                .windows(2)
                .all(|pair| pair[0].index > pair[1].index)
        );
        assert!(
            positive
                .windows(2)
                .all(|pair| pair[0].index < pair[1].index)
        );
        assert_eq!(
            negative.iter().map(|bucket| bucket.count).sum::<u64>()
                + positive.iter().map(|bucket| bucket.count).sum::<u64>()
                + zero_count,
            values.len() as u64
        );
    }

    #[test]
    fn sparse_tags_decline_dense_aggregation_without_partial_output() {
        let mapping = Mapping::new(0.01).unwrap();
        let values = [f64::from_bits(1), f64::MAX];
        let mut tags = Vec::new();
        crate::mapping::simd::partition(&mapping, &values, &mut tags).unwrap();
        let mut counts = Vec::new();
        let mut negative = Vec::new();
        let mut positive = Vec::new();

        assert!(!UddSketch::try_aggregate_dense_tags(
            &tags,
            &mut counts,
            &mut negative,
            &mut positive,
        ));
        assert!(counts.is_empty());
        assert!(negative.is_empty());
        assert!(positive.is_empty());
    }
}
