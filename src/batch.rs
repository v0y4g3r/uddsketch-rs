use std::mem::size_of;

use crate::store::{Bucket, BucketStore};
use crate::{BucketKey, Error, Result, UddSketch};

const BATCH_THRESHOLD: usize = 32;

/// Reusable scratch storage for batch ingestion.
#[derive(Debug, Default)]
pub struct BatchWorkspace {
    tagged_keys: Vec<i64>,
    negative_keys: Vec<i64>,
    positive_keys: Vec<i64>,
    negative_runs: Vec<Bucket>,
    positive_runs: Vec<Bucket>,
}

impl BatchWorkspace {
    /// Clears logical contents while retaining all scratch allocations for reuse.
    fn clear(&mut self) {
        self.tagged_keys.clear();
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
            + (self.negative_runs.capacity() + self.positive_runs.capacity()) * size_of::<Bucket>()
    }

    /// Reduces every scratch buffer to at most `capacity` elements.
    pub fn shrink_to(&mut self, capacity: usize) {
        self.clear();
        self.tagged_keys.shrink_to(capacity);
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
    /// For batches at or above [`BATCH_THRESHOLD`], the dominant cost is sorting
    /// the signed key partitions: `O(n log n)` time and `O(n)` scratch space.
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
            crate::mapping::simd::partition(
                &self.mapping,
                values,
                &mut workspace.tagged_keys,
                &mut workspace.negative_keys,
                &mut workspace.positive_keys,
            )?
        } else {
            self.partition_scalar(values, workspace)?
        };
        #[cfg(not(feature = "simd"))]
        let zero_count = {
            let _ = use_simd;
            self.partition_scalar(values, workspace)?
        };

        workspace
            .negative_keys
            .sort_unstable_by(|left, right| right.cmp(left));
        workspace.positive_keys.sort_unstable();
        Self::aggregate_keys(&workspace.negative_keys, &mut workspace.negative_runs);
        Self::aggregate_keys(&workspace.positive_keys, &mut workspace.positive_runs);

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
}
