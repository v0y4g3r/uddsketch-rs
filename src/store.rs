use crate::mapping::INFINITY_INDEX;
use crate::{BucketKey, Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bucket {
    pub(crate) index: i64,
    pub(crate) count: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BucketStore {
    pub(crate) negative: Vec<Bucket>,
    pub(crate) zero_count: u64,
    pub(crate) positive: Vec<Bucket>,
}

impl BucketStore {
    pub(crate) fn increment(&mut self, key: BucketKey) -> Result<()> {
        match key {
            BucketKey::Negative(index) => Self::increment_sorted(&mut self.negative, index, true),
            BucketKey::Zero => {
                self.zero_count = self.zero_count.checked_add(1).ok_or(Error::CountOverflow)?;
                Ok(())
            }
            BucketKey::Positive(index) => Self::increment_sorted(&mut self.positive, index, false),
        }
    }

    fn increment_sorted(buckets: &mut Vec<Bucket>, index: i64, descending: bool) -> Result<()> {
        let found = buckets.binary_search_by(|bucket| {
            let order = bucket.index.cmp(&index);
            if descending { order.reverse() } else { order }
        });
        match found {
            Ok(position) => {
                buckets[position].count = buckets[position]
                    .count
                    .checked_add(1)
                    .ok_or(Error::CountOverflow)?;
            }
            Err(position) => buckets.insert(position, Bucket { index, count: 1 }),
        }
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        self.negative.len() + usize::from(self.zero_count != 0) + self.positive.len()
    }

    pub(crate) fn merge(&self, other: &Self) -> Result<Self> {
        Ok(Self {
            negative: Self::merge_buckets(&self.negative, &other.negative, true)?,
            zero_count: self
                .zero_count
                .checked_add(other.zero_count)
                .ok_or(Error::CountOverflow)?,
            positive: Self::merge_buckets(&self.positive, &other.positive, false)?,
        })
    }

    fn merge_buckets(left: &[Bucket], right: &[Bucket], descending: bool) -> Result<Vec<Bucket>> {
        let mut merged = Vec::with_capacity(left.len() + right.len());
        let (mut left_pos, mut right_pos) = (0, 0);
        while left_pos < left.len() && right_pos < right.len() {
            let left_bucket = left[left_pos];
            let right_bucket = right[right_pos];
            let order = left_bucket.index.cmp(&right_bucket.index);
            let order = if descending { order.reverse() } else { order };
            match order {
                std::cmp::Ordering::Less => {
                    merged.push(left_bucket);
                    left_pos += 1;
                }
                std::cmp::Ordering::Greater => {
                    merged.push(right_bucket);
                    right_pos += 1;
                }
                std::cmp::Ordering::Equal => {
                    merged.push(Bucket {
                        index: left_bucket.index,
                        count: left_bucket
                            .count
                            .checked_add(right_bucket.count)
                            .ok_or(Error::CountOverflow)?,
                    });
                    left_pos += 1;
                    right_pos += 1;
                }
            }
        }
        merged.extend_from_slice(&left[left_pos..]);
        merged.extend_from_slice(&right[right_pos..]);
        Ok(merged)
    }

    pub(crate) fn compact(&mut self) {
        Self::compact_buckets(&mut self.negative);
        Self::compact_buckets(&mut self.positive);
    }

    fn compact_buckets(buckets: &mut Vec<Bucket>) {
        let mut write = 0;
        for read in 0..buckets.len() {
            let bucket = buckets[read];
            let index = if bucket.index == INFINITY_INDEX {
                INFINITY_INDEX
            } else if bucket.index > 0 {
                (bucket.index + 1) / 2
            } else {
                bucket.index / 2
            };
            if write > 0 && buckets[write - 1].index == index {
                buckets[write - 1].count += bucket.count;
            } else {
                buckets[write] = Bucket {
                    index,
                    count: bucket.count,
                };
                write += 1;
            }
        }
        buckets.truncate(write);
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (BucketKey, u64)> + '_ {
        let negative = self
            .negative
            .iter()
            .map(|bucket| (BucketKey::Negative(bucket.index), bucket.count));
        let zero = (self.zero_count != 0).then_some((BucketKey::Zero, self.zero_count));
        let positive = self
            .positive
            .iter()
            .map(|bucket| (BucketKey::Positive(bucket.index), bucket.count));
        negative.chain(zero).chain(positive)
    }
}
