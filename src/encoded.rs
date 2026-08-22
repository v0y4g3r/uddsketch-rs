use std::num::NonZeroU32;

use crate::codec::{
    EncodeOptions, FLAG_CRC32C, HEADER_LEN, Header, Reader, put_varint, varint_len,
    verify_checksum, zigzag_decode, zigzag_encode,
};
use crate::mapping::Mapping;
use crate::store::{Bucket, BucketStore};
use crate::{BucketKey, DecodeError, Error, Result, UddSketch};

/// Resource limits applied while validating an encoded sketch.
#[derive(Clone, Copy, Debug)]
pub struct DecodeLimits {
    pub max_bytes: usize,
    pub max_buckets: u32,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            max_bytes: 64 * 1024 * 1024,
            max_buckets: 1_000_000,
        }
    }
}

/// A validated, borrowed view of an encoded UDDSketch.
#[derive(Clone, Copy, Debug)]
pub struct UddSketchRef<'a> {
    header: Header,
    negative: &'a [u8],
    negative_count: usize,
    zero_count: u64,
    positive: &'a [u8],
    positive_count: usize,
}

impl UddSketch {
    /// Encodes this sketch into a newly allocated canonical byte vector.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut encoded = Vec::with_capacity(self.encoded_len());
        self.encode_into(&mut encoded)?;
        Ok(encoded)
    }

    /// Appends this sketch's canonical encoding to `destination`.
    pub fn encode_into(&self, destination: &mut Vec<u8>) -> Result<()> {
        self.encode_into_with_options(destination, EncodeOptions::default())
    }

    /// Appends an encoding using explicit codec options.
    pub fn encode_into_with_options(
        &self,
        destination: &mut Vec<u8>,
        options: EncodeOptions,
    ) -> Result<()> {
        if options.checksum && !cfg!(feature = "crc32c") {
            return Err(Error::InvalidConfig(
                "CRC32C support is disabled at compile time",
            ));
        }
        let start = destination.len();
        destination.resize(start + HEADER_LEN, 0);
        let result = (|| {
            put_varint(destination, self.buckets.negative.len() as u64);
            put_varint(destination, self.buckets.zero_count);
            put_varint(destination, self.buckets.positive.len() as u64);
            encode_section(destination, &self.buckets.negative, true)?;
            encode_section(destination, &self.buckets.positive, false)?;

            let payload = &destination[start + HEADER_LEN..];
            let payload_len = u32::try_from(payload.len())
                .map_err(|_| Error::InvalidInput("encoded payload exceeds u32 length"))?;
            let checksum = if options.checksum {
                #[cfg(feature = "crc32c")]
                {
                    crc32c::crc32c(payload)
                }
                #[cfg(not(feature = "crc32c"))]
                {
                    unreachable!("checked above")
                }
            } else {
                0
            };
            let header = Header {
                flags: if options.checksum { FLAG_CRC32C } else { 0 },
                compactions: self.mapping.compactions,
                max_buckets: self.max_buckets.get(),
                bucket_count: u32::try_from(self.bucket_count())
                    .map_err(|_| Error::InvalidInput("too many buckets to encode"))?,
                initial_error: self.mapping.initial_error,
                count: self.count,
                sum: self.sum,
                payload_len,
                checksum,
            };
            header.write(&mut destination[start..start + HEADER_LEN]);
            Ok(())
        })();
        if result.is_err() {
            destination.truncate(start);
        }
        result
    }

    /// Returns the exact size of the default canonical encoding.
    pub fn encoded_len(&self) -> usize {
        HEADER_LEN
            + varint_len(self.buckets.negative.len() as u64)
            + varint_len(self.buckets.zero_count)
            + varint_len(self.buckets.positive.len() as u64)
            + section_len(&self.buckets.negative, true)
            + section_len(&self.buckets.positive, false)
    }

    /// Decodes an owned sketch from canonical bytes.
    pub fn decode(input: &[u8]) -> Result<Self> {
        let view = UddSketchRef::parse(input)?;
        let mut negative = Vec::with_capacity(view.negative_count);
        let mut positive = Vec::with_capacity(view.positive_count);
        for entry in view.buckets() {
            let (key, count) = entry?;
            match key {
                BucketKey::Negative(index) => negative.push(Bucket { index, count }),
                BucketKey::Zero => {}
                BucketKey::Positive(index) => positive.push(Bucket { index, count }),
            }
        }
        Ok(Self {
            buckets: BucketStore {
                negative,
                zero_count: view.zero_count,
                positive,
            },
            max_buckets: NonZeroU32::new(view.header.max_buckets)
                .expect("validated nonzero max buckets"),
            mapping: Mapping::from_parts(view.header.initial_error, view.header.compactions)?,
            count: view.header.count,
            sum: view.header.sum,
        })
    }
}

impl<'a> UddSketchRef<'a> {
    /// Parses and validates bytes with conservative default resource limits.
    pub fn parse(input: &'a [u8]) -> Result<Self> {
        Self::parse_with_limits(input, DecodeLimits::default())
    }

    /// Parses and validates bytes using caller-provided resource limits.
    pub fn parse_with_limits(input: &'a [u8], limits: DecodeLimits) -> Result<Self> {
        if input.len() > limits.max_bytes {
            return Err(DecodeError::LimitExceeded.into());
        }
        let header = Header::parse(input)?;
        if header.max_buckets < 7 {
            return Err(DecodeError::Invalid("max buckets is below seven").into());
        }
        if header.max_buckets > limits.max_buckets || header.bucket_count > limits.max_buckets {
            return Err(DecodeError::LimitExceeded.into());
        }
        let mapping = Mapping::from_parts(header.initial_error, header.compactions)
            .map_err(|_| DecodeError::Invalid("invalid mapping metadata"))?;

        let expected_len = HEADER_LEN
            .checked_add(header.payload_len as usize)
            .ok_or(DecodeError::Invalid("payload length overflow"))?;
        if input.len() < expected_len {
            return Err(DecodeError::Truncated.into());
        }
        if input.len() != expected_len {
            return Err(DecodeError::Invalid("unexpected trailing bytes").into());
        }
        let payload = &input[HEADER_LEN..];
        verify_checksum(header, payload)?;

        let mut reader = Reader::new(payload);
        let negative_count =
            usize::try_from(reader.read_varint()?).map_err(|_| DecodeError::LimitExceeded)?;
        let zero_count = reader.read_varint()?;
        let positive_count =
            usize::try_from(reader.read_varint()?).map_err(|_| DecodeError::LimitExceeded)?;
        if negative_count > limits.max_buckets as usize
            || positive_count > limits.max_buckets as usize
        {
            return Err(DecodeError::LimitExceeded.into());
        }

        let negative_start = reader.position();
        let negative_sum = validate_section(&mut reader, negative_count, true, &mapping)?;
        let negative_end = reader.position();
        let positive_start = reader.position();
        let positive_sum = validate_section(&mut reader, positive_count, false, &mapping)?;
        let positive_end = reader.position();
        if positive_end != payload.len() {
            return Err(DecodeError::Invalid("unexpected payload bytes").into());
        }

        let populated = negative_count
            .checked_add(usize::from(zero_count != 0))
            .and_then(|value| value.checked_add(positive_count))
            .ok_or(DecodeError::Invalid("bucket count overflow"))?;
        if populated != header.bucket_count as usize || populated > header.max_buckets as usize {
            return Err(DecodeError::Invalid("bucket count mismatch").into());
        }
        let decoded_count = negative_sum
            .checked_add(zero_count)
            .and_then(|value| value.checked_add(positive_sum))
            .ok_or(DecodeError::Invalid("value count overflow"))?;
        if decoded_count != header.count {
            return Err(DecodeError::Invalid("value count mismatch").into());
        }
        if header.count == 0 && header.sum.to_bits() != 0.0_f64.to_bits() {
            return Err(DecodeError::Invalid("empty sketch sum is not positive zero").into());
        }

        Ok(Self {
            header,
            negative: &payload[negative_start..negative_end],
            negative_count,
            zero_count,
            positive: &payload[positive_start..positive_end],
            positive_count,
        })
    }

    pub fn max_buckets(&self) -> u32 {
        self.header.max_buckets
    }

    pub fn initial_error(&self) -> f64 {
        self.header.initial_error
    }

    pub fn times_compacted(&self) -> u8 {
        self.header.compactions
    }

    pub fn count(&self) -> u64 {
        self.header.count
    }

    pub fn sum(&self) -> f64 {
        self.header.sum
    }

    pub fn bucket_count(&self) -> usize {
        self.header.bucket_count as usize
    }

    pub fn max_error(&self) -> Result<f64> {
        Ok(Mapping::from_parts(self.header.initial_error, self.header.compactions)?.current_error)
    }

    pub fn quantile(&self, quantile: f64) -> Result<Option<f64>> {
        if !quantile.is_finite() || !(0.0..=1.0).contains(&quantile) {
            return Err(Error::InvalidQuantile);
        }
        if self.header.count == 0 {
            return Ok(None);
        }
        let mapping = Mapping::from_parts(self.header.initial_error, self.header.compactions)?;
        let target = crate::nearest_rank(self.header.count, quantile);
        let mut seen = 0_u64;
        for entry in self.buckets() {
            let (key, count) = entry?;
            seen += count;
            if seen >= target {
                return Ok(Some(mapping.bucket_value(key)));
            }
        }
        unreachable!("validated bucket counts equal the sketch count")
    }

    /// Estimates the quantile rank of `value` without decoding into an owned sketch.
    ///
    /// This has the same bucket-midpoint semantics as [`UddSketch::rank`]. A
    /// bucket containing `matching` values contributes half its count after all
    /// values in lower buckets. Values that map below or above every populated
    /// bucket return `0.0` or `1.0`, respectively, and an empty sketch returns
    /// `None`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when `value` is NaN and the sketch is
    /// non-empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use uddsketch::{UddSketch, UddSketchRef};
    ///
    /// let mut sketch = UddSketch::new(128, 0.01)?;
    /// sketch.add_batch(&[1.0, 2.0, 3.0, 100.0])?;
    /// let encoded = sketch.encode()?;
    /// let view = UddSketchRef::parse(&encoded)?;
    ///
    /// assert_eq!(view.rank(3.0)?, Some(0.625));
    /// # Ok::<(), uddsketch::Error>(())
    /// ```
    pub fn rank(&self, value: f64) -> Result<Option<f64>> {
        if self.header.count == 0 {
            return Ok(None);
        }
        let mapping = Mapping::from_parts(self.header.initial_error, self.header.compactions)?;
        let target = mapping.key(value)?;
        let mut below = 0.0;
        for entry in self.buckets() {
            let (key, count) = entry?;
            if crate::bucket_key_cmp(key, target).is_lt() {
                below += count as f64;
            } else {
                if key == target {
                    below += count as f64 / 2.0;
                }
                return Ok(Some(below / self.header.count as f64));
            }
        }
        Ok(Some(1.0))
    }

    pub fn buckets(&self) -> EncodedBuckets<'a> {
        EncodedBuckets {
            negative: SectionIter::new(self.negative, self.negative_count, true),
            zero: (self.zero_count != 0).then_some(self.zero_count),
            positive: SectionIter::new(self.positive, self.positive_count, false),
        }
    }
}

impl UddSketch {
    /// Merges a validated encoded sketch without constructing another owned sketch.
    ///
    /// Encoded sections are decoded and linearly merged into replacement bucket
    /// vectors. All work is applied to a clone, so malformed input, incompatible
    /// metadata, or overflow leaves `self` unchanged.
    pub fn merge_encoded(&mut self, input: &[u8]) -> Result<()> {
        let view = UddSketchRef::parse(input)?;
        if self.max_buckets.get() != view.header.max_buckets {
            return Err(Error::IncompatibleSketch("maximum bucket counts differ"));
        }
        if self.mapping.initial_error.to_bits() != view.header.initial_error.to_bits() {
            return Err(Error::IncompatibleSketch("initial errors differ"));
        }
        if view.header.count == 0 {
            return Ok(());
        }
        let count = self
            .count
            .checked_add(view.header.count)
            .ok_or(Error::CountOverflow)?;

        let mut next = self.clone();
        if next.count == 0 {
            next.mapping = Mapping::from_parts(view.header.initial_error, view.header.compactions)?;
        } else {
            while next.mapping.compactions < view.header.compactions {
                next.compact()?;
            }
        }
        let extra_compactions = next.mapping.compactions - view.header.compactions;
        next.buckets.negative = merge_encoded_section(
            &next.buckets.negative,
            view.negative,
            view.negative_count,
            true,
            extra_compactions,
        )?;
        next.buckets.zero_count = next
            .buckets
            .zero_count
            .checked_add(view.zero_count)
            .ok_or(Error::CountOverflow)?;
        next.buckets.positive = merge_encoded_section(
            &next.buckets.positive,
            view.positive,
            view.positive_count,
            false,
            extra_compactions,
        )?;
        next.count = count;
        next.sum += view.header.sum;
        while next.bucket_count() > next.max_buckets.get() as usize {
            next.compact()?;
        }
        *self = next;
        Ok(())
    }
}

/// Linearly merges one owned partition with one encoded partition.
///
/// Encoded indices are compacted to the owned level as they stream in. Adjacent
/// incoming buckets that collapse to one index are accumulated before merging,
/// avoiding a complete decoded `BucketStore` allocation.
fn merge_encoded_section(
    owned: &[Bucket],
    encoded: &[u8],
    encoded_count: usize,
    descending: bool,
    extra_compactions: u8,
) -> Result<Vec<Bucket>> {
    let mut output = Vec::with_capacity(owned.len() + encoded_count);
    let mut owned_position = 0;
    let mut pending: Option<Bucket> = None;

    for entry in SectionIter::new(encoded, encoded_count, descending) {
        let (index, count) = entry?;
        let incoming = Bucket {
            index: compact_index_times(index, extra_compactions),
            count,
        };
        if let Some(previous) = pending.as_mut()
            && previous.index == incoming.index
        {
            previous.count = previous
                .count
                .checked_add(incoming.count)
                .ok_or(Error::CountOverflow)?;
            continue;
        }
        if let Some(previous) = pending.replace(incoming) {
            merge_one_bucket(
                &mut output,
                owned,
                &mut owned_position,
                previous,
                descending,
            )?;
        }
    }
    if let Some(previous) = pending {
        merge_one_bucket(
            &mut output,
            owned,
            &mut owned_position,
            previous,
            descending,
        )?;
    }
    output.extend_from_slice(&owned[owned_position..]);
    Ok(output)
}

/// Merges one pending incoming bucket at the current owned cursor position.
///
/// Both inputs follow the same direction selected by `descending`; the cursor
/// only moves forward, keeping the whole section merge linear.
fn merge_one_bucket(
    output: &mut Vec<Bucket>,
    owned: &[Bucket],
    owned_position: &mut usize,
    incoming: Bucket,
    descending: bool,
) -> Result<()> {
    while *owned_position < owned.len() {
        let current = owned[*owned_position];
        let order = index_order(current.index, incoming.index, descending);
        match order {
            std::cmp::Ordering::Less => {
                output.push(current);
                *owned_position += 1;
            }
            std::cmp::Ordering::Equal => {
                output.push(Bucket {
                    index: current.index,
                    count: current
                        .count
                        .checked_add(incoming.count)
                        .ok_or(Error::CountOverflow)?,
                });
                *owned_position += 1;
                return Ok(());
            }
            std::cmp::Ordering::Greater => break,
        }
    }
    output.push(incoming);
    Ok(())
}

/// Compares indices according to a signed partition's storage order.
fn index_order(left: i64, right: i64, descending: bool) -> std::cmp::Ordering {
    let order = left.cmp(&right);
    if descending { order.reverse() } else { order }
}

/// Projects an encoded index forward by `times` compaction levels.
fn compact_index_times(mut index: i64, times: u8) -> i64 {
    for _ in 0..times {
        index = if index == crate::mapping::INFINITY_INDEX {
            index
        } else if index > 0 {
            (index + 1) / 2
        } else {
            index / 2
        };
    }
    index
}

/// Borrowing iterator over validated encoded buckets in numeric value order.
///
/// Items remain fallible as defense in depth, although construction through
/// [`UddSketchRef::buckets`] has already validated the complete byte stream.
pub struct EncodedBuckets<'a> {
    negative: SectionIter<'a>,
    zero: Option<u64>,
    positive: SectionIter<'a>,
}

impl Iterator for EncodedBuckets<'_> {
    type Item = Result<(BucketKey, u64)>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(entry) = self.negative.next() {
            return Some(entry.map(|(index, count)| (BucketKey::Negative(index), count)));
        }
        if let Some(count) = self.zero.take() {
            return Some(Ok((BucketKey::Zero, count)));
        }
        self.positive
            .next()
            .map(|entry| entry.map(|(index, count)| (BucketKey::Positive(index), count)))
    }
}

/// Stateful decoder for one delta-encoded signed bucket section.
struct SectionIter<'a> {
    reader: Reader<'a>,
    remaining: usize,
    previous_index: Option<i64>,
    previous_count: Option<u64>,
    descending: bool,
}

impl<'a> SectionIter<'a> {
    /// Creates a decoder limited to exactly `remaining` entries.
    fn new(input: &'a [u8], remaining: usize, descending: bool) -> Self {
        Self {
            reader: Reader::new(input),
            remaining,
            previous_index: None,
            previous_count: None,
            descending,
        }
    }
}

impl Iterator for SectionIter<'_> {
    type Item = Result<(i64, u64)>;

    /// Decodes one entry and updates delta state only after success.
    ///
    /// A decode error terminates the iterator so callers cannot continue from an
    /// unknown byte/state boundary.
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let result = decode_entry(
            &mut self.reader,
            self.previous_index,
            self.previous_count,
            self.descending,
        );
        if let Ok((index, count)) = result {
            self.previous_index = Some(index);
            self.previous_count = Some(count);
            self.remaining -= 1;
        } else {
            self.remaining = 0;
        }
        Some(result)
    }
}

/// Appends one ordered bucket section using index and count deltas.
///
/// The first index and count are absolute. Later indices use positive deltas in
/// storage order, while count deltas use ZigZag before canonical prefix-varints.
fn encode_section(output: &mut Vec<u8>, buckets: &[Bucket], descending: bool) -> Result<()> {
    let mut previous_index = None;
    let mut previous_count = None;
    for bucket in buckets {
        let encoded_index = match previous_index {
            None => zigzag_encode(bucket.index),
            Some(previous) => index_delta(previous, bucket.index, descending)?,
        };
        let encoded_count = match previous_count {
            None => bucket.count,
            Some(previous) => zigzag_encode(bucket.count.wrapping_sub(previous) as i64),
        };
        put_varint(output, encoded_index);
        put_varint(output, encoded_count);
        previous_index = Some(bucket.index);
        previous_count = Some(bucket.count);
    }
    Ok(())
}

/// Computes the exact encoded byte length of [`encode_section`] without writing.
fn section_len(buckets: &[Bucket], descending: bool) -> usize {
    let mut previous_index = None;
    let mut previous_count = None;
    let mut len = 0;
    for bucket in buckets {
        let encoded_index = match previous_index {
            None => zigzag_encode(bucket.index),
            Some(previous) => index_delta(previous, bucket.index, descending)
                .expect("ordered i64 indices have a u64 delta"),
        };
        let encoded_count = match previous_count {
            None => bucket.count,
            Some(previous) => zigzag_encode(bucket.count.wrapping_sub(previous) as i64),
        };
        len += varint_len(encoded_index) + varint_len(encoded_count);
        previous_index = Some(bucket.index);
        previous_count = Some(bucket.count);
    }
    len
}

/// Returns a strictly positive index delta in storage order.
fn index_delta(previous: i64, current: i64, descending: bool) -> Result<u64> {
    let delta = if descending {
        previous as i128 - current as i128
    } else {
        current as i128 - previous as i128
    };
    if delta <= 0 || delta > u64::MAX as i128 {
        return Err(Error::InvalidInput(
            "bucket indices are not strictly ordered",
        ));
    }
    Ok(delta as u64)
}

/// Validates one complete section and returns its checked bucket-count sum.
///
/// Validation enforces canonical decoding, strict index order, attainable bucket
/// indices, nonzero counts, and aggregate-count overflow safety.
fn validate_section(
    reader: &mut Reader<'_>,
    count: usize,
    descending: bool,
    mapping: &Mapping,
) -> Result<u64> {
    let mut previous_index = None;
    let mut previous_count = None;
    let mut sum = 0_u64;
    for _ in 0..count {
        let (index, bucket_count) =
            decode_entry(reader, previous_index, previous_count, descending)?;
        if !mapping.is_attainable_index(index) {
            return Err(DecodeError::Invalid("bucket index cannot represent a finite f64").into());
        }
        if bucket_count == 0 {
            return Err(DecodeError::Invalid("zero-count bucket").into());
        }
        sum = sum
            .checked_add(bucket_count)
            .ok_or(DecodeError::Invalid("bucket count sum overflow"))?;
        previous_index = Some(index);
        previous_count = Some(bucket_count);
    }
    Ok(sum)
}

/// Decodes one absolute-or-delta index/count pair from `reader`.
///
/// The caller owns previous-entry state, allowing the same primitive to serve
/// full validation, borrowed iteration, and streaming merge.
fn decode_entry(
    reader: &mut Reader<'_>,
    previous_index: Option<i64>,
    previous_count: Option<u64>,
    descending: bool,
) -> Result<(i64, u64)> {
    let encoded_index = reader.read_varint()?;
    let index = match previous_index {
        None => zigzag_decode(encoded_index),
        Some(previous) => {
            if encoded_index == 0 {
                return Err(DecodeError::Invalid("duplicate bucket index").into());
            }
            let value = if descending {
                previous as i128 - encoded_index as i128
            } else {
                previous as i128 + encoded_index as i128
            };
            i64::try_from(value).map_err(|_| DecodeError::Invalid("bucket index overflow"))?
        }
    };
    let encoded_count = reader.read_varint()?;
    let count = match previous_count {
        None => encoded_count,
        Some(previous) => previous.wrapping_add(zigzag_decode(encoded_count) as u64),
    };
    Ok((index, count))
}
