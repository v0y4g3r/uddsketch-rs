use crate::{DecodeError, Result};

pub(crate) const HEADER_LEN: usize = 48;
pub(crate) const MAGIC: &[u8; 4] = b"UDDS";
pub(crate) const VERSION: u8 = 1;
pub(crate) const FLAG_CRC32C: u8 = 1;
pub(crate) const KNOWN_FLAGS: u8 = FLAG_CRC32C;

#[derive(Clone, Copy, Debug, Default)]
pub struct EncodeOptions {
    pub checksum: bool,
}

/// Decoded fields of the fixed 48-byte little-endian wire header.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Header {
    pub flags: u8,
    pub compactions: u8,
    pub max_buckets: u32,
    pub bucket_count: u32,
    pub initial_error: f64,
    pub count: u64,
    pub sum: f64,
    pub payload_len: u32,
    pub checksum: u32,
}

impl Header {
    /// Writes the complete fixed header into a pre-sized output slice.
    pub(crate) fn write(self, output: &mut [u8]) {
        debug_assert!(output.len() >= HEADER_LEN);
        output[0..4].copy_from_slice(MAGIC);
        output[4] = VERSION;
        output[5] = self.flags;
        output[6] = self.compactions;
        output[7] = 0;
        output[8..12].copy_from_slice(&self.max_buckets.to_le_bytes());
        output[12..16].copy_from_slice(&self.bucket_count.to_le_bytes());
        output[16..24].copy_from_slice(&self.initial_error.to_bits().to_le_bytes());
        output[24..32].copy_from_slice(&self.count.to_le_bytes());
        output[32..40].copy_from_slice(&self.sum.to_bits().to_le_bytes());
        output[40..44].copy_from_slice(&self.payload_len.to_le_bytes());
        output[44..48].copy_from_slice(&self.checksum.to_le_bytes());
    }

    /// Parses header fields and rejects unsupported versions, flags, or reserves.
    ///
    /// Payload length, checksum, counts, and mapping consistency are validated by
    /// [`UddSketchRef::parse_with_limits`](crate::UddSketchRef::parse_with_limits).
    pub(crate) fn parse(input: &[u8]) -> Result<Self> {
        if input.len() < HEADER_LEN {
            return Err(DecodeError::Truncated.into());
        }
        if &input[0..4] != MAGIC {
            return Err(DecodeError::Invalid("invalid magic").into());
        }
        if input[4] != VERSION {
            return Err(DecodeError::UnsupportedVersion(input[4]).into());
        }
        if input[5] & !KNOWN_FLAGS != 0 || input[7] != 0 {
            return Err(DecodeError::Invalid("unknown flags or reserved bits").into());
        }
        Ok(Self {
            flags: input[5],
            compactions: input[6],
            max_buckets: read_u32(input, 8),
            bucket_count: read_u32(input, 12),
            initial_error: f64::from_bits(read_u64(input, 16)),
            count: read_u64(input, 24),
            sum: f64::from_bits(read_u64(input, 32)),
            payload_len: read_u32(input, 40),
            checksum: read_u32(input, 44),
        })
    }
}

fn read_u32(input: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        input[offset..offset + 4]
            .try_into()
            .expect("checked header"),
    )
}

fn read_u64(input: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        input[offset..offset + 8]
            .try_into()
            .expect("checked header"),
    )
}

/// Appends the canonical prefix-varint encoding of `value`.
///
/// Encoding is provided by the `vu128` crate; format and implementation source:
/// <https://github.com/jmillikin/rust-vu128>.
pub(crate) fn put_varint(output: &mut Vec<u8>, value: u64) {
    let mut encoded = [0_u8; 9];
    let len = vu128::encode_u64(&mut encoded, value);
    output.extend_from_slice(&encoded[..len]);
}

/// Returns the number of bytes emitted by [`put_varint`] for `value`.
pub(crate) fn varint_len(value: u64) -> usize {
    let mut encoded = [0_u8; 9];
    vu128::encode_u64(&mut encoded, value)
}

/// Maps signed integers so small magnitudes have small unsigned encodings.
///
/// This is the Protocol Buffers ZigZag mapping:
/// <https://protobuf.dev/programming-guides/encoding/#signed-ints>.
pub(crate) const fn zigzag_encode(value: i64) -> u64 {
    (value.wrapping_shl(1) ^ (value >> 63)) as u64
}

/// Reverses [`zigzag_encode`] for every `u64` bit pattern.
pub(crate) const fn zigzag_decode(value: u64) -> i64 {
    ((value >> 1) as i64) ^ (-((value & 1) as i64))
}

/// Bounds-checked cursor over an encoded payload.
#[derive(Clone, Copy)]
pub(crate) struct Reader<'a> {
    input: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(input: &'a [u8]) -> Self {
        Self { input, position: 0 }
    }

    pub(crate) fn position(&self) -> usize {
        self.position
    }

    /// Reads one canonical `u64` prefix-varint and advances on success only.
    ///
    /// Although `vu128` accepts overlong encodings, this wire format rejects
    /// them so each logical sketch has one canonical byte representation.
    pub(crate) fn read_varint(&mut self) -> Result<u64> {
        let first = *self
            .input
            .get(self.position)
            .ok_or(DecodeError::Truncated)?;
        let len = vu128::encoded_len(first);
        if len > 9 {
            return Err(DecodeError::Invalid("invalid u64 prefix-varint").into());
        }
        let end = self
            .position
            .checked_add(len)
            .ok_or(DecodeError::Invalid("varint position overflow"))?;
        let source = self
            .input
            .get(self.position..end)
            .ok_or(DecodeError::Truncated)?;
        let mut buffer = [0_u8; 9];
        buffer[..len].copy_from_slice(source);
        let (value, decoded_len) = vu128::decode_u64(&buffer);
        if decoded_len != len || varint_len(value) != len {
            return Err(DecodeError::Invalid("non-canonical prefix-varint").into());
        }
        self.position = end;
        Ok(value)
    }
}

/// Enforces checksum flag/field consistency and verifies CRC32C when enabled.
pub(crate) fn verify_checksum(header: Header, payload: &[u8]) -> Result<()> {
    if header.flags & FLAG_CRC32C == 0 {
        if header.checksum != 0 {
            return Err(DecodeError::Invalid("checksum present without flag").into());
        }
        return Ok(());
    }
    #[cfg(feature = "crc32c")]
    {
        if crc32c::crc32c(payload) != header.checksum {
            return Err(DecodeError::Invalid("CRC32C mismatch").into());
        }
        Ok(())
    }
    #[cfg(not(feature = "crc32c"))]
    {
        let _ = payload;
        Err(crate::Error::InvalidConfig(
            "CRC32C support is disabled at compile time",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::Reader;

    #[test]
    fn rejects_overlong_u64_varint() {
        let bytes = [0xf7, 0, 0, 0, 0, 0, 0, 0, 0];
        assert!(Reader::new(&bytes).read_varint().is_err());
    }
}
