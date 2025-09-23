#[cfg(feature = "crc32c")]
use uddsketch::EncodeOptions;
use uddsketch::{DecodeError, DecodeLimits, Error, UddSketch, UddSketchRef};

fn sample() -> UddSketch {
    let mut sketch = UddSketch::new(128, 0.01).unwrap();
    sketch
        .add_batch(&[
            f64::NEG_INFINITY,
            -100.0,
            -1.0,
            0.0,
            0.0,
            1.0,
            42.0,
            f64::INFINITY,
        ])
        .unwrap();
    sketch.compact().unwrap();
    sketch
}

#[test]
fn empty_v1_encoding_matches_golden_vector() {
    let encoded = UddSketch::new(128, 0.01).unwrap().encode().unwrap();
    assert_eq!(encoded, include_bytes!("golden/empty_v1.bin"));
}

#[test]
fn round_trip_is_canonical() {
    let sketch = sample();
    let first = sketch.encode().unwrap();
    let second = sketch.encode().unwrap();
    assert_eq!(first, second);
    assert_eq!(first.len(), sketch.encoded_len());
    assert_eq!(UddSketch::decode(&first).unwrap(), sketch);
    assert_eq!(UddSketch::decode(&first).unwrap().encode().unwrap(), first);
}

#[test]
fn header_is_fixed_little_endian() {
    let sketch = sample();
    let encoded = sketch.encode().unwrap();
    assert!(encoded.len() > 48);
    assert_eq!(&encoded[0..4], b"UDDS");
    assert_eq!(encoded[4], 1);
    assert_eq!(encoded[6], 1);
    assert_eq!(u32::from_le_bytes(encoded[8..12].try_into().unwrap()), 128);
    assert_eq!(
        u32::from_le_bytes(encoded[12..16].try_into().unwrap()) as usize,
        sketch.bucket_count()
    );
    assert_eq!(
        u32::from_le_bytes(encoded[40..44].try_into().unwrap()) as usize,
        encoded.len() - 48
    );
}

#[test]
fn borrowed_view_reports_metadata_and_buckets() {
    let sketch = sample();
    let encoded = sketch.encode().unwrap();
    let view = UddSketchRef::parse(&encoded).unwrap();
    assert_eq!(view.max_buckets(), sketch.max_buckets());
    assert_eq!(view.count(), sketch.count());
    assert_eq!(view.bucket_count(), sketch.bucket_count());
    assert_eq!(
        view.buckets().collect::<Result<Vec<_>, _>>().unwrap(),
        sketch.buckets().collect::<Vec<_>>()
    );
}

#[test]
fn rejects_every_truncated_prefix() {
    let encoded = sample().encode().unwrap();
    for end in 0..encoded.len() {
        assert!(UddSketchRef::parse(&encoded[..end]).is_err(), "end={end}");
    }
}

#[test]
fn rejects_nonzero_sum_for_empty_sketch() {
    let mut encoded = UddSketch::new(128, 0.01).unwrap().encode().unwrap();
    encoded[32..40].copy_from_slice(&42.0_f64.to_bits().to_le_bytes());
    assert!(matches!(
        UddSketchRef::parse(&encoded),
        Err(Error::Decode(DecodeError::Invalid(
            "empty sketch sum is not positive zero"
        )))
    ));
}

#[test]
fn rejects_bad_magic_version_and_trailing_bytes() {
    let encoded = sample().encode().unwrap();

    let mut bad_magic = encoded.clone();
    bad_magic[0] ^= 1;
    assert!(matches!(
        UddSketchRef::parse(&bad_magic),
        Err(Error::Decode(DecodeError::Invalid(_)))
    ));

    let mut bad_version = encoded.clone();
    bad_version[4] = 2;
    assert!(matches!(
        UddSketchRef::parse(&bad_version),
        Err(Error::Decode(DecodeError::UnsupportedVersion(2)))
    ));

    let mut trailing = encoded;
    trailing.push(0);
    assert!(UddSketchRef::parse(&trailing).is_err());
}

#[test]
fn rejects_unattainable_finite_bucket_index() {
    let gamma: f64 = (1.0 + 0.01) / (1.0 - 0.01);
    let minimum_index = (f64::from_bits(1).ln() / gamma.ln()).ceil() as i64;
    let unattainable_index = minimum_index + 1;
    let zigzag = (unattainable_index.wrapping_shl(1) ^ (unattainable_index >> 63)) as u64;

    let mut payload = vec![0, 0, 1];
    let mut index = [0_u8; 9];
    let index_len = vu128::encode_u64(&mut index, zigzag);
    payload.extend_from_slice(&index[..index_len]);
    payload.push(1);

    let mut encoded = vec![0_u8; 48];
    encoded[0..4].copy_from_slice(b"UDDS");
    encoded[4] = 1;
    encoded[8..12].copy_from_slice(&128_u32.to_le_bytes());
    encoded[12..16].copy_from_slice(&1_u32.to_le_bytes());
    encoded[16..24].copy_from_slice(&0.01_f64.to_bits().to_le_bytes());
    encoded[24..32].copy_from_slice(&1_u64.to_le_bytes());
    encoded[32..40].copy_from_slice(&1.0_f64.to_bits().to_le_bytes());
    encoded[40..44].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    encoded.extend_from_slice(&payload);

    assert!(matches!(
        UddSketchRef::parse(&encoded),
        Err(Error::Decode(DecodeError::Invalid(
            "bucket index cannot represent a finite f64"
        )))
    ));
}

#[test]
fn rejects_bucket_limit_below_supported_minimum() {
    let mut encoded = UddSketch::new(128, 0.01).unwrap().encode().unwrap();
    encoded[8..12].copy_from_slice(&6_u32.to_le_bytes());
    assert!(matches!(
        UddSketchRef::parse(&encoded),
        Err(Error::Decode(DecodeError::Invalid(_)))
    ));
}

#[cfg(feature = "crc32c")]
#[test]
fn checksum_detects_payload_corruption() {
    let sketch = sample();
    let mut encoded = Vec::new();
    sketch
        .encode_into_with_options(&mut encoded, EncodeOptions { checksum: true })
        .unwrap();
    assert!(UddSketchRef::parse(&encoded).is_ok());

    *encoded.last_mut().unwrap() ^= 1;
    assert!(matches!(
        UddSketchRef::parse(&encoded),
        Err(Error::Decode(DecodeError::Invalid("CRC32C mismatch")))
    ));
}

#[test]
fn decode_limits_reject_large_declared_states() {
    let encoded = sample().encode().unwrap();
    let limits = DecodeLimits {
        max_bytes: encoded.len() - 1,
        max_buckets: 128,
    };
    assert!(matches!(
        UddSketchRef::parse_with_limits(&encoded, limits),
        Err(Error::Decode(DecodeError::LimitExceeded))
    ));
}
