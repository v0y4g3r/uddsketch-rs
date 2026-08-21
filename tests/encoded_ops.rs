use uddsketch::{Error, UddSketch, UddSketchRef};

fn sketch(values: &[f64], max_buckets: u32) -> UddSketch {
    let mut sketch = UddSketch::new(max_buckets, 0.01).unwrap();
    sketch.add_batch(values).unwrap();
    sketch
}

fn put_varint(output: &mut Vec<u8>, value: u64) {
    let mut encoded = [0_u8; 9];
    let len = vu128::encode_u64(&mut encoded, value);
    output.extend_from_slice(&encoded[..len]);
}

fn encoded_two_positive_buckets(first_count: u64, second_count: u64) -> Vec<u8> {
    let total = first_count + second_count;
    let mut payload = vec![0, 0, 2];
    put_varint(&mut payload, 0);
    put_varint(&mut payload, first_count);
    put_varint(&mut payload, 1);
    let delta = second_count.wrapping_sub(first_count) as i64;
    put_varint(&mut payload, (delta.wrapping_shl(1) ^ (delta >> 63)) as u64);

    let mut encoded = vec![0_u8; 48];
    encoded[0..4].copy_from_slice(b"UDDS");
    encoded[4] = 1;
    encoded[8..12].copy_from_slice(&128_u32.to_le_bytes());
    encoded[12..16].copy_from_slice(&2_u32.to_le_bytes());
    encoded[16..24].copy_from_slice(&0.01_f64.to_bits().to_le_bytes());
    encoded[24..32].copy_from_slice(&total.to_le_bytes());
    encoded[40..44].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    encoded.extend_from_slice(&payload);
    encoded
}

#[test]
fn encoded_quantile_uses_exact_rank_above_f64_integer_precision() {
    let total = (1_u64 << 53) + 3;
    let exact_median_rank = total / 2 + 1;
    let encoded = encoded_two_positive_buckets(exact_median_rank, total - exact_median_rank);
    let view = UddSketchRef::parse(&encoded).unwrap();

    let estimate = view.quantile(0.5).unwrap().unwrap();
    assert!((estimate - 0.99).abs() < 1e-12, "estimate={estimate}");
}

#[test]
fn encoded_queries_match_owned_queries() {
    let sketch = sketch(&[-10.0, -10.0, -1.0, 0.0, 1.0, 10.0, 10.0, 10.0], 128);
    let encoded = sketch.encode().unwrap();
    let view = UddSketchRef::parse(&encoded).unwrap();

    for q in [0.0, 0.01, 0.5, 0.99, 1.0] {
        assert_eq!(view.quantile(q), sketch.quantile(q));
    }
    for value in [-100.0, -10.0, -1.0, 0.0, 1.0, 10.0, 100.0, f64::NAN] {
        assert_eq!(view.rank(value), sketch.rank(value));
    }
}

#[test]
fn streaming_merge_matches_owned_merge() {
    let mut owned = sketch(&[-10.0, 0.0, 1.0], 16);
    let mut encoded = owned.clone();
    let mut other = sketch(&[2.0, 3.0, 100.0], 16);
    other.compact().unwrap();
    other.compact().unwrap();

    owned.merge(&other).unwrap();
    encoded.merge_encoded(&other.encode().unwrap()).unwrap();
    assert_eq!(encoded, owned);
}

#[test]
fn streaming_merge_compacts_encoded_buckets_on_the_fly() {
    let mut owned = sketch(&[-10.0, 0.0, 1.0], 16);
    owned.compact().unwrap();
    owned.compact().unwrap();
    let mut encoded = owned.clone();
    let other = sketch(&[-9.0, -8.0, 2.0, 3.0, 100.0], 16);

    owned.merge(&other).unwrap();
    encoded.merge_encoded(&other.encode().unwrap()).unwrap();
    assert_eq!(encoded, owned);
}

#[test]
fn encoded_empty_merge_is_identity_across_compaction_levels() {
    let populated = sketch(&[-2.0, 0.0, 4.0], 128);
    let mut empty = UddSketch::new(128, 0.01).unwrap();
    empty.compact().unwrap();
    empty.compact().unwrap();

    let mut target = populated.clone();
    target.merge_encoded(&empty.encode().unwrap()).unwrap();
    assert_eq!(target, populated);
}

#[test]
fn malformed_streaming_merge_is_transactional() {
    let mut sketch = sketch(&[1.0, 2.0], 128);
    let before = sketch.clone();
    assert!(sketch.merge_encoded(b"not a sketch").is_err());
    assert_eq!(sketch, before);
}

#[test]
fn incompatible_streaming_merge_is_transactional() {
    let mut base = sketch(&[1.0, 2.0], 128);
    let before = base.clone();
    let other = sketch(&[3.0], 64).encode().unwrap();
    assert!(matches!(
        base.merge_encoded(&other),
        Err(Error::IncompatibleSketch(_))
    ));
    assert_eq!(base, before);
}
