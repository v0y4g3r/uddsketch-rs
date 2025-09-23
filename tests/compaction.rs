use uddsketch::{BucketKey, UddSketch};

fn value_for_index(sketch: &UddSketch, index: i32) -> f64 {
    let gamma = (1.0 + sketch.initial_error()) / (1.0 - sketch.initial_error());
    gamma.powf(index as f64 - 0.5)
}

#[test]
fn compacts_signed_indices_with_ceiling_division() {
    let mut sketch = UddSketch::new(32, 0.1).unwrap();
    for index in -3..=3 {
        sketch.add(value_for_index(&sketch, index)).unwrap();
    }
    sketch.compact().unwrap();

    let buckets: Vec<_> = sketch.buckets().collect();
    assert_eq!(
        buckets,
        vec![
            (BucketKey::Positive(-1), 2),
            (BucketKey::Positive(0), 2),
            (BucketKey::Positive(1), 2),
            (BucketKey::Positive(2), 1),
        ]
    );
    assert_eq!(sketch.count(), 7);
    assert_eq!(sketch.times_compacted(), 1);
}

#[test]
fn compaction_preserves_infinity_bucket() {
    let mut sketch = UddSketch::new(8, 0.1).unwrap();
    sketch.add(f64::INFINITY).unwrap();
    sketch.compact().unwrap();
    assert_eq!(
        sketch.buckets().collect::<Vec<_>>(),
        vec![(BucketKey::Positive(i64::MAX), 1)]
    );
}

#[test]
fn add_compacts_until_bucket_limit_is_met() {
    let mut sketch = UddSketch::new(7, 0.01).unwrap();
    for exponent in -20..=20 {
        sketch.add(1.5_f64.powi(exponent)).unwrap();
        assert!(sketch.bucket_count() <= 7);
    }
    assert!(sketch.times_compacted() > 0);
}

#[test]
fn minimum_bucket_limit_handles_extreme_values_across_all_sign_domains() {
    let mut sketch = UddSketch::new(7, 0.01).unwrap();
    for value in [
        1.2529616433201556e-244,
        -0.0,
        -6.374549662213347e127,
        -5.60812266488016e-309,
        1.6142667217466325e304,
    ] {
        sketch.add(value).unwrap();
    }
    assert!(sketch.bucket_count() <= 7);
}

#[test]
fn updates_maximum_error_after_compaction() {
    let mut sketch = UddSketch::new(8, 0.1).unwrap();
    sketch.compact().unwrap();
    let expected = 0.2 / 1.01;
    assert!((sketch.max_error() - expected).abs() < 1e-15);
}
