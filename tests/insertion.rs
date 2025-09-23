use uddsketch::{BucketKey, Error, UddSketch};

#[test]
fn inserts_values_in_numeric_bucket_order() {
    let mut sketch = UddSketch::new(128, 0.1).unwrap();
    for value in [3.0, -0.5, 0.0, -3.0, 0.5, -0.0] {
        sketch.add(value).unwrap();
    }

    let buckets: Vec<_> = sketch.buckets().collect();
    assert_eq!(buckets.len(), 5);
    assert!(matches!(buckets[0].0, BucketKey::Negative(_)));
    assert!(matches!(buckets[1].0, BucketKey::Negative(_)));
    assert_eq!(buckets[2], (BucketKey::Zero, 2));
    assert!(matches!(buckets[3].0, BucketKey::Positive(_)));
    assert!(matches!(buckets[4].0, BucketKey::Positive(_)));
}

#[test]
fn repeated_values_increment_one_bucket() {
    let mut sketch = UddSketch::new(128, 0.01).unwrap();
    for _ in 0..10 {
        sketch.add(42.0).unwrap();
    }
    assert_eq!(sketch.bucket_count(), 1);
    assert_eq!(sketch.buckets().collect::<Vec<_>>()[0].1, 10);
}

#[test]
fn tracks_count_sum_and_mean() {
    let mut sketch = UddSketch::new(128, 0.01).unwrap();
    for value in [1.0, 2.0, 3.0] {
        sketch.add(value).unwrap();
    }
    assert_eq!(sketch.count(), 3);
    assert_eq!(sketch.sum(), 6.0);
    assert_eq!(sketch.mean(), Some(2.0));
}

#[test]
fn stores_infinities_in_signed_infinity_buckets() {
    let mut sketch = UddSketch::new(128, 0.01).unwrap();
    sketch.add(f64::NEG_INFINITY).unwrap();
    sketch.add(f64::INFINITY).unwrap();
    assert_eq!(
        sketch.buckets().collect::<Vec<_>>(),
        vec![
            (BucketKey::Negative(i64::MAX), 1),
            (BucketKey::Positive(i64::MAX), 1),
        ]
    );
}

#[test]
fn reports_owned_vector_capacity() {
    let mut sketch = UddSketch::new(128, 0.01).unwrap();
    assert_eq!(sketch.heap_size(), 0);
    assert_eq!(sketch.allocated_size(), std::mem::size_of_val(&sketch));
    sketch
        .add_batch(&(1..=100).map(|value| value as f64).collect::<Vec<_>>())
        .unwrap();
    assert!(sketch.heap_size() > 0);
    assert_eq!(
        sketch.allocated_size(),
        std::mem::size_of_val(&sketch) + sketch.heap_size()
    );
}

#[test]
fn nan_does_not_mutate_the_sketch() {
    let mut sketch = UddSketch::new(128, 0.01).unwrap();
    sketch.add(42.0).unwrap();
    let before = sketch.clone();
    assert!(matches!(sketch.add(f64::NAN), Err(Error::InvalidInput(_))));
    assert_eq!(sketch, before);
}
