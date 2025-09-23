use uddsketch::{Error, UddSketch};

fn sketch(values: &[f64], max_buckets: u32, error: f64) -> UddSketch {
    let mut sketch = UddSketch::new(max_buckets, error).unwrap();
    for &value in values {
        sketch.add(value).unwrap();
    }
    sketch
}

#[test]
fn merges_empty_and_nonempty_sketches() {
    let mut empty = UddSketch::new(128, 0.01).unwrap();
    let populated = sketch(&[-2.0, 0.0, 4.0], 128, 0.01);
    empty.merge(&populated).unwrap();
    assert_eq!(empty, populated);

    let before = empty.clone();
    empty.merge(&UddSketch::new(128, 0.01).unwrap()).unwrap();
    assert_eq!(empty, before);
}

#[test]
fn empty_merge_is_identity_across_compaction_levels() {
    let populated = sketch(&[-2.0, 0.0, 4.0], 128, 0.01);

    let mut compacted_empty = UddSketch::new(128, 0.01).unwrap();
    compacted_empty.compact().unwrap();
    compacted_empty.compact().unwrap();
    compacted_empty.merge(&populated).unwrap();
    assert_eq!(compacted_empty, populated);

    let mut target = populated.clone();
    let before = target.clone();
    let mut empty = UddSketch::new(128, 0.01).unwrap();
    empty.compact().unwrap();
    empty.compact().unwrap();
    target.merge(&empty).unwrap();
    assert_eq!(target, before);
}

#[test]
fn merges_overlapping_and_disjoint_buckets() {
    let mut left = sketch(&[-10.0, 1.0, 2.0, 2.0], 128, 0.01);
    let right = sketch(&[-10.0, 0.0, 2.0, 100.0], 128, 0.01);
    left.merge(&right).unwrap();

    assert_eq!(left.count(), 8);
    assert_eq!(left.sum(), 87.0);
    assert_eq!(left.buckets().map(|(_, count)| count).sum::<u64>(), 8);
}

#[test]
fn aligns_different_compaction_levels() {
    let mut left = sketch(&[1.0, 2.0, 3.0], 8, 0.01);
    let mut right = sketch(&[4.0, 5.0, 6.0], 8, 0.01);
    right.compact().unwrap();
    right.compact().unwrap();

    left.merge(&right).unwrap();
    assert!(left.times_compacted() >= 2);
    assert_eq!(left.count(), 6);
    assert!(left.bucket_count() <= 8);
}

#[test]
fn rejects_incompatible_configuration_without_mutation() {
    let mut base = sketch(&[1.0, 2.0], 128, 0.01);
    let before = base.clone();
    let different_buckets = sketch(&[3.0], 64, 0.01);
    assert!(matches!(
        base.merge(&different_buckets),
        Err(Error::IncompatibleSketch(_))
    ));
    assert_eq!(base, before);

    let different_error = sketch(&[3.0], 128, 0.02);
    assert!(matches!(
        base.merge(&different_error),
        Err(Error::IncompatibleSketch(_))
    ));
    assert_eq!(base, before);
}

#[test]
fn merge_quantiles_match_concatenated_ingestion_without_compaction() {
    let left_values = [-10.0, -1.0, 0.0, 1.0];
    let right_values = [2.0, 3.0, 10.0, 100.0];
    let mut merged = sketch(&left_values, 128, 0.01);
    merged.merge(&sketch(&right_values, 128, 0.01)).unwrap();

    let all = sketch(
        &left_values
            .into_iter()
            .chain(right_values)
            .collect::<Vec<_>>(),
        128,
        0.01,
    );
    assert_eq!(merged, all);
}
