use uddsketch::{BatchWorkspace, Error, UddSketch};

fn repeated(values: &[f64], max_buckets: u32) -> UddSketch {
    let mut sketch = UddSketch::new(max_buckets, 0.01).unwrap();
    for &value in values {
        sketch.add(value).unwrap();
    }
    sketch
}

#[test]
fn batch_matches_repeated_add_around_threshold() {
    for len in [0, 1, 31, 32, 33, 128, 1024] {
        let values: Vec<_> = (0..len)
            .map(|i| match i % 5 {
                0 => 0.0,
                1 => -(i as f64 + 0.5),
                _ => (i as f64 + 1.0).powi(2),
            })
            .collect();
        let mut batch = UddSketch::new(128, 0.01).unwrap();
        batch.add_batch(&values).unwrap();
        assert_eq!(batch, repeated(&values, 128), "len={len}");
    }
}

#[test]
fn batch_matches_repeated_add_when_compaction_is_required() {
    let values: Vec<_> = (-100..=100).map(|i| 1.2_f64.powi(i)).collect();
    let mut batch = UddSketch::new(16, 0.01).unwrap();
    batch.add_batch(&values).unwrap();
    assert_eq!(batch, repeated(&values, 16));
}

#[test]
fn explicit_scalar_batch_matches_repeated_add() {
    let values: Vec<_> = (-100..=100).map(|i| 1.2_f64.powi(i)).collect();
    let mut batch = UddSketch::new(128, 0.01).unwrap();
    batch.add_batch_scalar(&values).unwrap();
    assert_eq!(batch, repeated(&values, 128));
}

#[test]
fn batch_rejects_nan_transactionally() {
    let mut sketch = repeated(&[1.0, 2.0], 128);
    let before = sketch.clone();
    assert!(matches!(
        sketch.add_batch(&[3.0, f64::NAN, 4.0]),
        Err(Error::InvalidInput(_))
    ));
    assert_eq!(sketch, before);
}

#[test]
fn workspace_can_be_reused_and_released() {
    let mut workspace = BatchWorkspace::default();
    let mut first = UddSketch::new(128, 0.01).unwrap();
    first
        .add_batch_with_workspace(&vec![42.0; 1024], &mut workspace)
        .unwrap();
    assert!(workspace.allocated_size() > 0);

    let mut second = UddSketch::new(128, 0.01).unwrap();
    second
        .add_batch_with_workspace(&[-2.0, 0.0, 2.0], &mut workspace)
        .unwrap();
    assert_eq!(second, repeated(&[-2.0, 0.0, 2.0], 128));

    workspace.shrink_to(0);
    assert_eq!(workspace.allocated_size(), 0);
}
