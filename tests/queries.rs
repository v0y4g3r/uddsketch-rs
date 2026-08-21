use uddsketch::{Error, UddSketch};

#[test]
fn empty_queries_return_none() {
    let sketch = UddSketch::new(50, 0.1).unwrap();
    assert_eq!(sketch.quantile(0.5).unwrap(), None);
    assert_eq!(sketch.rank(42.0).unwrap(), None);
}

#[test]
fn rejects_invalid_quantiles() {
    let sketch = UddSketch::new(50, 0.1).unwrap();
    for quantile in [f64::NAN, -0.1, 1.1] {
        assert!(matches!(
            sketch.quantile(quantile),
            Err(Error::InvalidQuantile)
        ));
    }
}

#[test]
fn quantiles_respect_relative_error() {
    let mut sketch = UddSketch::new(50, 0.1).unwrap();
    for value in 1..=10_000 {
        sketch.add(value as f64 / 100.0).unwrap();
    }

    for percentile in [0.0_f64, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0] {
        let expected = if percentile == 0.0 {
            0.01
        } else {
            ((percentile * 10_000.0).floor() as usize + 1).min(10_000) as f64 / 100.0
        };
        let estimate = sketch.quantile(percentile).unwrap().unwrap();
        assert!(
            (estimate - expected).abs() / expected <= sketch.max_error(),
            "q={percentile}: estimate={estimate}, expected={expected}, error={}",
            sketch.max_error()
        );
    }
}

#[test]
fn rank_uses_the_midpoint_of_each_bucket() {
    let mut sketch = UddSketch::new(128, 0.01).unwrap();
    sketch.add_batch(&[-10.0, -1.0, 0.0, 1.0, 10.0]).unwrap();

    for (value, expected) in [
        (-100.0, 0.0),
        (-10.0, 0.1),
        (-1.0, 0.3),
        (0.0, 0.5),
        (1.0, 0.7),
        (10.0, 0.9),
        (100.0, 1.0),
    ] {
        assert_eq!(sketch.rank(value).unwrap(), Some(expected), "value={value}");
    }
}

#[test]
fn rank_weights_the_matching_bucket_by_half_its_count() {
    let mut sketch = UddSketch::new(128, 0.01).unwrap();
    sketch
        .add_batch(&[-10.0, -10.0, 0.0, 10.0, 10.0, 10.0])
        .unwrap();

    assert_eq!(sketch.rank(-10.0).unwrap(), Some(1.0 / 6.0));
    assert_eq!(sketch.rank(0.0).unwrap(), Some(5.0 / 12.0));
    assert_eq!(sketch.rank(10.0).unwrap(), Some(0.75));
}

#[test]
fn rank_uses_compacted_bucket_midpoints() {
    let mut sketch = UddSketch::new(128, 0.1).unwrap();
    let gamma = (1.0 + sketch.initial_error()) / (1.0 - sketch.initial_error());
    let values: Vec<_> = (1..=4)
        .map(|index| gamma.powf(index as f64 - 0.5))
        .collect();
    sketch.add_batch(&values).unwrap();
    sketch.compact().unwrap();

    assert_eq!(sketch.rank(values[0]).unwrap(), Some(0.25));
    assert_eq!(sketch.rank(values[1]).unwrap(), Some(0.25));
    assert_eq!(sketch.rank(values[2]).unwrap(), Some(0.75));
    assert_eq!(sketch.rank(values[3]).unwrap(), Some(0.75));
}

#[test]
fn rank_rejects_nan_for_a_populated_sketch() {
    let mut sketch = UddSketch::new(128, 0.01).unwrap();
    sketch.add(1.0).unwrap();

    assert!(matches!(sketch.rank(f64::NAN), Err(Error::InvalidInput(_))));
}

#[test]
fn finite_extremes_have_finite_representatives() {
    for value in [f64::from_bits(1), f64::MAX] {
        let mut sketch = UddSketch::new(50, 0.1).unwrap();
        sketch.add(value).unwrap();
        let estimate = sketch.quantile(0.5).unwrap().unwrap();
        assert!(estimate.is_finite() && estimate > 0.0);
        assert!(
            (estimate - value).abs() / value <= sketch.max_error(),
            "value={value:e}, estimate={estimate:e}"
        );
    }
}

#[test]
fn quantile_orders_negative_zero_and_positive_values() {
    let mut sketch = UddSketch::new(50, 0.01).unwrap();
    for value in [-10.0, -1.0, 0.0, 1.0, 10.0] {
        sketch.add(value).unwrap();
    }
    assert!(sketch.quantile(0.0).unwrap().unwrap() < 0.0);
    assert_eq!(sketch.quantile(0.5).unwrap(), Some(0.0));
    assert!(sketch.quantile(1.0).unwrap().unwrap() > 0.0);
}
