use timescaledb_uddsketch::UDDSketch as TimescaleSketch;
use uddsketch::UddSketch;

#[test]
fn quantile_accuracy_matches_timescaledb_reference() {
    let values: Vec<_> = (1..=100_000)
        .map(|value| {
            let magnitude = 1.0002_f64.powi(value % 50_000);
            if value % 7 == 0 {
                -magnitude
            } else {
                magnitude
            }
        })
        .collect();
    let mut ours = UddSketch::new(128, 0.01).unwrap();
    ours.add_batch(&values).unwrap();
    let mut reference = TimescaleSketch::new(128, 0.01);
    for &value in &values {
        reference.add_value(value);
    }

    assert_eq!(ours.count(), reference.count());
    assert!((ours.max_error() - reference.max_error()).abs() < 1e-12);
    for q in [0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0] {
        let ours_value = ours.quantile(q).unwrap().unwrap();
        let reference_value = reference.estimate_quantile(q);
        let scale = ours_value.abs().max(reference_value.abs()).max(1.0);
        assert!(
            (ours_value - reference_value).abs() / scale
                <= ours.max_error().max(reference.max_error()) * 2.0,
            "q={q}: ours={ours_value}, reference={reference_value}"
        );
    }
}

#[test]
fn github_reference_revision_has_expected_basic_behavior() {
    let mut reference = TimescaleSketch::new(128, 0.01);
    for value in [1.0, 2.0, 3.0] {
        reference.add_value(value);
    }
    assert_eq!(reference.count(), 3);
    assert_eq!(reference.sum(), 6.0);
}
