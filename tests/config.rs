use uddsketch::{Error, UddSketch};

#[test]
fn rejects_bucket_limits_that_cannot_represent_all_sign_domains() {
    for max_buckets in 0..7 {
        assert!(matches!(
            UddSketch::new(max_buckets, 0.01),
            Err(Error::InvalidConfig(_))
        ));
    }
}

#[test]
fn rejects_invalid_initial_error() {
    for error in [f64::NAN, f64::INFINITY, 0.0, 1e-13, 1.0] {
        assert!(matches!(
            UddSketch::new(128, error),
            Err(Error::InvalidConfig(_))
        ));
    }
}

#[test]
fn accepts_valid_configuration() {
    let sketch = UddSketch::new(128, 0.01).unwrap();
    assert_eq!(sketch.max_buckets(), 128);
    assert_eq!(sketch.initial_error(), 0.01);
    assert_eq!(sketch.count(), 0);
}
