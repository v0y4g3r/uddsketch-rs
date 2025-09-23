#![cfg(feature = "simd")]

use rand::{RngExt, SeedableRng};
use uddsketch::UddSketch;

fn assert_simd_matches_scalar(values: &[f64], error: f64) {
    let mut scalar = UddSketch::new(128, error).unwrap();
    for &value in values {
        scalar.add(value).unwrap();
    }
    let mut simd = UddSketch::new(128, error).unwrap();
    simd.add_batch_simd(values).unwrap();
    assert_eq!(simd, scalar);
}

#[test]
fn simd_matches_scalar_for_random_finite_values() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(0x5eed);
    let values: Vec<_> = (0..20_000)
        .map(|_| {
            loop {
                let value = f64::from_bits(rng.random());
                if !value.is_nan() {
                    break value;
                }
            }
        })
        .collect();
    for error in [1e-12, 1e-9, 1e-6, 0.001, 0.01, 0.5] {
        assert_simd_matches_scalar(&values, error);
    }
}

#[test]
fn simd_matches_scalar_around_bucket_boundaries() {
    for error in [1e-9_f64, 1e-6, 0.001, 0.01, 0.5] {
        let gamma = (1.0 + error) / (1.0 - error);
        let mut values = vec![0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY];
        for index in -100..=100 {
            let boundary = gamma.powi(index);
            values.extend([
                boundary.next_down(),
                boundary,
                boundary.next_up(),
                -boundary.next_down(),
                -boundary,
                -boundary.next_up(),
            ]);
        }
        for offset in 0..16 {
            assert_simd_matches_scalar(&values[offset..], error);
        }
    }
}
