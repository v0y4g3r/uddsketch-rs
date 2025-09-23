use rand::{RngExt, SeedableRng};
use timescaledb_uddsketch::UDDSketch as TimescaleSketch;
use uddsketch::UddSketch;

const QUANTILES: [f64; 13] = [
    0.0, 0.000_1, 0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 0.999_9, 1.0,
];

fn repeated_scalar(values: &[f64], max_buckets: u32, error: f64) -> UddSketch {
    let mut sketch = UddSketch::new(max_buckets, error).unwrap();
    for &value in values {
        sketch.add(value).unwrap();
    }
    sketch
}

fn scalar_batch(values: &[f64], max_buckets: u32, error: f64) -> UddSketch {
    let mut sketch = UddSketch::new(max_buckets, error).unwrap();
    sketch.add_batch_scalar(values).unwrap();
    sketch
}

#[cfg(feature = "simd")]
fn simd_batch(values: &[f64], max_buckets: u32, error: f64) -> UddSketch {
    let mut sketch = UddSketch::new(max_buckets, error).unwrap();
    sketch.add_batch_simd(values).unwrap();
    sketch
}

fn timescale(values: &[f64], max_buckets: u32, error: f64) -> TimescaleSketch {
    let mut sketch = TimescaleSketch::new(max_buckets, error);
    for &value in values {
        sketch.add_value(value);
    }
    sketch
}

fn exact_quantile(sorted: &[f64], quantile: f64) -> f64 {
    let index = if quantile == 1.0 {
        sorted.len() - 1
    } else {
        ((sorted.len() as f64 * quantile) as usize).min(sorted.len() - 1)
    };
    sorted[index]
}

fn assert_estimate_within_error(
    implementation: &str,
    quantile: f64,
    estimate: f64,
    expected: f64,
    max_error: f64,
) {
    if expected == 0.0 {
        assert_eq!(
            estimate, 0.0,
            "{implementation}: q={quantile}, expected zero, estimate={estimate:e}"
        );
        return;
    }
    assert!(
        estimate.is_finite(),
        "{implementation}: q={quantile}, finite expected={expected:e}, estimate={estimate}"
    );
    let relative_error = (estimate - expected).abs() / expected.abs();
    assert!(
        relative_error <= max_error + 1e-12,
        "{implementation}: q={quantile}, expected={expected:e}, estimate={estimate:e}, relative_error={relative_error:e}, max_error={max_error:e}"
    );
}

fn assert_matches_timescale(values: &[f64], max_buckets: u32, error: f64) {
    assert!(!values.is_empty());
    assert!(values.iter().all(|value| value.is_finite()));

    let repeated = repeated_scalar(values, max_buckets, error);
    let batch = scalar_batch(values, max_buckets, error);
    assert_eq!(batch, repeated, "scalar batch differs from repeated add");

    #[cfg(feature = "simd")]
    {
        let simd = simd_batch(values, max_buckets, error);
        assert_eq!(simd, repeated, "SIMD batch differs from repeated add");
    }

    let reference = timescale(values, max_buckets, error);
    assert_eq!(repeated.count(), reference.count());
    assert_eq!(repeated.sum().to_bits(), reference.sum().to_bits());
    assert_eq!(
        repeated.mean().unwrap().to_bits(),
        reference.mean().to_bits()
    );
    assert_eq!(
        repeated.times_compacted(),
        reference.times_compacted(),
        "compaction counts differ"
    );
    assert_eq!(
        repeated.max_error().to_bits(),
        reference.max_error().to_bits()
    );

    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    for quantile in QUANTILES {
        let expected = exact_quantile(&sorted, quantile);
        let ours = repeated.quantile(quantile).unwrap().unwrap();
        let theirs = reference.estimate_quantile(quantile);
        assert_estimate_within_error(
            "ordered scalar",
            quantile,
            ours,
            expected,
            repeated.max_error(),
        );
        assert_estimate_within_error(
            "TimescaleDB",
            quantile,
            theirs,
            expected,
            reference.max_error(),
        );

        if expected == 0.0 {
            assert_eq!(ours, theirs, "q={quantile}");
        } else {
            let relative_difference = (ours - theirs).abs() / expected.abs();
            let combined_error = repeated.max_error() + reference.max_error();
            assert!(
                relative_difference <= combined_error + 1e-12,
                "q={quantile}: ours={ours:e}, TimescaleDB={theirs:e}, expected={expected:e}, relative_difference={relative_difference:e}, combined_error={combined_error:e}"
            );
        }
    }
}

#[test]
fn scalar_and_simd_match_timescale_for_mixed_signs_and_zeroes() {
    let values: Vec<_> = (-5_000..=5_000)
        .map(|value| match value % 13 {
            0 => 0.0,
            _ => value as f64 / 17.0,
        })
        .collect();
    assert_matches_timescale(&values, 512, 0.01);
}

#[test]
fn scalar_and_simd_match_timescale_when_compaction_is_required() {
    let values: Vec<_> = (0..20_000)
        .map(|index| {
            let magnitude = 1.001_f64.powi(index - 10_000);
            if index % 5 < 2 { -magnitude } else { magnitude }
        })
        .collect();
    assert_matches_timescale(&values, 32, 0.001);
}

#[test]
fn scalar_and_simd_match_timescale_around_bucket_boundaries() {
    for error in [1e-9_f64, 1e-6, 0.001, 0.01, 0.2] {
        let gamma = (1.0 + error) / (1.0 - error);
        let mut values = vec![0.0, -0.0];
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
        assert_matches_timescale(&values, 512, error);
    }
}

#[test]
fn scalar_and_simd_match_timescale_for_seeded_random_finite_values() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(0x0007_1de5_ca1e);
    let mut values = Vec::with_capacity(20_000);
    for index in 0..20_000 {
        if index % 17 == 0 {
            values.push(0.0);
            continue;
        }
        let sign = (rng.random::<u64>() & 1) << 63;
        let exponent = rng.random_range(223_u64..=1_823) << 52;
        let mantissa = rng.random::<u64>() & 0x000f_ffff_ffff_ffff;
        values.push(f64::from_bits(sign | exponent | mantissa));
    }
    assert_matches_timescale(&values, 128, 0.01);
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
