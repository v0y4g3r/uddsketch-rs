use proptest::prelude::*;
use uddsketch::UddSketch;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn batch_roundtrip_and_repeated_add_agree(
        values in proptest::collection::vec(any::<f64>().prop_filter(
            "UDDSketch rejects NaN",
            |value| !value.is_nan(),
        ), 0..512),
        max_buckets in 7_u32..256,
    ) {
        let mut repeated = UddSketch::new(max_buckets, 0.01).unwrap();
        for &value in &values {
            repeated.add(value).unwrap();
        }

        let mut batch = UddSketch::new(max_buckets, 0.01).unwrap();
        batch.add_batch(&values).unwrap();
        prop_assert_eq!(&batch, &repeated);
        prop_assert!(batch.bucket_count() <= max_buckets as usize);
        prop_assert_eq!(batch.buckets().map(|(_, count)| count).sum::<u64>(), batch.count());

        let encoded = batch.encode().unwrap();
        prop_assert_eq!(UddSketch::decode(&encoded).unwrap(), batch);
    }

    #[test]
    fn rank_is_bounded_and_monotonic(
        values in proptest::collection::vec(any::<f64>().prop_filter(
            "UDDSketch rejects NaN",
            |value| !value.is_nan(),
        ), 1..256),
        first_query in -1.0e300_f64..1.0e300,
        second_query in -1.0e300_f64..1.0e300,
    ) {
        let mut sketch = UddSketch::new(64, 0.01).unwrap();
        sketch.add_batch(&values).unwrap();
        let (lower, upper) = if first_query <= second_query {
            (first_query, second_query)
        } else {
            (second_query, first_query)
        };

        let lower_rank = sketch.rank(lower).unwrap().unwrap();
        let upper_rank = sketch.rank(upper).unwrap().unwrap();
        prop_assert!((0.0..=1.0).contains(&lower_rank));
        prop_assert!((0.0..=1.0).contains(&upper_rank));
        prop_assert!(lower_rank <= upper_rank);
    }

    #[test]
    fn merge_matches_concatenated_ingestion_without_forced_compaction(
        left in proptest::collection::vec(-1.0e6_f64..1.0e6, 0..64),
        right in proptest::collection::vec(-1.0e6_f64..1.0e6, 0..64),
    ) {
        let mut merged = UddSketch::new(1024, 0.01).unwrap();
        merged.add_batch(&left).unwrap();
        let mut other = UddSketch::new(1024, 0.01).unwrap();
        other.add_batch(&right).unwrap();
        merged.merge(&other).unwrap();

        let mut concatenated = UddSketch::new(1024, 0.01).unwrap();
        for value in left.iter().chain(&right) {
            concatenated.add(*value).unwrap();
        }
        prop_assert_eq!(merged.count(), concatenated.count());
        prop_assert_eq!(merged.buckets().collect::<Vec<_>>(), concatenated.buckets().collect::<Vec<_>>());
        prop_assert_eq!(merged.times_compacted(), concatenated.times_compacted());
        let sum_abs = left.iter().chain(&right).map(|value| value.abs()).sum::<f64>();
        let tolerance = sum_abs * f64::EPSILON * (left.len() + right.len()).max(1) as f64;
        prop_assert!((merged.sum() - concatenated.sum()).abs() <= tolerance);
    }
}
