mod support;

use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use timescaledb_uddsketch::UDDSketch as TimescaleSketch;
use uddsketch::UddSketch;

fn merge(c: &mut Criterion) {
    let left_values = support::workload(50_000);
    let mut right_values = support::workload(50_000);
    right_values.reverse();

    let mut ours_left = UddSketch::new(128, 0.01).unwrap();
    ours_left.add_batch(&left_values).unwrap();
    let mut ours_right = UddSketch::new(128, 0.01).unwrap();
    ours_right.add_batch(&right_values).unwrap();

    let mut reference_left = TimescaleSketch::new(128, 0.01);
    let mut reference_right = TimescaleSketch::new(128, 0.01);
    for &value in &left_values {
        reference_left.add_value(value);
    }
    for &value in &right_values {
        reference_right.add_value(value);
    }

    let mut group = c.benchmark_group("merge");
    group.bench_function("timescaledb_owned", |b| {
        b.iter_batched(
            || reference_left.clone(),
            |mut target| {
                target.merge_sketch(black_box(&reference_right));
                black_box(target)
            },
            BatchSize::SmallInput,
        )
    });
    group.bench_function("ordered_owned", |b| {
        b.iter_batched(
            || ours_left.clone(),
            |mut target| {
                target.merge(black_box(&ours_right)).unwrap();
                black_box(target)
            },
            BatchSize::SmallInput,
        )
    });
    group.finish();
}

criterion_group!(benches, merge);
criterion_main!(benches);
