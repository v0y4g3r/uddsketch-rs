mod support;

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use timescaledb_uddsketch::UDDSketch as TimescaleSketch;
use uddsketch::{UddSketch, UddSketchRef};

fn query(c: &mut Criterion) {
    let values = support::workload(100_000);
    let mut ours = UddSketch::new(128, 0.01).unwrap();
    ours.add_batch(&values).unwrap();
    let encoded = ours.encode().unwrap();
    let view = UddSketchRef::parse(&encoded).unwrap();
    let mut reference = TimescaleSketch::new(128, 0.01);
    for &value in &values {
        reference.add_value(value);
    }

    let mut group = c.benchmark_group("quantile");
    for quantile in [0.5, 0.9, 0.99] {
        group.bench_with_input(
            BenchmarkId::new("timescaledb_owned", quantile),
            &quantile,
            |b, &q| b.iter(|| reference.estimate_quantile(black_box(q))),
        );
        group.bench_with_input(
            BenchmarkId::new("ordered_owned", quantile),
            &quantile,
            |b, &q| b.iter(|| ours.quantile(black_box(q)).unwrap()),
        );
        group.bench_with_input(
            BenchmarkId::new("ordered_encoded", quantile),
            &quantile,
            |b, &q| b.iter(|| view.quantile(black_box(q)).unwrap()),
        );
    }
    group.finish();
}

criterion_group!(benches, query);
criterion_main!(benches);
