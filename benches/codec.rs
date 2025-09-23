mod support;
#[path = "support/timescaledb_codec.rs"]
mod timescaledb_codec;

use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use timescaledb_uddsketch::UDDSketch as TimescaleSketch;
use uddsketch::{UddSketch, UddSketchRef};

fn codec(c: &mut Criterion) {
    let values = support::workload(100_000);
    let mut ours = UddSketch::new(128, 0.01).unwrap();
    ours.add_batch(&values).unwrap();
    let mut reference = TimescaleSketch::new(128, 0.01);
    for &value in &values {
        reference.add_value(value);
    }
    let ours_bytes = ours.encode().unwrap();
    let reference_bytes = timescaledb_codec::encode(&reference);
    eprintln!(
        "encoded size: ordered={} bytes, timescaledb={} bytes",
        ours_bytes.len(),
        reference_bytes.len()
    );

    let mut group = c.benchmark_group("codec");
    group.bench_function("timescaledb_encode", |b| {
        b.iter(|| timescaledb_codec::encode(black_box(&reference)))
    });
    group.bench_function("ordered_encode", |b| {
        b.iter(|| black_box(&ours).encode().unwrap())
    });
    group.bench_function("timescaledb_decode", |b| {
        b.iter(|| timescaledb_codec::decode(black_box(&reference_bytes)))
    });
    group.bench_function("ordered_decode", |b| {
        b.iter(|| UddSketch::decode(black_box(&ours_bytes)).unwrap())
    });
    group.bench_function("ordered_parse", |b| {
        b.iter(|| UddSketchRef::parse(black_box(&ours_bytes)).unwrap())
    });
    group.bench_function("timescaledb_decode_then_merge", |b| {
        b.iter_batched(
            || TimescaleSketch::new(128, 0.01),
            |mut target| {
                let decoded = timescaledb_codec::decode(black_box(&reference_bytes));
                target.merge_sketch(&decoded);
                black_box(target)
            },
            BatchSize::SmallInput,
        )
    });
    group.bench_function("ordered_merge_encoded", |b| {
        b.iter_batched(
            || UddSketch::new(128, 0.01).unwrap(),
            |mut target| {
                target.merge_encoded(black_box(&ours_bytes)).unwrap();
                black_box(target)
            },
            BatchSize::SmallInput,
        )
    });
    group.finish();
}

criterion_group!(benches, codec);
criterion_main!(benches);
