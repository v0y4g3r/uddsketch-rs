mod support;

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use timescaledb_uddsketch::UDDSketch as TimescaleSketch;
use uddsketch::UddSketch;

fn ingest(c: &mut Criterion) {
    let mut group = c.benchmark_group("ingest");
    for size in [32_usize, 1024, 8192] {
        let values = support::workload(size);
        group.throughput(Throughput::Elements(size as u64));
        group.bench_with_input(
            BenchmarkId::new("timescaledb_add_loop", size),
            &values,
            |b, values| {
                b.iter(|| {
                    let mut sketch = TimescaleSketch::new(128, 0.01);
                    for &value in values {
                        sketch.add_value(black_box(value));
                    }
                    black_box(sketch)
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("ordered_add_loop", size),
            &values,
            |b, values| {
                b.iter(|| {
                    let mut sketch = UddSketch::new(128, 0.01).unwrap();
                    for &value in values {
                        sketch.add(black_box(value)).unwrap();
                    }
                    black_box(sketch)
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("ordered_add_batch", size),
            &values,
            |b, values| {
                b.iter(|| {
                    let mut sketch = UddSketch::new(128, 0.01).unwrap();
                    sketch.add_batch(black_box(values)).unwrap();
                    black_box(sketch)
                });
            },
        );
        #[cfg(feature = "simd")]
        group.bench_with_input(
            BenchmarkId::new("ordered_add_batch_simd", size),
            &values,
            |b, values| {
                b.iter(|| {
                    let mut sketch = UddSketch::new(128, 0.01).unwrap();
                    sketch.add_batch_simd(black_box(values)).unwrap();
                    black_box(sketch)
                });
            },
        );
    }
    group.finish();
}

criterion_group!(benches, ingest);
criterion_main!(benches);
