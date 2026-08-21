# uddsketch

[![CI](https://github.com/v0y4g3r/uddsketch-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/v0y4g3r/uddsketch-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/uddsketch-rs.svg)](https://crates.io/crates/uddsketch-rs)

A compact Rust implementation of [UDDSketch](https://arxiv.org/abs/2004.08604), a mergeable quantile sketch with a guaranteed relative-error bound.

The algorithm follows the paper [UDDSketch: Accurate Tracking of Quantiles in Data Streams](https://arxiv.org/abs/2004.08604) by Italo Epicoco, Catiuscia Melle, Massimo Cafaro, Marco Pulimeno, and Giuseppe Morleo, and its [reference C implementation](https://github.com/cafaro/UDDSketch) (the collapsing-all store variant, where compaction maps every bucket index `i` to `ceil(i / 2)` and squares `gamma`).

## Highlights

- Ordered sparse bucket vectors instead of a hash table and linked-list metadata.
- Scalar single-value and sort/RLE batch ingestion.
- Optional nightly `std::simd` mapper with exact scalar fallback near bucket boundaries.
- Canonical versioned binary format using delta encoding and `vu128` prefix-varints.
- Borrowed validated views for allocation-free encoded quantile and rank queries.
- Encoded merge without constructing a second owned sketch.
- Optional CRC32C and serde integration.
- **100% safe Rust:** this crate contains no unsafe code and enforces `#![forbid(unsafe_code)]`; dependencies may use unsafe internally.

## Usage

```rust
use uddsketch::{UddSketch, UddSketchRef};

let mut sketch = UddSketch::new(128, 0.01)?;
sketch.add_batch(&[1.0, 2.0, 3.0, 100.0])?;

// The nearest-rank median of [1.0, 2.0, 3.0, 100.0] is the bucket
// representative of 3.0, honoring the 1% relative-error guarantee.
let median = sketch.quantile(0.5)?.unwrap();
assert_eq!(median, 2.9742334234767016);

// Rank uses the midpoint of the matching bucket: two values are below 3.0,
// and the bucket containing 3.0 contributes half its count.
assert_eq!(sketch.rank(3.0)?, Some(0.625));

let encoded = sketch.encode()?;
let borrowed = UddSketchRef::parse(&encoded)?;
assert_eq!(borrowed.quantile(0.5)?, Some(median));
assert_eq!(borrowed.rank(3.0)?, Some(0.625));
assert_eq!(UddSketch::decode(&encoded)?, sketch);
Ok::<(), uddsketch::Error>(())
```

## Semantics

- `initial_error` must be finite and in `[1e-12, 1)`.
- `max_buckets` must be at least seven. Positive and negative finite fixed-point buckets, signed infinity buckets, and zero are irreducible under compaction.
- NaN is rejected transactionally.
- Positive and negative infinity are retained in dedicated signed infinity buckets.
- Empty quantile and rank queries return `Ok(None)`.
- `rank(value)` estimates the quantile rank of `value`; buckets below it contribute their full counts, while the bucket containing it contributes half its count because ordering within a bucket is not retained.
- Merge requires identical maximum bucket count and bit-identical initial error.

## Batch and SIMD APIs

`add_batch` uses the measured default scalar batch path. When built with nightly and `--features simd`, `add_batch_simd` explicitly selects portable SIMD classification and logarithm approximation. Lanes whose approximate logarithm may cross a bucket boundary fall back to scalar `f64::ln`, so bucket keys remain identical.

The explicit API is intentional: after vectorizing the safety masks and aggregating compact tagged-key ranges with dense counters, portable SIMD is faster on the development Ryzen 9 9950X3D workload, but the gain depends on batch size and input distribution. Sparse tag ranges fall back to an order-preserving sign split and comparison sort. Applications should benchmark their own deployment CPUs and workloads before selecting it.

```rust
#[cfg(feature = "simd")]
fn run() -> Result<(), uddsketch::Error> {
    use uddsketch::UddSketch;
    let mut sketch = UddSketch::new(128, 0.01)?;
    sketch.add_batch_simd(&[1.0, 2.0, 3.0])?;
    Ok(())
}
```

## Encoding

The stable v1 representation has a 48-byte little-endian header followed by canonical delta/prefix-varint bucket data. `UddSketchRef::parse` validates the complete input, including resource limits, ordering, counts, length, and optional checksum.

Use `EncodeOptions { checksum: true }` with the `crc32c` feature. With `serde`, serde serializers operate on the canonical encoded bytes rather than private vector layout.

## Benchmarks

Benchmarks compare this crate against TimescaleDB Toolkit's `uddsketch` and `encodings` packages fetched from GitHub revision `ddcba39c2136db971a43eaffb204795c5896b067`; no local repository path is required.

```bash
cargo bench
RUSTFLAGS="-C target-cpu=native" cargo bench --features simd
```

The benchmark groups cover ingestion, owned merge, encoding/decoding, encoded merge, and quantile queries. The codec benchmark also prints serialized sizes. Criterion HTML reports are written under `target/criterion`.

### Ingestion comparison

The following results compare TimescaleDB's per-value reference implementation with this crate's scalar and SIMD batch APIs in the same Criterion run. Measurements used an AMD Ryzen 9 9950X3D pinned to CPU 0, `rustc 1.94.0-nightly` with `-C target-cpu=native`, 128 buckets, 1% initial error, and TimescaleDB Toolkit revision `ddcba39c2136db971a43eaffb204795c5896b067`. The mixed-sign log-uniform workload contains approximately 9.1% zeroes.

| Values | TimescaleDB `add_value` | Scalar `add_batch` | SIMD `add_batch_simd` | Scalar vs TimescaleDB | SIMD vs TimescaleDB |
|---:|---:|---:|---:|---:|---:|
| 32 | 924 ns | 339 ns | 222 ns | 2.73x | 4.17x |
| 1,024 | 31.90 µs | 5.61 µs | 4.12 µs | 5.69x | 7.74x |
| 8,192 | 254.54 µs | 43.67 µs | 32.21 µs | 5.83x | 7.90x |

Reproduce the comparison with:

```bash
taskset -c 0 env RUSTFLAGS="-C target-cpu=native" \
  cargo bench --features simd --bench ingest -- \
  --warm-up-time 1 --measurement-time 3 --sample-size 30
```

These measurements describe this machine and workload, not portable performance guarantees. Scalar `add_batch` remains the default; use `add_batch_simd` explicitly after benchmarking the target environment. More development measurements are documented in [`docs/benchmarks.md`](docs/benchmarks.md).

## Features

- `simd`: nightly portable SIMD mapper.
- `crc32c`: optional payload checksum support.
- `serde`: serialize/deserialize through the stable byte format.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
