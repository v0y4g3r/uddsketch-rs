# uddsketch

A compact Rust implementation of [UDDSketch](https://arxiv.org/abs/2004.08604), a mergeable quantile sketch with a guaranteed relative-error bound.

## Highlights

- Ordered sparse bucket vectors instead of a hash table and linked-list metadata.
- Scalar single-value and sort/RLE batch ingestion.
- Optional nightly `std::simd` mapper with exact scalar fallback near bucket boundaries.
- Canonical versioned binary format using delta encoding and `vu128` prefix-varints.
- Borrowed validated views for allocation-free encoded quantile and rank queries.
- Encoded merge without constructing a second owned sketch.
- Optional CRC32C and serde integration.

## Usage

```rust
use uddsketch::{UddSketch, UddSketchRef};

let mut sketch = UddSketch::new(128, 0.01)?;
sketch.add_batch(&[1.0, 2.0, 3.0, 100.0])?;

let median = sketch.quantile(0.5)?.unwrap();
assert!(median > 0.0);

let encoded = sketch.encode()?;
let borrowed = UddSketchRef::parse(&encoded)?;
assert_eq!(borrowed.quantile(0.5)?, Some(median));
assert_eq!(UddSketch::decode(&encoded)?, sketch);
# Ok::<(), uddsketch::Error>(())
```

## Semantics

- `initial_error` must be finite and in `[1e-12, 1)`.
- `max_buckets` must be at least seven. Positive and negative finite fixed-point buckets, signed infinity buckets, and zero are irreducible under compaction.
- NaN is rejected transactionally.
- Positive and negative infinity are retained in dedicated signed infinity buckets.
- Empty quantile and rank queries return `Ok(None)`.
- Merge requires identical maximum bucket count and bit-identical initial error.

## Batch and SIMD APIs

`add_batch` uses the measured default scalar batch path. When built with nightly and `--features simd`, `add_batch_simd` explicitly selects portable SIMD classification and logarithm approximation. Lanes whose approximate logarithm may cross a bucket boundary fall back to scalar `f64::ln`, so bucket keys remain identical.

The explicit API is intentional: on the development Ryzen 9 9950X3D workload, portable SIMD was slightly slower than optimized scalar batching. Applications should benchmark their distributions before selecting it.

```rust
# #[cfg(feature = "simd")]
# fn run() -> Result<(), uddsketch::Error> {
use uddsketch::UddSketch;
let mut sketch = UddSketch::new(128, 0.01)?;
sketch.add_batch_simd(&[1.0, 2.0, 3.0])?;
# Ok(())
# }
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

Quick development measurements are documented in [`docs/benchmarks.md`](docs/benchmarks.md). They are indicative rather than portable guarantees.

## Features

- `simd`: nightly portable SIMD mapper.
- `crc32c`: optional payload checksum support.
- `serde`: serialize/deserialize through the stable byte format.
