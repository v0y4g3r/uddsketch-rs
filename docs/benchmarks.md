# Benchmark notes

Date: 2026-08-12

These are short Criterion smoke measurements used to validate implementation direction, not statistically rigorous release claims.

## Environment

- CPU: AMD Ryzen 9 9950X3D
- Rust: `rustc 1.94.0-nightly (fabece9e9 2025-12-25)`
- LLVM: 21.1.8
- Architecture: x86-64 with AVX2 and AVX-512
- Reference: TimescaleDB Toolkit revision `ddcba39c2136db971a43eaffb204795c5896b067`

## Commands

```bash
cargo bench --bench ingest -- --warm-up-time 0.2 --measurement-time 0.5 --sample-size 10
RUSTFLAGS="-C target-cpu=native" cargo bench --features simd --bench ingest -- 8192 --warm-up-time 0.2 --measurement-time 0.5 --sample-size 10
cargo bench --bench codec -- --warm-up-time 0.2 --measurement-time 0.5 --sample-size 10
```

## Representative results

### Ingestion

Default build, 8192-value log-uniform mixed-sign workload:

| Implementation | Time | Throughput |
|---|---:|---:|
| TimescaleDB `add_value` loop | ~218 µs | ~37.5 M values/s |
| Ordered `add` loop | ~84 µs | ~97.6 M values/s |
| Ordered scalar `add_batch` | ~49.6 µs | ~165 M values/s |

With `-C target-cpu=native`, explicitly separating scalar and SIMD paths:

| Implementation | Time | Throughput |
|---|---:|---:|
| Ordered scalar batch | ~39.7 µs | ~206 M values/s |
| Ordered portable-SIMD batch | ~41.3 µs | ~198 M values/s |

The tested portable-SIMD polynomial and exact-boundary fallback did not beat LLVM's optimized scalar path for this distribution. Consequently, `add_batch` remains scalar by default and SIMD is explicit.

### Codec

For a 100,000-value, 128-bucket workload:

| Operation | TimescaleDB extension-compatible path | Ordered v1 path |
|---|---:|---:|
| Encoded size | 210 bytes | 186 bytes |
| Encode | ~1.83 µs | ~0.33 µs |
| Decode | ~1.19 µs | ~1.01 µs |
| Borrowed parse | n/a | ~0.43 µs |
| Decode/merge path | ~1.9 µs | ~1.3 µs encoded merge |

The fixed 48-byte versioned header limits size wins for small 128-bucket states, while direct encoding substantially improves CPU time. Delta-encoding counts reduced the v1 payload below the reproduced TimescaleDB extension format for this workload.

Run full-duration Criterion benchmarks on deployment hardware before making capacity decisions.
