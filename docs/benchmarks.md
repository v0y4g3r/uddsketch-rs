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
taskset -c 0 env RUSTFLAGS="-C target-cpu=native" cargo bench --features simd --bench ingest -- --warm-up-time 1 --measurement-time 3 --sample-size 30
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

With `-C target-cpu=native`, CPU affinity fixed to CPU 0, vectorized safety masks, and dense aggregation of compact tagged-key ranges:

| Batch size | Ordered scalar batch | Ordered portable-SIMD batch | SIMD speedup |
|---:|---:|---:|---:|
| 32 | ~339 ns | ~222 ns | ~1.53x |
| 1,024 | ~5.61 µs | ~4.12 µs | ~1.36x |
| 8,192 | ~43.67 µs | ~32.21 µs | ~1.36x |

The SIMD mapper emits order-preserving tags. Compact finite tag spans are aggregated with dense counters in `O(n + range)` time, avoiding both sign-buffer writes and comparison sorting; sparse spans fall back to an order-preserving sign split and per-sign sort. An earlier direct whole-array comparison sort regressed to ~6.68 µs at 1,024 and ~63.30 µs at 8,192 because mixed signs destroyed the nearly sorted per-sign runs. The adaptive dense path retains exact scalar bucket semantics and improves larger-batch SIMD scaling. `add_batch` remains scalar by default until gains are confirmed across deployment CPUs; SIMD remains available explicitly through `add_batch_simd`.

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
