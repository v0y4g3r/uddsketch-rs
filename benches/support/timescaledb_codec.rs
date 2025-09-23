use serde::{Deserialize, Serialize};
use timescaledb_encodings::{delta, prefix_varint};
use timescaledb_uddsketch::{SketchHashKey, UDDSketch, UDDSketchMetadata};

#[derive(Serialize, Deserialize)]
struct SerializedUddSketch {
    alpha: f64,
    max_buckets: u32,
    num_buckets: u32,
    compactions: u32,
    count: u64,
    sum: f64,
    buckets: CompressedBuckets,
}

#[derive(Serialize, Deserialize)]
struct CompressedBuckets {
    negative_indexes: Vec<u8>,
    negative_counts: Vec<u8>,
    zero_bucket_count: u64,
    positive_indexes: Vec<u8>,
    positive_counts: Vec<u8>,
}

pub fn encode(sketch: &UDDSketch) -> Vec<u8> {
    let buckets = compress_buckets(sketch.bucket_iter());
    bincode::serialize(&SerializedUddSketch {
        alpha: sketch.max_error(),
        max_buckets: sketch.max_allowed_buckets(),
        num_buckets: sketch.current_buckets_count() as u32,
        compactions: u32::from(sketch.times_compacted()),
        count: sketch.count(),
        sum: sketch.sum(),
        buckets,
    })
    .unwrap()
}

pub fn decode(bytes: &[u8]) -> UDDSketch {
    let serialized: SerializedUddSketch = bincode::deserialize(bytes).unwrap();
    let negative_indexes: Vec<_> =
        prefix_varint::i64_decompressor(&serialized.buckets.negative_indexes)
            .map(delta::i64_decoder())
            .map(SketchHashKey::Negative)
            .collect();
    let positive_indexes: Vec<_> =
        prefix_varint::i64_decompressor(&serialized.buckets.positive_indexes)
            .map(delta::i64_decoder())
            .map(SketchHashKey::Positive)
            .collect();
    let negative_counts = prefix_varint::u64_decompressor(&serialized.buckets.negative_counts)
        .map(delta::u64_decoder());
    let positive_counts = prefix_varint::u64_decompressor(&serialized.buckets.positive_counts)
        .map(delta::u64_decoder());
    let zero_key = (serialized.buckets.zero_bucket_count != 0).then_some(SketchHashKey::Zero);
    let zero_count =
        (serialized.buckets.zero_bucket_count != 0).then_some(serialized.buckets.zero_bucket_count);

    UDDSketch::new_from_data(
        &UDDSketchMetadata {
            max_buckets: serialized.max_buckets,
            current_error: serialized.alpha,
            compactions: serialized.compactions as u8,
            values: serialized.count,
            sum: serialized.sum,
            buckets: serialized.num_buckets,
        },
        negative_indexes
            .into_iter()
            .chain(zero_key)
            .chain(positive_indexes),
        negative_counts.chain(zero_count).chain(positive_counts),
    )
}

fn compress_buckets(buckets: impl Iterator<Item = (SketchHashKey, u64)>) -> CompressedBuckets {
    let mut negative_indexes = prefix_varint::I64Compressor::with(delta::i64_encoder());
    let mut negative_counts = prefix_varint::U64Compressor::with(delta::u64_encoder());
    let mut positive_indexes = prefix_varint::I64Compressor::with(delta::i64_encoder());
    let mut positive_counts = prefix_varint::U64Compressor::with(delta::u64_encoder());
    let mut zero_bucket_count = 0;
    for (key, count) in buckets {
        match key {
            SketchHashKey::Negative(index) => {
                negative_indexes.push(index);
                negative_counts.push(count);
            }
            SketchHashKey::Zero => zero_bucket_count = count,
            SketchHashKey::Positive(index) => {
                positive_indexes.push(index);
                positive_counts.push(count);
            }
            SketchHashKey::Invalid => unreachable!(),
        }
    }
    CompressedBuckets {
        negative_indexes: negative_indexes.finish(),
        negative_counts: negative_counts.finish(),
        zero_bucket_count,
        positive_indexes: positive_indexes.finish(),
        positive_counts: positive_counts.finish(),
    }
}
