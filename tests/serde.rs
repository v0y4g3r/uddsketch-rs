#![cfg(feature = "serde")]

use uddsketch::UddSketch;

#[test]
fn serde_roundtrip_uses_stable_encoding() {
    let mut sketch = UddSketch::new(128, 0.01).unwrap();
    sketch.add_batch(&[-10.0, 0.0, 1.0, 100.0]).unwrap();

    let serialized = bincode::serialize(&sketch).unwrap();
    let decoded: UddSketch = bincode::deserialize(&serialized).unwrap();
    assert_eq!(decoded, sketch);

    let stable = sketch.encode().unwrap();
    assert!(serialized.ends_with(&stable));
}
