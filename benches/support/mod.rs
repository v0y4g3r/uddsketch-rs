pub fn workload(size: usize) -> Vec<f64> {
    (0..size)
        .map(|index| {
            let exponent = (index % 20_000) as i32 - 10_000;
            let value = 1.0005_f64.powi(exponent);
            match index % 11 {
                0 => 0.0,
                1 | 2 => -value,
                _ => value,
            }
        })
        .collect()
}
