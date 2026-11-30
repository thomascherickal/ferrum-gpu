use super::*;
use crate::blocks::dequant;
use crate::{GGML_Q4_K, GGML_Q6_K};

fn wave(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.37).sin() * 0.8 + ((i * 7 % 13) as f32 - 6.0) * 0.02)
        .collect()
}

fn rmse(a: &[f32], b: &[f32]) -> f32 {
    (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / a.len() as f32).sqrt()
}

#[test]
fn q4k_round_trips_through_the_decoder() {
    let data = wave(512);
    let bytes = encode_q4k(&data);
    assert_eq!((bytes.len(), Q4K_BLOCK), (2 * 144, 144));
    let back = dequant(GGML_Q4_K, &bytes).unwrap();
    let e = rmse(&data, &back);
    assert!(e < 0.04, "Q4_K rmse {e}");
}

#[test]
fn q6k_round_trips_through_the_decoder_more_closely() {
    let data = wave(512);
    let bytes = encode_q6k(&data);
    assert_eq!((bytes.len(), Q6K_BLOCK), (2 * 210, 210));
    let back = dequant(GGML_Q6_K, &bytes).unwrap();
    let (e6, e4) = (
        rmse(&data, &back),
        rmse(&data, &dequant(GGML_Q4_K, &encode_q4k(&data)).unwrap()),
    );
    assert!(e6 < 0.01 && e6 < e4, "Q6_K rmse {e6}, Q4_K {e4}");
}

#[test]
fn zeros_and_constant_blocks_stay_exact() {
    let z = vec![0.0f32; 256];
    assert_eq!(dequant(GGML_Q4_K, &encode_q4k(&z)).unwrap(), z);
    assert_eq!(dequant(GGML_Q6_K, &encode_q6k(&z)).unwrap(), z);
    // a positive constant: min clamps to 0 and every level is the top one
    let c = vec![0.5f32; 256];
    assert!(rmse(&c, &dequant(GGML_Q4_K, &encode_q4k(&c)).unwrap()) < 1e-3);
    assert!(rmse(&c, &dequant(GGML_Q6_K, &encode_q6k(&c)).unwrap()) < 1e-3);
}

#[test]
fn the_six_bit_scales_of_every_sub_block_survive_packing() {
    // sub-blocks with very different ranges exercise every packed scale and min, high bits included
    let data: Vec<f32> = (0..256)
        .map(|i| ((i % 32) as f32 - 7.0) * (1 + i / 32) as f32 * 0.01)
        .collect();
    let back = dequant(GGML_Q4_K, &encode_q4k(&data)).unwrap();
    for j in 0..8 {
        let s = 32 * j..32 * j + 32;
        let e = rmse(&data[s.clone()], &back[s]);
        assert!(e < 0.02 * (1 + j) as f32, "sub-block {j}: {e}");
    }
}

#[test]
fn the_type_dispatch_writes_both_k_formats() {
    let data = wave(256);
    assert_eq!(
        crate::quant::encode(GGML_Q4_K, &data).unwrap(),
        encode_q4k(&data)
    );
    assert_eq!(
        crate::quant::encode(GGML_Q6_K, &data).unwrap(),
        encode_q6k(&data)
    );
}
