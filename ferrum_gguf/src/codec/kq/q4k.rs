use super::*;

/// Bytes of one Q4_K super-block.
pub const Q4K_BLOCK: usize = 4 + 12 + QK_K / 2;

/// `v` as a 6-bit multiple of `unit` (0 when `unit` is 0).
fn six_bits(v: f32, unit: f32) -> u8 {
    if unit > 0.0 {
        nearest_int(v / unit).clamp(0, 63) as u8
    } else {
        0
    }
}

/// Pack eight 6-bit scales and mins into ggml's 12 bytes (the inverse of `blocks::scale_min`).
fn pack_scales(ls: &[u8; 8], lm: &[u8; 8]) -> [u8; 12] {
    let mut s = [0u8; 12];
    for j in 0..8 {
        if j < 4 {
            s[j] |= ls[j];
            s[j + 4] |= lm[j];
        } else {
            s[j + 4] = (ls[j] & 15) | ((lm[j] & 15) << 4);
            s[j - 4] |= (ls[j] >> 4) << 6;
            s[j] |= (lm[j] >> 4) << 6;
        }
    }
    s
}

/// Encode whole super-blocks as Q4_K; the length must be a multiple of 256.
pub fn encode_q4k(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / QK_K * Q4K_BLOCK);
    for blk in data.chunks_exact(QK_K) {
        let (mut scale, mut min) = ([0.0f32; 8], [0.0f32; 8]);
        for (j, sub) in blk.chunks_exact(32).enumerate() {
            let lo = sub.iter().copied().fold(0.0f32, f32::min);
            let hi = sub.iter().copied().fold(f32::MIN, f32::max);
            (scale[j], min[j]) = ((hi - lo) / 15.0, -lo);
        }
        let d = f32_to_f16(scale.iter().copied().fold(0.0, f32::max) / 63.0);
        let dmin = f32_to_f16(min.iter().copied().fold(0.0, f32::max) / 63.0);
        let (d32, dmin32) = (f16_to_f32(d), f16_to_f32(dmin));
        let ls: [u8; 8] = std::array::from_fn(|j| six_bits(scale[j], d32));
        let lm: [u8; 8] = std::array::from_fn(|j| six_bits(min[j], dmin32));
        // quantise against the rounded scales the decoder will use
        let level = |i: usize| {
            let (sc, m) = (d32 * f32::from(ls[i / 32]), dmin32 * f32::from(lm[i / 32]));
            if sc == 0.0 {
                0
            } else {
                nearest_int((blk[i] + m) / sc).clamp(0, 15) as u8
            }
        };
        out.extend_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&dmin.to_le_bytes());
        out.extend_from_slice(&pack_scales(&ls, &lm));
        for pair in 0..4 {
            for l in 0..32 {
                out.push(level(64 * pair + l) | (level(64 * pair + 32 + l) << 4));
            }
        }
    }
    out
}
