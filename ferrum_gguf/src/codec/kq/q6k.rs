use super::*;

/// Bytes of one Q6_K super-block.
pub const Q6K_BLOCK: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;

/// Encode whole super-blocks as Q6_K; the length must be a multiple of 256.
pub fn encode_q6k(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / QK_K * Q6K_BLOCK);
    for blk in data.chunks_exact(QK_K) {
        // each 16-value sub-block spans -32..31 levels of its own scale
        let scale: [f32; 16] = std::array::from_fn(|j| {
            blk[16 * j..16 * j + 16]
                .iter()
                .fold(0.0f32, |a, v| a.max(v.abs()))
                / 31.0
        });
        let d = f32_to_f16(scale.iter().copied().fold(0.0, f32::max) / 127.0);
        let d32 = f16_to_f32(d);
        let sc: [i8; 16] = std::array::from_fn(|j| {
            if d32 > 0.0 {
                nearest_int(scale[j] / d32).clamp(-128, 127) as i8
            } else {
                0
            }
        });
        let level = |i: usize| {
            let s = d32 * f32::from(sc[i / 16]);
            let q = if s == 0.0 { 0 } else { nearest_int(blk[i] / s) };
            (q.clamp(-32, 31) + 32) as u8
        };
        let (mut ql, mut qh) = ([0u8; QK_K / 2], [0u8; QK_K / 4]);
        for half in 0..2 {
            let (o, lo, ho) = (half * 128, half * 64, half * 32);
            for l in 0..32 {
                let q: [u8; 4] = std::array::from_fn(|k| level(o + l + 32 * k));
                ql[lo + l] = (q[0] & 15) | ((q[2] & 15) << 4);
                ql[lo + l + 32] = (q[1] & 15) | ((q[3] & 15) << 4);
                qh[ho + l] =
                    (q[0] >> 4) | ((q[1] >> 4) << 2) | ((q[2] >> 4) << 4) | ((q[3] >> 4) << 6);
            }
        }
        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        out.extend(sc.iter().map(|&s| s as u8));
        out.extend_from_slice(&d.to_le_bytes());
    }
    out
}
