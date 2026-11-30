// y[r, col] = sum_k x[r, k] * W[col, k] for the weight formats added after Q8_0, Q4_0 and F16:
// the same device layout (block-major records, record b * n + col, scale first as f32 bits
// converted exactly on the host), one invocation per output element, the dequantised value
// formed first and multiplied by x.
//   kind 3 (MXFP4): 5 words = scale + 16 bytes. The scale is the format's half scale 2^(e - 128).
//                   Byte j's low nibble is element j, its high nibble element j + 16; value =
//                   scale * KV[nibble] where KV holds twice the E2M1 values (0, 1, 2, 3, 4, 6, 8,
//                   12 and their negatives).
//   kind 4 (FP8 E4M3), kind 5 (FP8 E5M2): 9 words = scale + 32 codes, 4 per word; value = scale
//                   * the 8-bit float. The float is built from its bits (normal) or one exact
//                   power-of-two multiply (subnormal): no exp2, which GPUs may approximate.
//   kind 6 (Q2_K):  blocks of 256 elements, 22 words = d, dmin (f32 bits), 16 scale bytes, 64
//                   quant bytes. Sub-block `is` (16 of 16 elements) has scale byte sc: value =
//                   d * (sc & 15) * q - dmin * (sc >> 4) with q the 2-bit quant. Element order is
//                   half (128) -> shift (32) -> run (16) -> i, as ferrum_gguf::blocks decodes it.
//   kind 7 (Q4_K), kind 8 (Q6_K): 37 and 53 words per super-block of 256.
// Every kind is decoded element by element by common/dequant (`deq` for 32-blocks, `deq_k` for
// super-blocks), the same functions the per-column and tiled kernels use.
//! use common/qlinear_io

//! use common/dequant

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = gid(g);
    if (idx >= u.rows * u.n) { return; }
    let col = idx % u.n;
    let xb = (idx / u.n) * u.k;
    var acc = 0.0;
    if (u.kind >= 6u) {
        let kw = kwords(u.kind);
        for (var b = 0u; b < u.k / 256u; b = b + 1u) {
            for (var p = 0u; p < 256u; p = p + 1u) {
                acc = acc + x[xb + b * 256u + p] * deq_k(u.kind, (b * u.n + col) * kw, p);
            }
        }
    } else {
        let rw = record_words(u.kind);
        for (var b = 0u; b < u.k / 32u; b = b + 1u) {
            for (var e = 0u; e < 32u; e = e + 1u) {
                acc = acc + x[xb + b * 32u + e] * deq(u.kind, (b * u.n + col) * rw, e);
            }
        }
    }
    y[idx] = acc;
}
