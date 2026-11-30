//! Q4_K (ggml type 12) and Q6_K (ggml type 14) encoders, in the byte layouts `blocks::dequant`
//! decodes (and llama.cpp reads):
//! - Q4_K, 144 bytes per 256 values: `d`, `dmin` (f16), 12 bytes of packed 6-bit scales and mins
//!   for eight 32-value sub-blocks, 128 bytes of 4-bit quants; value = d * sc * q - dmin * m.
//! - Q6_K, 210 bytes per 256 values: 128 bytes of low nibbles, 64 bytes of high 2-bit pairs, 16
//!   signed 8-bit scales for 16-value sub-blocks, `d` (f16); value = d * sc * (q - 32).
//!
// ponytail: each sub-block's scale (and min) comes from its min and max, not ggml's searched
// least-squares fit (`make_qkx2_quants` / `make_qx_quants`), so the error is somewhat above
// llama.cpp's for the same format; port that search if the gap matters.
use crate::f16::{f16_to_f32, f32_to_f16};
use crate::q2k::nearest_int;
use crate::QK_K;
mod q4k;
pub use q4k::*;
mod q6k;
pub use q6k::*;

#[cfg(test)]
mod tests;
