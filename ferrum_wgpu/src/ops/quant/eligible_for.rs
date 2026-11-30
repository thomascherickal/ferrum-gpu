use super::*;

/// Whether a matrix with this input width can be kept quantised in 32-element blocks (whole
/// blocks along `k`). Q2_K needs 256: use [`eligible_for`] when the format is known.
pub fn eligible(k: usize) -> bool {
    k > 0 && k.is_multiple_of(QK)
}

/// Whether a matrix with input width `k` fills whole blocks of `kind`.
pub fn eligible_for(kind: QKind, k: usize) -> bool {
    k > 0 && k.is_multiple_of(kind.elems())
}

/// The format a matrix of input width `k` is actually stored in when `kind` is requested: the K
/// formats need 256-wide blocks, so a width that is a whole number of 32s uses a 32-block format of
/// at least their precision instead (Q4_0 for Q2_K and Q4_K, Q8_0 for Q6_K: llama.cpp's own
/// fallback); everything else is `kind`.
pub fn effective(kind: QKind, k: usize) -> QKind {
    if !kind.is_k() || eligible_for(kind, k) || !eligible(k) {
        kind
    } else if kind == QKind::Q6K {
        QKind::Q8_0
    } else {
        QKind::Q4_0
    }
}

/// Device words a `k x n` weight occupies, or `None` if `k` is not a whole number of blocks or
/// the size overflows.
pub fn packed_words(kind: QKind, k: usize, n: usize) -> Option<usize> {
    if !eligible_for(kind, k) {
        return None;
    }
    (k / kind.elems()).checked_mul(n)?.checked_mul(kind.words())
}

/// A quantised weight resident on the device: `n` output columns of `k` inputs each.
pub struct QWeight {
    pub(crate) buf: GpuBuf,
    pub(crate) kind: QKind,
    pub(crate) k: usize,
    pub(crate) n: usize,
}
