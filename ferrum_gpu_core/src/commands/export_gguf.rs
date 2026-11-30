use super::*;

/// `export-gguf`: read a model (any supported precision) and write it again as f32, int8 or int4.
/// Either family keeps its tokenizer (a byte-level file has none to keep).
pub(super) fn export_gguf(a: &Args, out: &mut dyn Write) -> Result<(), String> {
    let (src, dst) = (a.need("--model")?, a.need("--out")?);
    let q = gpt2::quant(a, "int8")?;
    let bytes = if gpt2::is_gpt2(src) {
        let l = gpt2::load(src)?;
        ferrum_model::gpt2_gguf::to_gguf_with(&l.model, q, Some(&l.tok))
    } else {
        let s = Source::open(src)?;
        to_gguf_with_meta(&s.model, q, &s.meta)
    };
    atomic_write(std::path::Path::new(dst), &bytes).map_err(|e| format!("{dst}: {e}"))?;
    say(out, format!("wrote {dst} ({} bytes)", bytes.len()))
}
