//! The llama-style training path's inputs: the starting model (with the file's own tokenizer when it
//! has one), the corpus as token ids, and the run's spec from the command-line flags.

use super::*;
use ferrum_gguf::Value;
use ferrum_model::gguf_tok::GgufTokenizer;

/// A starting model and what its output file keeps from the input file.
pub(crate) struct Source {
    /// The weights.
    pub model: Llama,
    /// The file's tokenizer (`None`: byte-level).
    pub tok: Option<GgufTokenizer>,
    /// Metadata copied into the output (the `tokenizer.*` keys).
    pub meta: Vec<(String, Value)>,
}

impl Source {
    /// The defaults for flags left out: ferrum-cpu's for an imported model.
    pub fn defaults(&self) -> Defaults {
        if self.tok.is_some() {
            Defaults::IMPORTED
        } else {
            Defaults::BYTES
        }
    }
}

impl Source {
    /// Read a model file; an imported model keeps its tokenizer.
    pub fn open(path: &str) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let g = Gguf::parse(bytes).map_err(|e| format!("{path}: {e}"))?;
        let model = from_gguf(&g).map_err(|e| format!("{path}: {e}"))?;
        let meta = tokenizer_meta(&g);
        let tok = if meta.is_empty() {
            None
        } else {
            Some(GgufTokenizer::from_gguf(&g).map_err(|e| format!("{path}: {e}"))?)
        };
        Ok(Self { model, tok, meta })
    }

    /// The corpus as token ids: the file's tokenizer, or one id per byte.
    pub fn encode(&self, data: Vec<u8>) -> Result<Vec<usize>, String> {
        match &self.tok {
            None => Ok(data.into_iter().map(usize::from).collect()),
            Some(t) => {
                let text = String::from_utf8(data).map_err(|_| "--data: not UTF-8 text")?;
                Ok(t.encode(&text))
            }
        }
    }

    /// Token ids back to text.
    pub fn decode(&self, ids: &[usize]) -> Result<String, String> {
        self.tok
            .as_ref()
            .map_or_else(|| decode(ids), |t| Ok(t.decode(ids)))
    }
}

/// The `tokenizer.*` metadata of a file (empty for a byte-level model).
pub(crate) fn tokenizer_meta(g: &Gguf) -> Vec<(String, Value)> {
    g.kv.iter()
        .filter(|(k, _)| k.starts_with("tokenizer."))
        .cloned()
        .collect()
}
