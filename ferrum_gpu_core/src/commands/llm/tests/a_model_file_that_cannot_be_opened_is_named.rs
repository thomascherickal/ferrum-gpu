use super::*;

/// `Source::open` names the file for each way it can fail: unreadable, not a GGUF, no model in it,
/// a tokenizer that cannot be read.
#[test]
fn a_model_file_that_cannot_be_opened_is_named() {
    let (m, _) = model("open", &TOKS, false);
    let d = m.parent().unwrap();
    let out = d.join("o.gguf");
    let export = |p: &std::path::Path| {
        err(&format!(
            "export-gguf --model {} --out {}",
            p.display(),
            out.display()
        ))
    };
    let missing = d.join("missing.gguf");
    assert!(export(&missing).contains("missing.gguf"));
    let junk = d.join("junk.gguf");
    std::fs::write(&junk, b"not a gguf file at all").unwrap();
    assert!(export(&junk).contains("junk.gguf"));
    let empty = d.join("empty.gguf");
    std::fs::write(&empty, ferrum_gguf::GgufBuilder::new().into_bytes()).unwrap();
    assert!(export(&empty).contains("empty.gguf"));
    // a tokenizer table without its tokens
    let mut cfg = preset("tiny").unwrap();
    cfg.vocab = 12;
    let l = Llama::random(cfg, 3, false, false);
    let meta = vec![(
        "tokenizer.ggml.model".to_string(),
        Value::Str("gpt2".into()),
    )];
    let bad = d.join("badtok.gguf");
    std::fs::write(&bad, to_gguf_with_meta(&l, Quant::F32, &meta)).unwrap();
    assert!(export(&bad).contains("badtok.gguf"));
}
