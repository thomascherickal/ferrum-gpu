use super::*;

#[test]
fn finetune_keeps_the_tokenizer_and_takes_the_optimizer_flags() {
    let (m, data) = model("ft", &TOKS, false);
    std::fs::write(&data, "abab cdcd ".repeat(20)).unwrap();
    let out = m.with_file_name("out.gguf");
    let (p, d, o) = (m.display(), data.display(), out.display());
    let base = format!("finetune-gguf --model {p} --data {d} --out {o} --device cpu --batch 2");
    let log = ok(&format!(
        "{base} --epochs 1 --seq 4 --warmup 1 --clip 0.5 --weight_decay 0 --lr 0.01 --sample"
    ));
    assert!(log.contains("wrote") && log.contains("sample: "), "{log}");
    // the output still has the file's vocabulary: the imported-model path reads and runs it
    let g = ferrum_gguf::Gguf::parse(std::fs::read(&out).unwrap()).unwrap();
    assert!(g.get("tokenizer.ggml.tokens").is_some());
    let v = ok(&format!(
        "run-gguf --model {o} --prompt ab --max-new 2 --device cpu"
    ));
    assert!(v.contains("model: vocab 12"), "{v}");
    // export-gguf keeps it too
    let x = m.with_file_name("x.gguf");
    ok(&format!(
        "export-gguf --model {o} --out {} --quant int8",
        x.display()
    ));
    let gx = ferrum_gguf::Gguf::parse(std::fs::read(&x).unwrap()).unwrap();
    assert!(gx.get("tokenizer.ggml.tokens").is_some());
    // a tiny time limit stops the run after its first step
    let quick = ok(&format!("{base} --steps 50 --max-seconds 0.000001"));
    assert!(quick.contains("steps: 1 "), "{quick}");
    // flags only the gpt2 trainer has are refused by name
    for f in ["--qat", "--dropout 0.1", "--resume x.gguf"] {
        let e = err(&format!("{base} {f}"));
        assert!(e.contains("needs a gpt2 model"), "{f}: {e}");
    }
    assert!(err(&format!("{base} --clip -1")).contains("clip"));
    assert!(err(&format!("{base} --warmup x")).contains("--warmup"));
    let unwritable = format!(
        "finetune-gguf --model {p} --data {d} --out /nonexistent/o.gguf --device cpu --steps 1"
    );
    assert!(err(&unwritable).contains("/nonexistent/o.gguf"));
    assert!(err(&format!("{base} --weight_decay 1")).contains("weight_decay"));
    assert!(err(&format!("{base} --max-seconds -1")).contains("max-seconds"));
}

#[test]
fn a_tokenizer_file_needs_utf8_text() {
    let (m, data) = model("ft_bad", &TOKS, false);
    std::fs::write(&data, [0xffu8, 0xfe, 0x00]).unwrap();
    let (p, d) = (m.display(), data.display());
    let o = m.with_file_name("o.gguf");
    let e = err(&format!(
        "finetune-gguf --model {p} --data {d} --out {} --device cpu",
        o.display()
    ));
    assert!(e.contains("not UTF-8"), "{e}");
}
