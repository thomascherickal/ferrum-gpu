use super::*;
use crate::commands::flags::{val, Args};
use crate::commands::{spec_from, Defaults, Source};

fn spec(args: &[&str], d: Defaults) -> crate::engine::TrainSpec {
    let flags = [val("--steps"), val("--lr"), val("--seq")];
    let a = Args::parse(
        &flags,
        &args.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
    )
    .unwrap();
    let m = Llama::random(preset("tiny").unwrap(), 1, false, false);
    spec_from(&a, &m, vec![1; 1001], d).unwrap()
}

#[test]
fn an_imported_model_fine_tunes_with_ferrum_cpu_defaults() {
    // ferrum-cpu finetune-gguf: lr 1e-4, batch 8, seq 64, 3 epochs, warmup 0, no decay, seed 1337
    let s = spec(&[], Defaults::IMPORTED);
    assert_eq!((s.lr, s.batch, s.context, s.seed), (1e-4, 8, 64, 1337));
    assert_eq!(
        (s.tuning.warmup, s.tuning.weight_decay, s.tuning.clip),
        (Some(0), 0.0, 1.0)
    );
    assert_eq!(s.steps, (3usize * (1000 / 64)).div_ceil(8));
    // a flag given wins; --steps replaces the default epochs
    let s = spec(
        &["--lr", "0.01", "--seq", "16", "--steps", "7"],
        Defaults::IMPORTED,
    );
    assert_eq!((s.lr, s.context, s.steps), (0.01, 16, 7));
    // a byte-level model keeps the GUI's recipe
    let s = spec(&[], Defaults::BYTES);
    assert_eq!((s.lr, s.batch, s.context, s.steps), (3e-3, 4, 32, 100));
    assert_eq!((s.tuning.warmup, s.tuning.weight_decay), (None, 0.01));
    // which set a file gets follows whether it has a tokenizer
    let (m, _) = model("defaults", &TOKS, false);
    assert_eq!(
        Source::open(m.to_str().unwrap()).unwrap().defaults(),
        Defaults::IMPORTED
    );
}
