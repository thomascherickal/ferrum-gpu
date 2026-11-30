use super::*;

/// Training flags the llama-style path understands as well.
const SHARED: [&str; 8] = [
    "--preset",
    "--context",
    "--epochs",
    "--warmup",
    "--clip",
    "--weight_decay",
    "--max-seconds",
    "--sample",
];

/// The first flag in `a` that only the GPT-2 path understands, if any.
pub fn only_gpt2(a: &Args) -> Option<&'static str> {
    TRAIN_FLAGS
        .iter()
        .chain(SIZE_FLAGS.iter())
        .map(|f| f.name)
        .chain(["--qat"])
        .filter(|n| !SHARED.contains(n))
        .find(|n| a.has(n))
}

/// Generation flags: ours and ferrum-cpu's spellings.
pub const GEN_FLAGS: [Flag; 9] = [
    val("--temp"),
    val("--gen-seed"),
    val("--max-tokens"),
    val("--chars"),
    val("--top-p"),
    val("--repetition-penalty"),
    many("--stop"),
    switch("--stream"),
    val("--ids"),
];
