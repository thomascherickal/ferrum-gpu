//! The values a llama-style run uses for flags it is not given, and the spec from the flags.

use super::*;
use crate::engine::Tuning;

/// Defaults of one kind of run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Defaults {
    pub lr: f32,
    pub batch: usize,
    /// Window length before it is capped at the model's context.
    pub context: usize,
    /// Passes over the corpus when neither `--steps` nor `--epochs` is given (`None`: 100 steps).
    pub epochs: Option<usize>,
    /// `None`: a tenth of the run, clamped to 1..=20.
    pub warmup: Option<u64>,
    pub weight_decay: f32,
    pub seed: u64,
}

impl Defaults {
    /// Fine-tuning an imported model (it has its own tokenizer): ferrum-cpu's `finetune-gguf`
    /// defaults (`slm_cli/src/finetune.rs`, commit 04fc1a9), so the same command nudges the model
    /// as gently on both engines.
    pub const IMPORTED: Self = Self {
        lr: 1e-4,
        batch: 8,
        context: 64,
        epochs: Some(3),
        warmup: Some(0),
        weight_decay: 0.0,
        seed: 1337,
    };

    /// A byte-level model, trained fresh or continued: the GUI's recipe.
    pub const BYTES: Self = Self {
        lr: 3e-3,
        batch: 4,
        context: 32,
        epochs: None,
        warmup: None,
        weight_decay: 0.01,
        seed: 1,
    };
}

/// The run's spec: `--epochs` (passes over the corpus) overrides `--steps`; `--seq` is
/// ferrum-cpu's spelling of `--context`. Flags left out take `d`'s values.
pub(crate) fn spec_from(
    a: &Args,
    m: &Llama,
    tokens: Vec<usize>,
    d: Defaults,
) -> Result<TrainSpec, String> {
    let batch: usize = a.num("--batch", d.batch)?;
    let ctx = d.context.min(m.cfg.ctx);
    let context: usize = a.num(if a.has("--seq") { "--seq" } else { "--context" }, ctx)?;
    let epochs = match a.get("--epochs") {
        Some(_) => Some(a.num("--epochs", 1usize)?),
        None if a.has("--steps") => None,
        None => d.epochs,
    };
    let steps = match epochs {
        Some(e) => {
            let windows = tokens.len().saturating_sub(1) / context.max(1);
            (e * windows).div_ceil(batch.max(1)).max(1)
        }
        None => a.num("--steps", 100)?,
    };
    let warmup = match a.get("--warmup") {
        Some(_) => Some(a.num("--warmup", 0u64)?),
        None => d.warmup,
    };
    Ok(TrainSpec {
        tokens,
        steps,
        lr: a.num("--lr", d.lr)?,
        batch,
        context,
        seed: a.num("--seed", d.seed)?,
        tuning: Tuning {
            warmup,
            clip: a.num("--clip", 1.0f32)?,
            weight_decay: a.num("--weight_decay", d.weight_decay)?,
            max_seconds: a.num("--max-seconds", 0.0f64)?,
        },
    })
}
