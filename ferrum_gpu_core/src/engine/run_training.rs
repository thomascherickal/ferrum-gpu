use super::*;

/// The training loop both backends share: warmup + cosine learning rate, global-norm clip, AdamW
/// (all from `spec.tuning`), progress after every step, early stop and an optional time limit.
/// `step` runs one optimizer step.
pub fn run_training(
    spec: &TrainSpec,
    progress: &Arc<Mutex<Progress>>,
    step: &mut StepFn,
) -> Result<(), String> {
    let sched = Schedule {
        base_lr: spec.lr,
        warmup: spec.tuning.warmup_for(spec.steps),
        total: spec.steps as u64,
    };
    let mut rng = Rng::new(spec.seed);
    let start = std::time::Instant::now();
    let limit = spec.tuning.max_seconds;
    lock(progress).total = spec.steps;
    for i in 1..=spec.steps {
        let mut p = lock(progress);
        if crate::cancel::requested() {
            p.stop = true;
        }
        if p.stop {
            break;
        }
        drop(p);
        let (ids, targets) = make_batch(&spec.tokens, spec.context, spec.batch, &mut rng);
        let cfg = spec.tuning.step_config(sched.lr_at(i as u64));
        let stats = step(&ids, &targets, spec.batch, &cfg)?;
        if !stats.loss.is_finite() {
            return Err(format!(
                "the loss became {} at step {i}; lower the learning rate",
                stats.loss
            ));
        }
        let mut p = lock(progress);
        p.step = i;
        p.losses.push(stats.loss);
        if limit > 0.0 && start.elapsed().as_secs_f64() >= limit {
            p.stop = true;
        }
    }
    Ok(())
}

/// Sampling controls for a generation request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenOpts {
    /// Tokens to add after the prompt.
    pub max_new: usize,
    /// `0.0` is greedy.
    pub temperature: f32,
    /// `0` is off.
    pub top_k: usize,
    /// Seed of the sampler.
    pub seed: u64,
}
