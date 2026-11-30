use super::*;
use ferrum_wgpu::device::open_for_test;

fn pattern(n: usize) -> Vec<u8> {
    b"the quick brown fox jumps over the lazy dog. "
        .iter()
        .cycle()
        .take(n)
        .copied()
        .collect()
}

fn spec(steps: usize) -> TrainSpec {
    TrainSpec {
        tokens: ids(&pattern(600)),
        steps,
        lr: 0.01,
        batch: 4,
        context: 24,
        seed: 3,
        tuning: Tuning::default(),
    }
}

fn shared() -> Arc<Mutex<Progress>> {
    Arc::new(Mutex::new(Progress::default()))
}

fn train_on(backend: &dyn Backend, steps: usize) -> (Llama, Vec<f32>) {
    let progress = shared();
    let w = backend
        .train(&fresh_model("tiny", 7).unwrap(), &spec(steps), &progress)
        .unwrap();
    let losses = progress.lock().unwrap().losses.clone();
    (w, losses)
}

mod a_fault_at_any_command_or_readback_fails_every_gpu_backend_method_cleanly;
mod a_fault_at_any_readback_fails_training_cleanly;
mod generate_with_stops_at_once_when_the_request_is_cancelled;
mod generation_respects_limits_and_the_sampler;
mod presets_are_valid_models_and_unknown_names_are_refused;
mod the_cpu_backend_learns_a_repeating_text_and_continues_it;
mod the_loop_reports_progress_follows_the_schedule_and_can_be_stopped;

fn ids(b: &[u8]) -> Vec<usize> {
    b.iter().map(|&x| usize::from(x)).collect()
}
mod tuning_sets_warmup_clip_decay_and_a_time_limit;
