use super::*;

/// Optimizer settings of a run; [`Default`] is the GUI's fixed recipe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuning {
    /// Warmup steps; `None` is a tenth of the run, clamped to 1..=20.
    pub warmup: Option<u64>,
    /// Global-norm clip cap; `0.0` disables clipping.
    pub clip: f32,
    /// AdamW decoupled weight decay.
    pub weight_decay: f32,
    /// Wall-clock limit in seconds; `0.0` is none. The run stops after the step that passes it.
    pub max_seconds: f64,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            warmup: None,
            clip: 1.0,
            weight_decay: 0.01,
            max_seconds: 0.0,
        }
    }
}

impl Tuning {
    /// The warmup for a run of `steps` steps.
    pub fn warmup_for(&self, steps: usize) -> u64 {
        self.warmup
            .unwrap_or_else(|| (steps as u64 / 10).clamp(1, 20))
    }

    /// Reject settings no run can use.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.clip.is_finite() && self.clip >= 0.0) {
            return Err("clip must be a number >= 0".into());
        }
        if !(self.weight_decay.is_finite() && (0.0..1.0).contains(&self.weight_decay)) {
            return Err("weight_decay must be in [0, 1)".into());
        }
        if !(self.max_seconds.is_finite() && self.max_seconds >= 0.0) {
            return Err("max-seconds must be a number >= 0".into());
        }
        Ok(())
    }

    /// The step settings at learning rate `lr`.
    pub fn step_config(&self, lr: f32) -> StepConfig {
        StepConfig {
            adam: Adam {
                weight_decay: self.weight_decay,
                ..Adam::new(lr)
            },
            clip: self.clip,
        }
    }
}
