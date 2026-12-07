//! Ctrl-C (SIGINT) handling, the only place the binary touches signals. The handler raises a
//! shared flag that `ferrum_gpu_core::cancel` already polls: `train` and `finetune-gguf` then stop
//! after the current step, exactly like `--max-seconds` or a `<model>.stop` file, and save their
//! checkpoint. A second Ctrl-C exits at once. Tests raise the flag directly; no real signals.
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Shell convention for "terminated by SIGINT" (128 + 2).
pub const EXIT_CODE: i32 = 130;
const MESSAGE: &str = "interrupted (Ctrl-C): stopped after the current step and saved the checkpoint; press Ctrl-C twice to exit at once";

/// What one Ctrl-C does: the first raises `flag`, a later one calls `exit(130)`.
fn on_signal(flag: &AtomicBool, exit: fn(i32) -> !) {
    if flag.swap(true, Ordering::SeqCst) {
        exit(EXIT_CODE);
    }
}

type Handler = Box<dyn Fn() + Send>;
type Register = Box<dyn FnOnce(Handler) -> Result<(), String>>;

/// The text of a failed registration.
fn describe(e: ctrlc::Error) -> String {
    e.to_string()
}

/// Register the handler through `set` (so a failing registration can be injected). A failure is
/// reported on `err` and is not fatal: the run simply cannot be interrupted gracefully. Not generic,
/// so there is one compiled copy and its coverage is not split between instantiations.
fn install_with(flag: &Arc<AtomicBool>, set: Register, err: &mut dyn Write) {
    let f = flag.clone();
    if let Err(e) = set(Box::new(move || on_signal(&f, std::process::exit))) {
        let _ = writeln!(err, "warning: Ctrl-C will not save a checkpoint: {e}");
    }
}

/// Install the real SIGINT handler.
pub fn install(flag: &Arc<AtomicBool>) {
    let set: Register = Box::new(|h| ctrlc::set_handler(h).map_err(describe));
    install_with(flag, set, &mut std::io::stderr());
}

/// The process exit status for a finished command; prints the interrupt message or the error.
pub fn exit_code(flag: &AtomicBool, result: Result<(), String>, err: &mut dyn Write) -> i32 {
    if flag.load(Ordering::SeqCst) {
        let _ = writeln!(err, "{MESSAGE}");
        return EXIT_CODE;
    }
    match result {
        Ok(()) => 0,
        Err(e) => {
            let _ = writeln!(err, "{e}");
            2
        }
    }
}

#[cfg(test)]
mod tests;
