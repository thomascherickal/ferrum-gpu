//! `ferrum-gpu`: the command line. See `ferrum-gpu help`. The commands live in `ferrum_gpu_core`
//! (`commands`), where the Studio runs the same functions in-process.
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

mod interrupt;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let interrupted = Arc::new(AtomicBool::new(false));
    interrupt::install(&interrupted);
    let _scope = ferrum_gpu_core::cancel::install(interrupted.clone());
    let result = ferrum_gpu_core::commands::run(&args, &mut std::io::stdout());
    let code = interrupt::exit_code(&interrupted, result, &mut std::io::stderr());
    if code != 0 {
        std::process::exit(code);
    }
}
