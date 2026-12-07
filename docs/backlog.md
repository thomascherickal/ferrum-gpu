# Backlog

Hand-kept follow-ups. Every `- [ ]` line is copied into `next-steps.md` (generated); tick or delete a line here when it is done.

- [ ] Hardware rows that need a real machine: Apple Silicon, AMD, Windows (`docs/devices.md`).
- [ ] Make the metrics-CSV write-failure test portable: it uses `/dev/full` and runs on Linux only (`ferrum_gpu_core/src/commands/gpt2/tests/a_metrics_file_that_cannot_be_written_is_refused.rs`).
- [ ] Give coverage a build directory named for the rustc version, so a compiler upgrade never reuses stale instrumented objects (today the layout hash only forces a clean).
- [ ] Studio journey on the Apple paravirtual GPU: find which 2 of 10 parity checks fail there (the journey now treats a virtual adapter's verdict as data).
- [ ] Work through `docs/plans/gpu-parity-plan.md` phase by phase (Phase 0 is done; Phase 1 needs real Windows, macOS and AMD machines, so Phase 2 can start first): ferrum-gpu with every ferrum-cpu feature, on GPUs.
- [ ] Catch Ctrl-C in `train` and `finetune-gguf`: save a checkpoint and exit 130 (portable `ctrlc` crate), as ferrum-cpu does (parity plan, Phase 5).
- [ ] Write Q5_K, Q4_1 and Q8_1 files from `export-gguf --quant`, as ferrum-cpu does (parity plan, Phase 2).
