# Parity ledger: ferrum-gpu versus ferrum-cpu

Written for M0 of [matcher-plan.md](../matcher-plan.md). Audited against **ferrum-cpu commit `56a9d3ada59df2a7f3f4e128d04a96b59211581c`** (read-only, 2026-11-11); **re-audited against `04fc1a9` on 2026-11-30** (its only changes since are a GUI light-mode toggle, which ferrum-gpu already has, and an AGENTS.md template), with every command's flag table checked by running the binary. ferrum-cpu is a reference for behaviour only; nothing here links to it (see the independence rule in matcher-plan.md section 0).

**How deep the audit went.** Read in source: the flag tables (`slm_cli/src/args.rs`), presets (`slm_cli/src/preset.rs`), GGUF quantization constants and dequantizers (`ferrum_core/src/gguf/{format,dequant}.rs`), the accepted architectures (`gguf/llama.rs`), the server routes, limits and flags (`slm_server/src/{http,limits,cli}.rs`). Read only as documentation (README, STATUS, `--help` text): behaviour of `prepare`, `tokenize`, checkpoints, the chat template, export commands, LightEval. Those rows say "doc" and are re-read in their own phase before work starts.

Status words: **have** (works here), **partial**, **gap**, **different** (deliberately not the same, reason given).

## Findings that change the plan

```mermaid
flowchart LR
    a["Findings that change the"]:::root
    a --> n0["Presets differ."]:::c0
    a --> n1["Closed in M4, 2026-11-11."]:::c1
    a --> n2["Presets differ. See the"]:::c2
    a --> n3["Quantization is a bigger"]:::c3
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fef3c7,stroke:#d97706,color:#111
    classDef c2 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c3 fill:#ede9fe,stroke:#7c3aed,color:#111
```



1. **(Closed in M4, 2026-11-11.) `train` made a different architecture.** ferrum-cpu `train` writes a `gpt2` GGUF (learned positions, LayerNorm, GELU, byte-level BPE) that also runs in llama.cpp. `ferrum-gpu train` builds a Llama-style model (RMSNorm, RoPE, GQA, SwiGLU; heads shown as `4/2`) and writes a `llama` GGUF. The engine has a GPT-2 trainer (`ferrum_wgpu::training::gpt2`) but the CLI does not expose it. Parity needs `train --arch gpt2|llama` (M4), with `gpt2` the default to match ferrum-cpu.
2. **Presets differ.** See the table below. They are different models under the same names.
3. **Quantization is a bigger gap than listed.** ferrum-cpu reads 11 block formats; we read 3 plus F32/F16.
4. **(Closed in M7.) The server has one more route** than the plan said (`/v1/loglikelihood_rolling`) and a fixed in-flight cap of 32.

## Presets

```mermaid
flowchart LR
    a["Presets"]:::root
    a --> n0["overview"]:::c0
    a --> n1["details"]:::c1
    a --> n2["usage"]:::c2
    a --> n3["notes"]:::c3
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fef3c7,stroke:#d97706,color:#111
    classDef c2 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c3 fill:#ede9fe,stroke:#7c3aed,color:#111
```

```mermaid
flowchart LR
    a["Presets"]:::root
    a --> n0["Presets overview"]:::c0
    a --> n1["Presets details"]:::c1
    a --> n2["Presets usage"]:::c2
    a --> n3["Presets notes"]:::c3
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fef3c7,stroke:#d97706,color:#111
    classDef c2 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c3 fill:#ede9fe,stroke:#7c3aed,color:#111
```



| name | ferrum-cpu (gpt2, BPE) | ferrum-gpu (llama-style, byte) |
|---|---|---|
| tiny | context 64, embed 64, heads 4, blocks 2, hidden 256, vocab 512, lr 1e-2 | context 64, dim 32, heads 4/2, layers 2, hidden 64, vocab 256 |
| small | context 128, embed 128, heads 4, blocks 4, hidden 512, vocab 2048, lr 3e-3 | context 128, dim 64, heads 4/2, layers 3, hidden 176, vocab 256 |
| medium | context 256, embed 256, heads 8, blocks 6, hidden 1024, vocab 4096, lr 1e-3 | context 128, dim 128, heads 8/2, layers 4, hidden 352, vocab 256 |

Decision: when `--arch gpt2` is selected the ferrum-cpu preset sizes are used (M4); the current llama-style presets stay under `--arch llama`. Preset `lr` values are applied as defaults only if the user gives none.

## Commands and flags

How `finetune-gguf` handles each kind of model file (2026-11-30):

```mermaid
flowchart LR
    f["finetune-gguf --model F"]:::root --> g{"gpt2 file?"}:::q
    g -- yes --> t2["gpt2 trainer: all flags, QAT on"]:::c0
    g -- no --> tk{"has a tokenizer?"}:::q
    tk -- yes --> imp["encode with its tokenizer, ferrum-cpu defaults, keep tokenizer.* in the output"]:::c1
    tk -- no --> byt["byte ids, GUI recipe"]:::c2
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef q fill:#fef3c7,stroke:#d97706,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c2 fill:#ede9fe,stroke:#7c3aed,color:#111
```

```mermaid
flowchart LR
    a["Commands and flags"]:::root
    a --> n0["have M4"]:::c0
    a --> n1["have CPU and GPU engines"]:::c1
    a --> n2["have M2"]:::c2
    a --> n3["have 2026-11-12"]:::c3
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fef3c7,stroke:#d97706,color:#111
    classDef c2 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c3 fill:#ede9fe,stroke:#7c3aed,color:#111
```

```mermaid
flowchart LR
    a["Commands and flags"]:::root
    a --> n0["have M5"]:::c0
    a --> n1["have M3"]:::c1
    a --> n2["have M6"]:::c2
    a --> n3["Commands and flags overview"]:::c3
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fef3c7,stroke:#d97706,color:#111
    classDef c2 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c3 fill:#ede9fe,stroke:#7c3aed,color:#111
```



ferrum-cpu flags are from its flag tables. "Phase" is where the gap closes.

| Feature | ferrum-cpu | ferrum-gpu | Status | Phase |
|---|---|---|---|---|
| `train`: size flags `--context --embed --heads --blocks --hidden --vocab` | yes | **have (M4)**, same defaults and presets for `--arch gpt2` | have | |
| `train`: `--epochs`, `--tokens` budget, `--stride` | yes | **have (M4)**, plus our `--steps` | have | |
| `train`: `--lr --batch --seed --threads` | yes | yes | have | |
| `train`: `--weight_decay --cosine --warmup --clip --no-qat` | yes | **have (M4)** | have | |
| `train`: `--tie` | yes | **have (CPU and GPU engines)**: one shared matrix (`head = tokᵀ`), the head's gradient folded into the embedding's before AdamW, the head re-derived after every update; QAT snaps the embedding and derives the head from it; the file stores the embedding once. The GPU engine does it with one transpose kernel (`opt/transpose`); its loss curve and weights follow the CPU's within 1e-4 with and without QAT and with micro-batching (checked on llvmpipe in the tests, on the NVIDIA and Intel adapters in the gate) | have | |
| `train`: `--dropout` | yes | **have (CPU and GPU engines)**: FFN-hidden dropout after GELU, inverted scaling, rate clamped to 0.95, as ferrum-cpu. The mask is a counter hash of (seed, layer, unit) on 32-bit words, so a seeded run is reproducible, a resumed run continues its masks, and the GPU kernel (`fwd/dropout`) drops exactly the units the CPU drops (tested bit for bit); micro-batches number their units from the start of the batch. The gradient is checked against finite differences, and GPU runs follow CPU runs within 1e-4 (plain, QAT, tied, 0.9, micro-batched). Composes with `--tie`. The masks are not ferrum-cpu's (different RNG), so loss curves agree in behaviour, not digit for digit | have | |
| `train`: `--quant int8\|int4\|f32` | yes | **have (M4)**: both spellings accepted | have | |
| `train`: `--tokenizer` (BPE file, trained and saved if missing) | yes | **have (M4)**: trained and saved if missing, loaded if present; a token file must be made with the same tokenizer (SHA-256 checked) | have | |
| `train`: `--checkpoint --checkpoint-every --resume` | yes | **have (M4)**; our checkpoint is a different GGUF kind, not interchangeable with ferrum-cpu's `.fckp` | different | |
| `train`: `--val --patience` | yes | **have (M4)** (validation after each epoch, best epoch kept) | have | |
| `train`: `--max-seconds`, stop file `<model>.stop` | yes | **have (M4)** (the stop file is `<out>.stop` with the extension replaced) | have | |
| `train`: `--metrics-csv`, `--verbose`, `--sample` | yes | **have (M4)**; `-v` short form not accepted; `--debug` and `--force` accepted and ignored | have | |
| `train`: `--preset` | yes | **have (M4)**: ferrum-cpu's sizes for `--arch gpt2`; the old sizes stay under `--arch llama` | have | |
| `train` on a token file (`tokens.gguf`, streamed) | yes (doc) | **have (M2)**: windows read from disk; the tokenizer file's SHA-256 is checked | have | |
| `run` (train then generate in one command) | yes | **have (2026-11-12)**: `run --data F --model M.gguf --prompt TEXT [train and generate flags]`, flag-style; trains M.gguf if it does not exist, loads it if it does | have | |
| `generate`: `--chars --temp --gen-seed --top-k --top-p --repetition-penalty` | yes | **have (M4)** for GPT-2 files (ferrum-cpu's spellings are aliases of ours) | have | |
| `generate`: `--stream`, `--stop` (repeatable), `--max-tokens` | yes | **have (M4)** for GPT-2 files | have | |
| `run-gguf`: `--quant --max --temp --gen-seed --top-k --top-p --rep` | yes | **have (M5)**: same sampling flags as `generate`, for GPT-2 files and for imported Llama/Qwen files with their own tokenizer | have | |
| `run-gguf`: `--stop`, `--ids`, `--raw`, chat template, `--force`, `--resume` | yes | **have (M5)**: `--stop`, `--ids`, `--raw` and the chat template (ChatML, Llama-3, `[INST]`, Zephyr) for imported files; the reply ends at the end-of-turn token. `--resume` (overlaying a checkpoint on an imported model) is deliberately different: ferrum-cpu fine-tunes into a separate `.flck` checkpoint that run-gguf overlays, while `finetune-gguf` here writes a complete GGUF, so there is nothing to overlay; `--force` is accepted and does nothing | partial | |
| `finetune-gguf` on a GPT-2 file (ours; ferrum-cpu's is for Llama/Qwen) | no | **have (M4)**, keeps the file's tokenizer | different | |
| `finetune-gguf` options (`--epochs --lr --batch --seq --weight_decay --dropout --clip --warmup --qat --seed --threads --resume --sample --max-seconds`) | yes | **have (2026-11-30)** for imported Llama/Qwen files: the corpus is encoded with the file's own tokenizer and the output keeps the `tokenizer.*` metadata (before this, the llama path trained on raw bytes and wrote a byte-level file); `--epochs --seq --warmup --clip --weight_decay --max-seconds --sample` work on both families (`--seq` is `--context`; a gpt2 file refuses `--seq` and names `--context`). Flags left out take ferrum-cpu's `finetune-gguf` defaults for an imported file (lr 1e-4, batch 8, window 64 capped at the context, 3 epochs, warmup 0, weight decay 0, clip 1.0, seed 1337), so the same command nudges the model as gently on both engines; a byte-level llama file keeps the old recipe (lr 3e-3, batch 4, window 32, 100 steps, decay 0.01). `--dropout`, `--qat` and `--resume` are gpt2-only and a Llama/Qwen file refuses them by name. Checked on the CPU backend in the tests and on the NVIDIA MX330 by hand (12-token fixture, loss 2.7351 to 0.4290 in 49 steps). ferrum-cpu writes an `.flck` checkpoint, we write a complete GGUF | partial (dropout, QAT, resume on Llama/Qwen) | |
| `export-gguf` (`--quant`) | yes | **have (M3)**: f32/int8/int4 out; an imported Llama/Qwen file keeps its tokenizer (fixed 2026-11-30; it was written byte-level); also f16, fp4 (MXFP4) and q2 (Q2_K), which ferrum-cpu does not offer or read | have | |
| `export-ollama` (`--bin`, `--modelfile-only`), `export-lmstudio` (`--repo`, `--bin`) | yes | **have (M6)**, flag-style (`--model`, `--name`); same Modelfile and `lms` commands. **Ollama 0.40.2: tested against a real `ollama serve`** (private HOME and model directory, CPU only): the model registers, Ollama describes it as family `gpt2`, and its raw greedy text equals ours. **LM Studio: fake `lms` in the default suite, plus an opt-in real `lms import` (2026-11-14) that registered the model and ran it in llama.cpp with our text.** Ollama and llama.cpp also verified on the GPU (CUDA, Vulkan). See docs/interop.md | have | |
| `eval` (`--json`) | yes | **have (M4)**, plus `--ctx` | have | |
| `eval-gguf` (`--ctx --quant --resume --force --json`) | yes | **have (M5)**: `eval-gguf` is an alias of `eval`, which takes `--ctx --quant --json` and scores GPT-2 and imported files with their own tokenizers. `--resume` is deliberately different for the same reason as in `run-gguf` (our fine-tuned model is a complete GGUF) | have | |
| `prepare` (`--input --out --doc-sep --lossy --nfkc --lowercase --strip-gutenberg --min-chars --max-chars --dedup --val-frac --test-frac --seed`) | yes | splits and hashes equal ferrum-cpu on `fixtures/prepare/`; manifest differs only in paths, args and version | done | M2 |
| `tokenize` (`--tokenizer --out --doc-sep`) | yes (doc) | **have (M2)**: `--data FILE\|DIR`; output is byte-identical to ferrum-cpu's on the fixture | have | |
| `info` | prints model info | `info [--model F.gguf]` prints the device and adapters, plus the model's shape when a file is given | have | |
| Unknown flags are errors | yes | yes | have | |

## Formats

```mermaid
flowchart LR
    a["Formats"]:::root
    a --> n0["have M3, 2026-11-11"]:::c0
    a --> n1["have M3"]:::c1
    a --> n2["have M1, 2026-11-11"]:::c2
    a --> n3["Formats overview"]:::c3
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fef3c7,stroke:#d97706,color:#111
    classDef c2 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c3 fill:#ede9fe,stroke:#7c3aed,color:#111
```

```mermaid
flowchart LR
    a["Formats"]:::root
    a --> n0["Formats details"]:::c0
    a --> n1["Formats usage"]:::c1
    a --> n2["Formats notes"]:::c2
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fef3c7,stroke:#d97706,color:#111
    classDef c2 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c3 fill:#ede9fe,stroke:#7c3aed,color:#111
```



| Item | ferrum-cpu | ferrum-gpu | Status | Phase |
|---|---|---|---|---|
| Architectures read | `llama`, `qwen2` (imported), `gpt2` (own) | `gpt2`, `llama`, `qwen2` | have | |
| F32, F16 | yes | yes | have | |
| Q8_0, Q4_0 | yes | yes | have | |
| Q4_1, Q5_0, Q5_1, Q8_1 | yes | **have (M3, 2026-11-11)**: read, dequantized to f32 on load | have | |
| Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | yes | **have (M3)**: read, dequantized to f32 on load; no GPU kernel reads them in place and nothing is written in these formats | partial | |
| BPE tokenizer (`ferrum_tok`: trainer, encoder, GPT-2 pre-tokenizer, specials), GGUF tokenizer file and model metadata (`ferrum_model::tokenizer_gguf`) | yes | **have (M1, 2026-11-11)**: reads and writes ferrum-cpu's tokenizer file and model metadata; encodes the fixture corpus to the same 942 ids; our GPT-2 reader loads a real ferrum-cpu model file | have | |
| Character-level model (`--vocab 0`) | distinct-character vocabulary, ferrum-cpu-only file | one token per byte (256 ids), ordinary tokenizer file and `gpt2` GGUF | differs (by design) | M4 |
| Refusals | refuses biases on any projection except q/k/v, and any RoPE scaling type other than `linear` or `none` (with factor 1.0) | refuses yarn, longrope, attention factor other than 1, and biases outside attention q/k/v | have (same intent; ours is at least as strict; exact messages not compared) | |

## Server

```mermaid
flowchart LR
    a["Server"]:::root
    a --> n0["have M7"]:::c0
    a --> n1["Server overview"]:::c1
    a --> n2["Server details"]:::c2
    a --> n3["Server usage"]:::c3
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fef3c7,stroke:#d97706,color:#111
    classDef c2 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c3 fill:#ede9fe,stroke:#7c3aed,color:#111
```

```mermaid
flowchart LR
    a["Server"]:::root
    a --> n0["Server notes"]:::c0
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fef3c7,stroke:#d97706,color:#111
    classDef c2 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c3 fill:#ede9fe,stroke:#7c3aed,color:#111
```



| Feature | ferrum-cpu | ferrum-gpu | Status | Phase |
|---|---|---|---|---|
| `GET /health`, `GET /v1/info`, `POST /v1/generate`, `POST /v1/loglikelihood` | yes | yes | have | |
| `POST /v1/loglikelihood_rolling` | yes | **have (M7)**, with ferrum-cpu's window rule | have | |
| Flags `--model --host --port` | yes | **have (M7)** (default port 8080) | have | |
| `--max-batch --max-chars --max-body --max-tokens --repetition-penalty` | yes | **have (M7)**, same defaults (64, 65536, 8 MiB, 4096, 1.0) | have | |
| `--quant` | yes | not applicable (load as stored) | different | M7 |
| Bearer token (`--token`, `FERRUM_TOKEN`), non-loopback needs a token, `--allow-unauthenticated`, `--force` | yes | **have (M7)**; `--force` accepted and ignored | have | |
| In-flight cap (32 concurrent POSTs), stop-sequence limits | yes | **have (M7)** (503 over the cap; 16 stops of 1024 bytes) | have | |
| Imported-model routes | yes | one decoder trait; imported Llama/Qwen served | have | |
| Framework | axum + tokio | std only | different, on purpose (keeps dependencies at zero) | |

## Other

```mermaid
flowchart LR
    a["Other"]:::root
    a --> n0["validation share"]:::c0
    a --> n1["stop strings 2026-11-12"]:::c1
    a --> n2["have"]:::c2
    a --> n3["Other overview"]:::c3
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fef3c7,stroke:#d97706,color:#111
    classDef c2 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c3 fill:#ede9fe,stroke:#7c3aed,color:#111
```

```mermaid
flowchart LR
    a["Other"]:::root
    a --> n0["Other details"]:::c0
    a --> n1["Other usage"]:::c1
    a --> n2["Other notes"]:::c2
    classDef root fill:#dbeafe,stroke:#2563eb,color:#111
    classDef c0 fill:#dcfce7,stroke:#16a34a,color:#111
    classDef c1 fill:#fef3c7,stroke:#d97706,color:#111
    classDef c2 fill:#fce7f3,stroke:#db2777,color:#111
    classDef c3 fill:#ede9fe,stroke:#7c3aed,color:#111
```



| Feature | ferrum-cpu | ferrum-gpu | Status |
|---|---|---|---|
| LightEval module (Python) | yes | ferrum-cpu's adapter code was driven against our server 2026-11-12 (info, log-likelihood, rolling, generate); it needed `context_len` in `/v1/info`, now added. The full benchmark tasks (they download datasets) were not run | have (adapter), tasks not run |
| DVC pipeline (`dvc.yaml`, `params.yaml`) | yes | files exist at the repository root; DVC itself was never run | partial |
| `scripts/fetch.sh` pinned download | yes | `scripts/fetch.sh` exists (not run against the network) | partial |
| Browser | `slm_wasm` CPU in WASM | WebGPU in the tab | different (Phase 5b) |
| GUI: tabs | 12 (Datasets, Prepare, Train, Generate, Evaluate, Models, GGUF, Fine-tune, Export, Serve, System, Capable) | 15 (2026-11-30, from `web/index.html`): Datasets, Prepare, Train, Models, Fine-tune, Evaluate, Generate, Export, Serve, Capable, Device, plus the GPU lab and three Lab tabs. ferrum-cpu's GGUF tab (inspect a file, run an imported model) is split between Models (inspect) and Generate (run); its System tab is Device | have |
| GUI: Train options | architecture, epochs/token budget, stride, LR/cosine/warmup, validation share, checkpoints | steps, LR, batch, context, **validation share (2026-11-12)**; warmup and clip are fixed | partial |
| GUI: Generate options | temperature, top-k, top-p, repetition penalty, stop strings | temperature, top-k, **stop strings (2026-11-12)**; no top-p or repetition penalty (the byte engine has none) | partial |
| GUI: checkpoints | save/load a model | **have**: Download GGUF (f32, q8_0, q4_0) and Load a GGUF | have |
| GUI: BPE tokenizer | yes | no: byte-level models only, see docs/gui.md | different, on purpose |
| GUI: shell | Tauri desktop app | local web page on 127.0.0.1 | different |
| RAM guard (Linux), `--force` | yes | GPU buffer pre-flight and `--gpu-mem-mb` | different |
| Determinism | bit-identical across thread counts | bit-identical across repeat runs per adapter | different (stated in architecture.md) |
| Device choice | CPU only | `--device cpu\|gpu\|auto` | GPU-only feature |
