# Plan: ferrum-gpu with every feature ferrum-cpu has

Goal: whatever a user can do with ferrum-cpu, they can do with ferrum-gpu on a GPU. The comparison below comes from a read-only survey of the two projects on 2026-12-07; every cell marked unverified is checked in Phase 0 before any code is written. ferrum-cpu is reference material only and is never referenced from code.

```mermaid
flowchart LR
    p0["Phase 0: verify the unknowns"]:::check --> p1["Phase 1: real hardware"]:::hw
    p1 --> p2["Phase 2: memory honesty"]:::mem
    p2 --> p3["Phase 3: Llama and Qwen parity"]:::model
    p3 --> p4["Phase 4: serving and eval"]:::serve
    p4 --> p5["Phase 5: small-VRAM training"]:::train
    classDef check fill:#fde68a,stroke:#92400e,color:#1c1917
    classDef hw fill:#bfdbfe,stroke:#1e3a8a,color:#1c1917
    classDef mem fill:#bbf7d0,stroke:#166534,color:#1c1917
    classDef model fill:#fbcfe8,stroke:#9d174d,color:#1c1917
    classDef serve fill:#ddd6fe,stroke:#5b21b6,color:#1c1917
    classDef train fill:#fed7aa,stroke:#9a3412,color:#1c1917
```

## Where the two projects stand

Parity already exists for the command-line subcommands, GPT-2 training and inference, Llama and Qwen2 inference, checkpoints and resume, token files for corpora larger than memory, GGUF import and export, the Ollama and LM Studio exports, the serving routes, the Studio tabs, data preparation and the DVC pipeline. The GPU project goes further in some places: more quantisation formats, a lab command, a stricter gate and in-browser WebGPU.

```mermaid
flowchart TB
    cpu["ferrum-cpu features"]:::root
    cpu --> have["Already on the GPU"]:::yes
    cpu --> part["Partial"]:::part
    cpu --> none["Missing"]:::no
    have --> h1["CLI, GPT-2, GGUF, Studio, serving routes"]:::yes
    part --> p1["Llama training: byte-level only, no tied head, no QAT"]:::part
    part --> p2["Server scoring and decode run on the CPU"]:::part
    part --> p3["K-quants are dequantised on load"]:::part
    none --> n1["Real-hardware runs: Windows, macOS, AMD"]:::no
    none --> n2["Free-VRAM discovery"]:::no
    none --> n3["Imported Llama and Qwen served with chat"]:::no
    classDef root fill:#e5e7eb,stroke:#374151,color:#1c1917
    classDef yes fill:#bbf7d0,stroke:#166534,color:#1c1917
    classDef part fill:#fde68a,stroke:#92400e,color:#1c1917
    classDef no fill:#fecaca,stroke:#991b1b,color:#1c1917
```

## Phase 0: verify the unknowns

The survey could not confirm these, so each gets a one-line answer in this file before anything is built: `.flck` resume, the verbose and debug trace, the interrupt-then-checkpoint exit, `/v1/completions`, k-quant export, rope scaling, bits per byte in `eval`, and whether LightEval already works against the GPU server's routes.

## Phase 1: real hardware

Run the lab kit on Windows (DX12), macOS (Metal), AMD and Apple Silicon, record the results in `docs/devices.md`, and find which two of ten parity checks fail on the Apple paravirtual GPU. This needs real machines, so it is the one phase the agents cannot finish alone.

## Phase 2: memory honesty

Free-VRAM discovery per backend (Vulkan memory budget, DXGI, Metal working set) feeds the preflight, replacing the blind `--gpu-mem-mb` default. Then direct GPU kernels for the k-quants and fp4/fp8, so those weights stay packed on the device instead of being dequantised on load. Larger models on 2 GB cards depend on both.

```mermaid
flowchart LR
    vram["VRAM discovery"]:::mem --> budget["Honest preflight budget"]:::mem
    kq["Direct k-quant kernels"]:::mem --> small["Smaller resident weights"]:::mem
    budget --> big["1B-class models on small cards"]:::model
    small --> big
    classDef mem fill:#bbf7d0,stroke:#166534,color:#1c1917
    classDef model fill:#fbcfe8,stroke:#9d174d,color:#1c1917
```

## Phase 3: Llama and Qwen parity

Give the Llama trainer a BPE tokenizer path, a tied head, dropout and Q8_0 QAT, matching what GPT-2 already has. New backward kernels cover the tied head, and a snap pass covers the Llama linear layers.

## Phase 4: serving and evaluation

Wire GPU scoring into `/v1/loglikelihood` and GPU decode into `auto` once the larger-model measurements say it wins. Serve imported Llama and Qwen files with chat templates. Check LightEval against the server, and add bits per byte to `eval` and to the Studio Evaluate tab.

## Phase 5: small-VRAM training

Gradient accumulation first, because an accumulate shader already exists and most of the work is orchestration. Then LoRA: adapter matmul kernels for forward and backward, a frozen base, adapter checkpoints and a merge on export. LoRA is not in ferrum-cpu either, so it is a GPU-first feature rather than a parity item.

## What is out of scope

Qwen3, yarn and longrope scaling, a BPE-SPM tokenizer and IQ quants are planned in ferrum-cpu and not built there, so they stay in the backlog until the CPU side has them. Concurrent serving is single-request on both.

## How each phase is done

Every item follows the project rules: tests first, no GPU needed for the suite, files of at most 100 lines, the gate passing on the exact staged content, then a push and a CI check on Windows and macOS.
