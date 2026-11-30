use super::*;

/// Train a llama-style model: a fresh preset, or (`finetune`) the `--model` file, which keeps its
/// own tokenizer and writes it into the output.
pub(crate) fn train(a: &Args, out: &mut dyn Write, finetune: bool) -> Result<(), String> {
    let src = if finetune {
        Source::open(a.need("--model")?)?
    } else {
        let name = a.get("--preset").unwrap_or("tiny");
        preset(name).ok_or_else(|| format!("unknown preset '{name}' (tiny, small, medium)"))?;
        let model = fresh_model(name, a.num("--seed", 1u64)?)?;
        Source {
            model,
            tok: None,
            meta: Vec::new(),
        }
    };
    let model = &src.model;
    let data = std::fs::read(a.need("--data")?).map_err(|e| format!("--data: {e}"))?;
    let spec = spec_from(a, model, src.encode(data)?, src.defaults())?;
    spec.validate(&model.cfg)?;
    let q = gpt2::quant(a, "f32")?;
    let target = a.need("--out")?;
    let app = app(a, Workload::Train)?;
    device_line(out, &app)?;
    say(out, shape(model))?;
    gate(
        out,
        &app,
        &preflight::train_plan(model, spec.batch, spec.context),
        mem_mb(a)?,
    )?;
    let progress = Arc::new(Mutex::new(Progress::default()));
    let trained = app.backend.train(model, &spec, &progress)?;
    let losses = progress
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .losses
        .clone();
    let (first, last) = (losses.first().copied(), losses.last().copied());
    if let (Some(f), Some(l)) = (first, last) {
        say(
            out,
            format!("steps: {} loss {f:.4} -> {l:.4}", losses.len()),
        )?;
    }
    atomic_write(
        std::path::Path::new(target),
        &to_gguf_with_meta(&trained, q, &src.meta),
    )
    .map_err(|e| format!("{target}: {e}"))?;
    say(out, format!("wrote {target}"))?;
    if !a.has("--sample") {
        return Ok(());
    }
    let prompt = &spec.tokens[..spec.tokens.len().min(8)];
    let opts = GenOpts {
        max_new: 32,
        temperature: 0.0,
        top_k: 0,
        seed: spec.seed,
    };
    let new = app.backend.generate(&trained, prompt, &opts)?;
    say(
        out,
        format!("sample: {}{}", src.decode(prompt)?, src.decode(&new)?),
    )
}

pub(crate) fn generate(a: &Args, out: &mut dyn Write, verbose: bool) -> Result<(), String> {
    let model = load(a.need("--model")?)?;
    let prompt = a.need("--prompt")?;
    let opts = GenOpts {
        max_new: a.num("--max-new", 64)?,
        temperature: a.num("--temperature", 0.0f32)?,
        top_k: a.num("--top-k", 0)?,
        seed: a.num("--seed", 1u64)?,
    };
    let app = app(a, Workload::Decode)?;
    if verbose {
        device_line(out, &app)?;
        say(out, shape(&model))?;
    }
    gate(
        out,
        &app,
        &preflight::decode_buffers_for(&model, &app),
        mem_mb(a)?,
    )?;
    let new = app.backend.generate(&model, &encode(prompt), &opts)?;
    say(out, format!("{prompt}{}", decode(&new)?))
}
