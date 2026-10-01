# Aero Realtime Development Guide

## Project Structure

Aero Realtime extends the LMMs ecosystem instead of building a separate
training and evaluation stack.

Training follows LMMs-Engine conventions:

```text
src/aero_realtime/
├── train.py
├── integration.py
├── dataset/
├── models/
└── trainer/
```

- `train.py` delegates to the LMMs-Engine Hydra CLI.
- `integration.py` registers Aero models, datasets, processors, and trainers
  with LMMs-Engine.
- training implementations remain compatible with LMMs-Engine configuration,
  runner, trainer, and distributed interfaces.

Evaluation follows LMMs-Eval conventions and stays under one directory:

```text
src/aero_realtime/eval/
├── __main__.py   # Hydra entry: init dist -> tasks -> results
├── config.py     # resolved config + credential redaction
├── dist.py       # dist info, device binding, barrier
├── runtime.py    # evaluate -> process -> aggregate -> persist
├── task.py       # Task base (LMMs-Eval ConfigurableTask subclass)
├── models/
│   ├── aero_stream_vllm.py   # offline stream inference over one vLLM LLM
│   └── codec_utils.py        # codec video/audio preprocessing
└── tasks/
    └── <benchmark>/
        ├── __init__.py
        ├── <task>.yaml
        └── sandbox.py
```

Hydra run configuration lives under `src/aero_realtime/configs/`. Benchmark
task YAML remains beside its task module under `eval/tasks/<benchmark>/`.

## Design

Training reuses LMMs-Engine for configuration, registration, data processing,
training loops, distributed execution, and trainer integration. Aero-specific
code should implement or register an LMMs-Engine interface rather than create a
parallel training framework.

Evaluation reuses LMMs-Eval for task discovery, configurable tasks, Hugging
Face dataset loading, prompts, media/cache behavior, `process_results`, metrics,
aggregation, and submission formatting.

The evaluation interaction model is a stream runner:

```text
entry -> init dist group -> task.evaluate -> process -> aggregate
```

`Task` owns one benchmark's evaluate/process/aggregate logic. It reuses the
LMMs-Eval `ConfigurableTask` for dataset loading, YAML configuration,
`process_results`, and metric aggregation. `items()` yields work units, `build()`
turns one unit into the `StreamSample`s the model runs, and `process()` maps the
outputs back to metric records.

Inference uses one in-process vLLM `LLM` per data-parallel rank
(`AeroStreamModel`). It follows the Aero Realtime Stream offline layout: one
window per second, `[video][audio x25][text][decision (+ content)]`, where the
windows before a sample's first question are prefill-only and generation starts
at the question second. A model owns its sampling parameters; tasks only
describe media and a per-second text schedule. Tasks and runtime code must not
depend on concrete vLLM engine objects beyond this model interface.

## Development Guidelines

Before implementing training or evaluation behavior, inspect LMMs-Engine,
LMMs-Eval, and the official benchmark implementation.

1. **Reuse the upstream API when it fits.**

   Reuse LMMs-Engine configuration, registries, runners, trainers, datasets,
   processors, and distributed utilities. Reuse LMMs-Eval task classes, YAML
   fields, dataset loading, prompt helpers, download/extraction/cache logic,
   `process_results`, metrics, and aggregation.

2. **Extend the upstream interface when required.**

   Implement or subclass the narrowest existing interface. Keep Aero-specific
   training code in its model, dataset, trainer, or integration module. Keep
   benchmark-specific evaluation code inside `eval/tasks/<benchmark>/`. Do not
   create a parallel global abstraction when a local extension is sufficient.

3. **Preserve upstream data and scoring semantics.**

   Eval tasks follow LMMs-Eval download, extraction, cache, media-path, prompt,
   scoring, and aggregation behavior. Do not duplicate an existing upstream
   implementation. If upstream lacks required behavior, add the smallest
   benchmark-local extension using the same Hugging Face cache layout and
   idempotency rules. Do not modify cached snapshot/blob files, delete source
   archives, or download replacement data without direction.

4. **Keep configuration boundaries clear.**

   Training continues to use LMMs-Engine Hydra configuration. Evaluation uses
   `python -m aero_realtime.eval` and the packaged Hydra `eval_config`.
   Benchmark YAML defines dataset, prompt, media semantics, generation defaults,
   and metrics. Hydra config selects tasks, model/engine settings, and output.
   Log the resolved runtime config with credentials redacted.

5. **Keep inference and task logic separate.**

   `AeroStreamModel` implements model execution; `Task` implementations manage
   benchmark interaction. Sampling options belong to the model; tasks only
   describe media and a per-second text schedule. vLLM engine settings belong to
   backend configuration (`eval_config.backend`), including the codec schedule.

6. **Validate through existing environments and real interfaces.**

   Use `.venv-eval` for evaluation work. Prefer focused end-to-end coverage over
   many low-value unit tests. Validate model behavior against the reference
   `stream_offline.py` in the vLLM checkout; do not claim model-quality
   validation unless that path was actually executed.
