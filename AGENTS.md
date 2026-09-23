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
├── api/          # request, response, sandbox, task, and backend contracts
├── backends/     # OpenAI-compatible and AeroVLLM model implementations
├── clients/      # replica routing and backend communication
├── runtime/      # scheduling, result processing, aggregation, and output
└── tasks/
    └── <benchmark>/
        ├── __init__.py
        ├── <task>.yaml
        └── sandbox.py
```

Hydra run configuration lives under `src/aero_realtime/configs/`. Benchmark
task YAML remains beside its sandbox under `eval/tasks/<benchmark>/`.

## Design

Training reuses LMMs-Engine for configuration, registration, data processing,
training loops, distributed execution, and trainer integration. Aero-specific
code should implement or register an LMMs-Engine interface rather than create a
parallel training framework.

Evaluation reuses LMMs-Eval for task discovery, configurable tasks, Hugging
Face dataset loading, prompts, media/cache behavior, `process_results`, metrics,
aggregation, and submission formatting.

The evaluation interaction model is task-as-sandbox:

```text
task -> sandbox -> request -> model client -> backend -> response
                ^                                      |
                `--------------- repeat ---------------'
```

Each sandbox owns one benchmark interaction unit: task-specific preparation,
metadata, media visibility, conversation state, request generation, response
application, and stopping behavior. The runtime owns only prefetch,
concurrency, dispatch, backpressure, and cleanup. One sandbox has at most one
request in flight, while different sandboxes may prepare and execute in
parallel.

After interaction, `process_sandbox_result` adapts raw sandbox output to the
input expected by the original LMMs-Eval `process_results` and aggregation
functions. An asynchronous judge, when required, runs afterward through a
separate backend and never from inside the sandbox.

Inference uses vLLM. `AeroVLLMBackend` runs Aero through vLLM, while
`OpenAICompatibleBackend` communicates with a remote OpenAI-compatible vLLM
server. Tasks and runtime code must not depend on concrete vLLM engine objects.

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
   Benchmark YAML defines dataset, prompt, sandbox semantics, generation
   defaults, and metrics. Hydra config selects tasks, backends, replicas,
   runtime concurrency, and output. Log the resolved runtime config with
   credentials redacted.

5. **Keep inference and task logic separate.**

   Backends implement model execution; clients manage replicas and session
   affinity; sandboxes manage benchmark interaction. Sampling options belong to
   task/request generation settings. vLLM engine and server settings belong to
   backend configuration.

6. **Validate through existing environments and real interfaces.**

   Use `.venv-eval` for evaluation work. Prefer focused end-to-end coverage over
   many low-value unit tests. A dummy OpenAI-compatible server validates control
   flow only; do not claim AeroVLLM or model-quality validation unless that path
   was actually executed.
