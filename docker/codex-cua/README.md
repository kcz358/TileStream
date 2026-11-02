# Streaming CUA Docker

Linux desktop execution of the `await app.*` action format used by the CAD/PSAI
training data. Codex CLI uses a stdio MCP server to perform screenshot-based
actions. No Desktop App or macOS executable is required. This is an independent
restricted action adapter, not the official CUA runtime or a general JS REPL.

## Run

The installed image is `codex-cua:streaming-v1`. Host requirements are Docker and
Python 3.11+. The existing Codex config must name a Responses provider and a
CC Switch model catalog. The model is selected explicitly without changing that
config or its default model.

```bash
python3 docker/codex-cua/run.py --skip-build --model gpt-6.1-sol --task form
python3 docker/codex-cua/run.py --skip-build --model gpt-6.1-sol --task nba
```

`form` is a local browser task with a programmatic final-state evaluator. `nba`
is the browser search smoke case; it is never automatically marked successful
or exported as training data. `--smoke` exercises the real MCP protocol, all
five action methods, rejected inputs, screenshot returns and the form evaluator
without calling a model. The smoke case intentionally contains a rejected call.

Use `--config` to select another config, `--output` for a new artifact directory,
`--timeout` to bound the run, and `--relay-host` for a private server address
reachable from Docker. Task dates use Asia/Shanghai; `--date` pins the date.

## Build

```bash
docker build -t codex-cua:streaming-v1 docker/codex-cua
```

On this server, build-stage DNS fails while runtime networking works. The tested
fallback performs dependency installation in a dedicated container, then builds
the final Dockerfile without additional downloads:

```bash
bash docker/codex-cua/build-deps.sh codex-cua-stream-deps:local
python3 docker/codex-cua/run.py --dependency-image codex-cua-stream-deps:local --smoke
```

The fallback uses `mirrors.cloud.tencent.com`; override `APT_MIRROR` if needed.
Dependency versions are locked. No source from the supplied macOS package is
copied into this image. Its documented tool names informed the MCP interface.

## Action Contract

MCP tools are `js`, `js_reset`, and `turn_ended`. First observe:

```javascript
await app.screenshot();
```

Then submit the same code shape as the training labels:

```javascript
await app.click([227,323]);
await app.typeText("streaming cua verified");
await app.pressKey("ctrl+a");
await app.drag([200,300],[500,600]);
await app.scroll([700,700],"down",3);
```

- Coordinates are full-desktop integers 0..1000, converted and clamped to pixels.
- `click` supports mouseButton, clickCount, modifier key, and durationMs.
- `scroll` uses integer wheel ticks. Old CAD/PSAI magnitudes are not calibrated
  to these units and must not silently be treated as equivalent.
- `void 0;` observes without an action. Every tool call returns a new full-screen
  image automatically. Screenshot calls are not action labels.
- The AST parser accepts literal direct calls only, at most 12 per request.
  Imports, variables, loops, filesystem access, shell, DOM and arbitrary JS are
  rejected. Desktop state persists across calls; arbitrary JS bindings do not.
- `js_reset` releases input and resets the observation binding, not the desktop.
- Calls execute serially. Action records include start/end timestamps and the
  observation that was available to the model before the tool call.

For streaming token output, call `js` with a stable `stream_id` and `final:false`
for each chunk, then `final:true` for the last one. Only complete semicolon-ended
statements execute; partial code stays buffered. Strings containing semicolons
are parsed correctly. One stream may be pending at a time, capped at 12000
characters. Errors, reset, and turn end discard pending fragments. Normal Codex
tool calls omit these fields and execute a complete action batch.

## Artifacts

- `recording.mp4`: original full-desktop 1440x900, 15 FPS continuous recording.
- `observed/`, `execution.jsonl`: tool screenshots and actual input dispatch log.
- `observations/`: exact image payloads sent to the model, named by SHA-256.
- `model_io/`: model requests and response streams, without authorization headers.
- `events.jsonl`, `answer.txt`: Codex events and final answer.
- `actions.jsonl`: normalized action code and approximate original-video offsets.
- `tool_calls.jsonl`, `trajectory.jsonl`: model tool calls and conversation index.
- `verification.json`, `result.json`, `video.json`: evaluator and recording results.
- `checksums.json`: file integrity manifest.

Timestamps include UTC and monotonic clocks. Video offsets are relative to
recorder process launch, not a hardware-synchronized input timestamp. Policy
export uses exact captured observation images instead of estimating video frames.

## Training Export

```bash
.venv-eval/bin/python docker/codex-cua/build_policy_parquet.py \
  /absolute/path/to/successful-run \
  --tokenizer /absolute/path/to/model/tokenizer.json
```

Only successful model runs with no tool execution errors are exported. The
Parquet schema matches the existing files exactly: `id`, `realtime`, `duration`,
`user_audio`, `messages`. `policy/dataset.yaml` provides the usual `path`,
`data_folder`, `data_type: parquet` entry. No training files are overwritten.

`policy/observations.mp4` is a derived decision timeline, NOT the raw recording.
It holds the actual pre-action screenshot while the corresponding code is
emitted. Slot duration is ceil(code tokens / 50); this matches the existing
processor with its default auto rate (13/25/50) or fixed 50 Hz. A lower fixed rate
requires a correspondingly longer export timeline. Do not change tokenizer
without rebuilding the export. `alignment.json` maps all slots to source images.
No post-action pixels precede the action label. Idle inference delays and
screenshot-only calls are not supervised as no-op actions.

This is causal action-policy data, unlike the old completion-second action
description labels. Raw wall-clock recordings remain available for other uses.
Token fragments must be buffered until a complete statement is available; a
per-second chunk need not be executable JS. No trained Aero model is deployed
by this image: the verified policy loop uses Codex and the selected provider.

## Isolation

The worker is non-root, drops capabilities, has resource limits, and mounts no
host directories or Docker socket. The upstream model key stays in the host
relay; only a run-scoped relay token reaches the worker. Model shell execution
is disabled. Only the restricted CUA MCP is preapproved for the requested run.
Chromium has its nested sandbox disabled; the container is the outer isolation
boundary. This is not hardened multi-tenant isolation. Do not add credentials or
production accounts to the disposable browser. Do not expose the relay publicly.

The local form evaluator is a wiring test, not an adversarial reward benchmark.
General desktop hotkeys can navigate to local resources; benchmark evaluators
and secrets should run outside the worker for a production collection setup.
Processes and the relay stop after each run. Stopped containers are retained;
the scripts do not perform automatic destructive cleanup.

## Verified On 2026-11-01

Codex 0.162.1 requested `gpt-6.1-sol` through the existing CC Switch configuration.
The upstream identified its response model as `custom-model-b15-standard`, which
is recorded separately without claiming independent model identity verification.
The form run used 4 tool calls, 4 actions, 4 model-observed images, and passed the
final-state evaluator with zero execution errors. The generated Parquet matches
both CAD/PSAI schemas and was checked with the real stream sequence builder.
