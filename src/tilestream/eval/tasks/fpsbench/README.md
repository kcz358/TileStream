# FPS-Bench

Run the 995 available clips from the pinned `xiarenqincai/FPS-Bench` mirror:

```bash
NPROC=8 BATCH=1 bash scripts/eval/run_dp.sh "$MODEL" fpsbench \
  eval_config.backend.codec.mode=merge \
  eval_config.backend.codec.sample_fps=30 \
  eval_config.backend.codec.max_frames=null \
  eval_config.backend.codec.score_source=bitcost_mv \
  eval_config.backend.codec.retain_ratio=0.3
```

Annotations load through LMMs-Eval. The media helper downloads `videos.zip`
through Hugging Face Hub and extracts it with `datasets.DownloadManager`;
the archive and extracted clips remain in the Hugging Face cache. An optional
`lmms_eval_specific_kwargs.default.data_dir` in the task YAML can point to an
existing directory containing `videos/`.

The five unavailable IDs are `fpsbench_000153`, `fpsbench_000659`,
`fpsbench_000660`, `fpsbench_000833`, and `fpsbench_000834`. Missing any other
clip fails preparation instead of silently changing the evaluated subset.

Each complete clip is streamed before its question is answered. The task uses
A–D only, excluding `E: None of the above` with the official prompt helper;
all released answers are in A–D. The random baseline is 25%. Answer parsing and
metrics reuse the pinned official `fpsbench` package, with that baseline updated
for four choices. Saved result records include the presented choices.
The official accuracy excludes invalid answers; inspect `num_scored` and
`no_answer_rate` alongside accuracy. Reports include media coverage and
unavailable IDs. `submissions/fpsbench_predictions.jsonl` is compatible with
the official `scripts/score_predictions.py`; its hardcoded 20% random baseline
does not reflect this four-choice protocol.

The longest clip is 25 seconds, or 750 frames at 30 FPS. Sampling every clip
at 30 FPS covers the annotated minFPS range of 4–30, subject to its native
frame rate. A 256-frame cap reduces sampling below minFPS for three examples,
so the command disables that cap while keeping the checkpoint's merge settings.
