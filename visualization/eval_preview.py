"""Run evaluation codec preprocessing in its own preview process."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import codec_video_prep

    from aero_realtime.eval.models.codec_utils import preprocess_codec_video

    request = json.load(sys.stdin)
    original = codec_video_prep.run_preinfer_memory
    captured = {}

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        captured["result"] = result
        return result

    codec_video_prep.run_preinfer_memory = capture
    video = preprocess_codec_video(
        request["source"], codec_config=request["codec"],
        **request["sampling"],
    )
    from visualization.preview_video import annotate_video, merge_regions, render_cache_video

    result = captured.get("result")
    regions = merge_regions(result, result.frame_ids) if result is not None else np.empty((0, 7), dtype=np.int64)
    from safetensors.numpy import save_file

    save_file({
        "patches": video.patches[:, 0].contiguous().numpy(),
        "patch_positions": video.positions.numpy(),
        "frame_pts": np.asarray(video.frame_pts),
        "frame_patch_counts": np.asarray(video.frame_patch_counts),
        "source_grid_hw": np.asarray(video.source_grid_hw),
        "merge_regions": np.asarray(regions, dtype=np.int64).reshape(-1, 7),
    }, request["output"], metadata={"source_path": request["source"]})
    if request.get("video_output"):
        start = float(request["sampling"].get("start", 0.0))
        stop = request["sampling"].get("end")
        rendered = render_cache_video(request["output"], request["source"], request["video_output"],
                                      mode=request["codec"].get("mode", "select"), start=start,
                                      duration=float(stop) - start if stop is not None else None)
        if request.get("annotation"):
            annotated = str(Path(request["video_output"]).with_suffix(".answers.mp4"))
            annotate_video(request["video_output"], annotated, request["annotation"], start=start)
            rendered["video_path"] = annotated
        print(json.dumps(rendered), flush=True)


if __name__ == "__main__":
    main()
