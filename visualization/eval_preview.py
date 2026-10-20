"""Run evaluation codec preprocessing in its own preview process."""

from __future__ import annotations

import json
import sys

import numpy as np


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
    regions = []
    result = captured.get("result")
    if result is not None and result.regions is not None:
        h, w = result.summary["hb_wb"]
        positions = result.src_patch_positions.reshape(-1, h, w, 3)
        anchors = positions[:, ::2, ::2].reshape(-1, 3)
        mapping = {}
        for anchor, region in zip(anchors, result.src_region_indices):
            if region >= 0:
                mapping[int(region)] = anchor
        ordinals = {int(frame): index for index, frame in enumerate(result.frame_ids)}
        regions = [
            [ordinals[int(mapping[index][0])], *mapping[index][1:], *box[1:]]
            for index, box in enumerate(result.regions)
        ]
    from safetensors.numpy import save_file

    save_file({
        "patches": video.patches[:, 0].contiguous().numpy(),
        "patch_positions": video.positions.numpy(),
        "frame_pts": np.asarray(video.frame_pts),
        "frame_patch_counts": np.asarray(video.frame_patch_counts),
        "source_grid_hw": np.asarray(video.source_grid_hw),
        "merge_regions": np.asarray(regions, dtype=np.int64).reshape(-1, 7),
    }, request["output"], metadata={"source_path": request["source"]})


if __name__ == "__main__":
    main()
