from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction

import cv2
import numpy as np

from aero_realtime.eval.models.codec_utils import _restore_codec_video
from aero_realtime.online.session import Window


@dataclass
class RawWindow:
    second: int
    frames: list[np.ndarray]
    frame_pts: list[float]
    audio: np.ndarray
    capture_end: float
    text: str = ""


class WindowCodec:
    def __init__(
        self,
        fps: float,
        *,
        max_pixels: int = 360448,
        encoder_preset: str = "ultrafast",
        encoder_threads: int = 4,
        max_region_size: int = 256,
    ) -> None:
        from codec_video_prep.merge import CodecMergeConfig

        if not math.isfinite(fps) or not 1 <= fps <= 60:
            raise ValueError("FPS must be between 1 and 60")
        self.fps = fps
        self.config = CodecMergeConfig(
            max_pixels=max_pixels,
            encoder_preset=encoder_preset,
            encoder_threads=encoder_threads,
            encoder_frame_threads=encoder_threads,
            encoder_wpp=True,
            max_region_size=max_region_size,
            adaptive_gop=False,
        )

    def encode(self, raw: RawWindow) -> Window:
        from codec_selector.codec_patch_gop.utils import smart_resize
        from codec_video_prep import x265_encoder
        from codec_video_prep.merge import merge_decoded_gop

        started = time.perf_counter()
        if len(raw.frames) != len(raw.frame_pts):
            raise ValueError("Frames and timestamps must have matching lengths")
        video = None
        if raw.frames:
            height, width = raw.frames[0].shape[:2]
            height, width = smart_resize(
                height, width, factor=32, max_pixels=self.config.max_pixels
            )
            frames = [
                np.ascontiguousarray(cv2.resize(frame, (width, height)))
                for frame in raw.frames
            ]
            fps = Fraction(str(self.fps)).limit_denominator(100000)
            encoder = x265_encoder.create(
                width,
                height,
                fps.numerator,
                fps.denominator,
                preset=self.config.encoder_preset,
                threads=self.config.encoder_threads,
                frame_threads=self.config.encoder_frame_threads,
                wpp=1,
                min_gop=len(frames),
                max_gop=len(frames),
            )
            items = []
            for index, frame in enumerate(frames):
                item = x265_encoder.encode(encoder, frame, index)
                if item is not None:
                    items.append(item)
            while (item := x265_encoder.encode(encoder)) is not None:
                items.append(item)
            if [int(item["frame_idx"]) for item in items] != list(range(len(frames))):
                raise RuntimeError("Encoder must emit every frame in display order")
            for item in items:
                item["pixels"] = frames[int(item["frame_idx"])]
            result = merge_decoded_gop(
                items,
                self.fps,
                sum(item["packet_size"] * 8 for item in items),
                self.config,
            )
            video = _restore_codec_video(result, "", {"patch": 16, "block_size": 2})
            video.frame_pts = list(raw.frame_pts)
        return Window(
            raw.second,
            video,
            raw.audio,
            raw.capture_end,
            codec_seconds=time.perf_counter() - started,
            text=raw.text,
        )
