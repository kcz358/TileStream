# coding=utf-8
"""Audio extraction, mixing and feature caching for codec preprocessing.

This mirrors the Aero Realtime iterable dataset's semantics exactly:

* extract a mono track at the Aero feature-extractor sampling rate;
* honour ``video_start`` / ``video_end`` (clip bounds), normalized so the clip
  start is 0;
* mix any ``user_audio`` entries into the base track at their relative
  ``start_time`` with the base attenuated in the overlap window;
* clip the mixed waveform to ``[-1, 1]``;
* fall back to a clip-length zero waveform when the source has no audio.

Only the *offline* preprocessing calls this; training reads the cached mel
features from the shards and never touches media.

Import-safe in the training environment: uses ``av``/``librosa``/``soundfile``
(via the caller) and the shared transformers feature extractor, but never
``codec_video_prep``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:  # pragma: no cover - optional at import time, required at runtime
    import av
except Exception:  # pragma: no cover
    av = None

try:  # pragma: no cover
    import librosa
except Exception:  # pragma: no cover
    librosa = None

try:  # pragma: no cover
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None


def probe_video_duration(video_path: str) -> Optional[float]:
    """Container duration in seconds, or ``None`` if unavailable."""
    if av is None:
        return None
    try:
        with av.open(video_path) as c:
            if not c.duration:
                return None
            return float(c.duration) / float(av.time_base)
    except Exception:
        return None


def probe_video_fps(video_path: str) -> Optional[float]:
    """Average video stream fps, or ``None`` if unavailable."""
    if av is None:
        return None
    try:
        with av.open(video_path) as c:
            if not c.streams.video:
                return None
            st = c.streams.video[0]
            rate = st.average_rate or st.base_rate or st.guessed_rate
            return float(rate) if rate else None
    except Exception:
        return None


def extract_audio_from_video(
    video_path: str,
    target_sr: int,
    offset: float = 0.0,
    duration: Optional[float] = None,
) -> np.ndarray:
    """Extract a mono float32 window from a video, silence on any failure.

    Mirrors ``AeroRealtimeIterableDataset._extract_audio_from_video``: PyAV does
    a container seek so a small deep window is O(seek); a decode error or a video
    with no audio track yields a clip-length zero waveform so the timeline stays
    valid.
    """
    if av is None:
        raise RuntimeError("PyAV (av) is required for audio extraction")
    try:
        with av.open(video_path) as container:
            streams = container.streams.audio
            if not streams:
                raise RuntimeError("no audio stream")
            stream = streams[0]
            src_sr = int(stream.rate)
            end_t = offset + duration if duration is not None else float("inf")
            if offset > 0:
                container.seek(int(offset / float(stream.time_base)), stream=stream)
            chunks = []
            for frame in container.decode(stream):
                t = float(frame.pts * frame.time_base)
                if t > end_t:
                    break
                if t + frame.samples / float(frame.sample_rate) < offset:
                    continue
                arr = frame.to_ndarray()
                if arr.ndim == 2:  # planar (channels, samples) -> mono
                    arr = arr.mean(axis=0)
                chunks.append(arr)
        if not chunks:
            raise RuntimeError("decoded zero audio frames")

        audio = np.concatenate(chunks)
        if audio.dtype.kind == "i":
            audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
        else:
            audio = audio.astype(np.float32)
        # The decode loop already skips frames ending before ``offset`` at
        # frame granularity (same tolerance as the Aero dataset), so no extra
        # sample-level trim is applied here.
        if src_sr != target_sr:
            if librosa is None:
                raise RuntimeError("librosa is required for resampling")
            audio = librosa.resample(audio, orig_sr=src_sr, target_sr=target_sr)
        if duration is not None:
            audio = audio[: int(round(duration * target_sr))]
        return audio
    except Exception:
        secs = duration if duration and duration > 0 else (probe_video_duration(video_path) or 1.0)
        return np.zeros(int(round(secs * target_sr)), dtype=np.float32)


def load_audio_file(path: str, target_sr: int) -> Optional[np.ndarray]:
    """Load a standalone wav as mono float32 at ``target_sr`` (None on failure)."""
    if sf is None:
        return None
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        return None
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        if librosa is None:
            return None
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return np.asarray(audio, dtype=np.float32)


def mix_user_audio_onto_track(
    base: np.ndarray,
    user_audio_entries: List[Dict[str, Any]],
    target_sr: int,
    data_folder: Optional[str],
    base_attenuation: float = 0.3,
) -> np.ndarray:
    """Overlay user_audio waveforms on ``base`` at their relative start times.

    Same semantics as ``AeroRealtimeIterableDataset._mix_user_audio_onto_track``:
    the base is attenuated in the overlap window so the overlay dominates, then
    the whole track is clipped to ``[-1, 1]``.
    """
    import os

    base = np.asarray(base, dtype=np.float32).copy()
    base_len = base.shape[0]
    for entry in user_audio_entries or []:
        rel = entry["path"]
        full = os.path.join(data_folder, rel) if data_folder is not None else rel
        wav = load_audio_file(full, target_sr=target_sr)
        if wav is None or wav.shape[0] == 0:
            continue
        st = max(0.0, float(entry.get("start_time", 0.0)))
        ofs = int(round(st * target_sr))
        if ofs >= base_len:
            continue
        end_ofs = min(ofs + wav.shape[0], base_len)
        base[ofs:end_ofs] = base[ofs:end_ofs] * base_attenuation + wav[: end_ofs - ofs]
    np.clip(base, -1.0, 1.0, out=base)
    return base


def build_clip_audio(
    video_path: str,
    target_sr: int,
    clip_start: float = 0.0,
    clip_end: Optional[float] = None,
    user_audio_entries: Optional[List[Dict[str, Any]]] = None,
    data_folder: Optional[str] = None,
) -> np.ndarray:
    """Full Aero audio pipeline for one clip: extract -> mix -> clip."""
    duration = (float(clip_end) - float(clip_start)) if clip_end is not None else None
    audio = extract_audio_from_video(
        video_path, target_sr=target_sr, offset=float(clip_start), duration=duration
    )
    if user_audio_entries:
        audio = mix_user_audio_onto_track(
            base=audio,
            user_audio_entries=user_audio_entries,
            target_sr=target_sr,
            data_folder=data_folder,
        )
    return audio.astype(np.float32, copy=False)


def extract_audio_features(feature_extractor, waveforms: List[np.ndarray]):
    """Run the Aero audio feature extractor over mono float32 waveforms.

    Returns ``(input_features, audio_attention_mask)`` as torch tensors, matching
    the keys the training processor expects.
    """
    out = feature_extractor(
        waveforms,
        sampling_rate=getattr(feature_extractor, "sampling_rate", 16000),
        return_attention_mask=True,
        padding="longest",
        return_tensors="pt",
    )
    features = out["input_features"]
    mask = out["attention_mask"]
    return features, mask
